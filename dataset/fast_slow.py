"""acquisition.fast_slow: a tempered batch as clusters, one slow point with k - 1 further fast points.

Opt-in; read docs/fast_slow.md. With a Boltzmann code behind the likelihood a true evaluation that repeats the
cosmology just computed on its rank costs a small fraction rho of a full one (0.05 and 0.12 measured on the 152- and
82-parameter CMB runs). The density filter chooses the batch's points as before; each of them is then the first
member of a cluster whose other members keep its slow coordinates, bit for bit, and take their fast coordinates
from the network's own tempered distribution at those slow coordinates. A batch of M clusters costs
M (1 + (k - 1) rho) full evaluations and holds M k points.

The members come from a Markov chain on the network in the fast coordinates only, one chain per cluster, all
advanced together. Its proposal is the preconditioned Crank-Nicolson move about a Gaussian reference q, the fast
coordinates' conditional Gaussian under the mean and covariance of the tempered chain,

    z' = sqrt(1 - beta^2) z + beta xi,        z = L^-1 (fast - m(slow)),

accepted with probability min(1, [p(x') / q(x')] / [p(x) / q(x)]), p the network's tempered density. The move leaves
q invariant, so the ratio p / q is all the test needs, and the chain's target is p at the cluster's slow coordinates
whatever q is: a poor reference costs acceptance, not correctness. A proposal outside the box is rejected.

acquisition.fast_slow.outer nests the clusters: draw_clusters with the outer parameters as the slow ones makes each
chosen point outer.k cosmologies, and draw_clusters with the slow parameters makes each cosmology k points. A cluster
of clusters is outer.k * k consecutive rows, all with the first point's outer coordinates, which one rank evaluates.
"""
from dataclasses import dataclass

import numpy as np

# The reference is estimated from at most this many chain states: beyond it the covariance no longer changes and
# the estimate only costs time (82 parameters: 3321 coefficients).
REFERENCE_STATES = 50_000


@dataclass(frozen=True)
class Reference:
    """The Gaussian reference of the conditional chain: fast given slow under the tempered chain's mean and covariance."""

    slow: np.ndarray        # indices of the slow coordinates
    fast: np.ndarray        # indices of the others
    mean_slow: np.ndarray
    mean_fast: np.ndarray
    regression: np.ndarray  # (n_fast, n_slow): the conditional mean is mean_fast + regression (slow - mean_slow)
    factor: np.ndarray      # Cholesky factor of the conditional covariance

    def centre(self, points):
        return self.mean_fast + (points[:, self.slow] - self.mean_slow) @ self.regression.T


def slow_indices(names, slow):
    """Indices of the parameters named in `slow`, in the run's parameter order; refuses a name the run does not have,
    an empty list and a list that leaves no fast parameter."""
    names = list(names)
    unknown = [name for name in slow if name not in names]
    if unknown:
        raise ValueError(f"acquisition.fast_slow.slow names parameters the run does not sample: {unknown}")
    index = np.array(sorted({names.index(name) for name in slow}), dtype=int)
    if not len(index):
        raise ValueError("acquisition.fast_slow.slow is empty: with no slow parameter there is nothing to reuse")
    if len(index) == len(names):
        raise ValueError("acquisition.fast_slow.slow holds every parameter: with no fast parameter a cluster is one point")
    return index


def outer_indices(names, outer, slow_index):
    """acquisition.fast_slow.outer: indices of the outer parameters, in the run's parameter order. Each must be a slow
    parameter (an outer coordinate that a cosmology's members changed would undo the sharing), and some slow
    parameter must be left out of them (else a cosmology is its own cluster of clusters)."""
    names = list(names)
    unknown = [name for name in outer if name not in names]
    if unknown:
        raise ValueError(f"acquisition.fast_slow.outer.slow names parameters the run does not sample: {unknown}")
    index = np.array(sorted({names.index(name) for name in outer}), dtype=int)
    slow_index = set(np.asarray(slow_index, dtype=int).tolist())
    fast = [names[i] for i in index if i not in slow_index]
    if fast:
        raise ValueError(f"acquisition.fast_slow.outer.slow names parameters that are not slow: {fast}")
    if set(index.tolist()) == slow_index:
        raise ValueError("acquisition.fast_slow.outer.slow holds every slow parameter: a cosmology would be its own "
                         "cluster of clusters")
    return index


def reference_from_chain(states, slow, rng=None):
    """The reference from the tempered chain's states, an array (n, ndim)."""
    states = np.asarray(states)
    states = states.reshape(-1, states.shape[-1])
    if len(states) > REFERENCE_STATES:          # before the conversion: a real chain's states are gigabytes in double precision
        rng = np.random.default_rng() if rng is None else rng
        states = states[rng.choice(len(states), REFERENCE_STATES, replace=False)]
    states = np.asarray(states, dtype=np.float64)
    ndim = states.shape[1]
    slow = np.asarray(slow, dtype=int)
    fast = np.setdiff1d(np.arange(ndim), slow)
    if len(states) <= ndim + 1:
        raise ValueError(f"acquisition.fast_slow: {len(states)} chain states cannot give the covariance of {ndim} parameters")
    mean = states.mean(axis=0)
    covariance = np.cov(states, rowvar=False)
    regression = np.linalg.solve(covariance[np.ix_(slow, slow)], covariance[np.ix_(slow, fast)]).T
    conditional = covariance[np.ix_(fast, fast)] - regression @ covariance[np.ix_(slow, fast)]
    conditional = 0.5 * (conditional + conditional.T)
    # A coordinate the chain never moved in (or two that it moved together) leaves the factor singular: the jitter
    # keeps the proposal proper, and the acceptance test keeps the chain's target.
    jitter = 1e-10 * np.trace(conditional) / len(fast)
    for _ in range(8):
        try:
            factor = np.linalg.cholesky(conditional + jitter * np.eye(len(fast)))
            break
        except np.linalg.LinAlgError:
            jitter *= 100.0
    else:
        raise ValueError("acquisition.fast_slow: the chain's covariance of the fast parameters is not positive definite")
    return Reference(slow=slow, fast=fast, mean_slow=mean[slow], mean_fast=mean[fast], regression=regression, factor=factor)


def draw_clusters(log_density, seeds, reference, lower, upper, k, steps, rng, beta=0.3):
    """Clusters of k points on the seeds: (points, report), points of shape (len(seeds) * k, ndim) with a cluster's
    members on consecutive rows, the seed first.

    log_density : function of an array (n, ndim) giving the network's tempered log density there (ln P / T).
    seeds : (M, ndim), the points the density filter chose.
    steps : chain steps between two members of a cluster.
    beta : the proposal's first step size; tuned over the first `steps` steps (to an acceptance of 0.25 to 0.5)
        and then held, so that every later member comes from a fixed kernel.

    A member's slow coordinates are copies of its seed's: the true likelihood sees the same numbers.
    """
    seeds = np.asarray(seeds, dtype=np.float64)
    count, ndim = seeds.shape
    if k < 2 or steps < 1:
        raise ValueError("acquisition.fast_slow: k must be at least 2 and steps at least 1")
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    fast, factor = reference.fast, reference.factor
    lower_fast, upper_fast = lower[fast], upper[fast]
    centre = reference.centre(seeds)

    def whitened(points):
        # L z = fast - centre
        return np.linalg.solve(factor, (points[:, fast] - centre).T).T

    current = seeds.copy()
    z = whitened(current)
    value = np.asarray(log_density(current), dtype=np.float64) + 0.5 * np.einsum("ij,ij->i", z, z)
    members = np.empty((count, k, ndim))
    members[:, 0] = seeds
    accepted_tuning, accepted_held, held_steps, window = 0.0, 0.0, 0, []
    for step in range((k - 1) * steps):
        proposal_z = np.sqrt(1.0 - beta ** 2) * z + beta * rng.standard_normal(z.shape)
        proposal_fast = centre + proposal_z @ factor.T
        inside = np.all((proposal_fast >= lower_fast) & (proposal_fast <= upper_fast), axis=1)
        proposal = current.copy()
        proposal[:, fast] = proposal_fast
        proposal_value = np.full(count, -np.inf)
        if inside.any():
            proposal_value[inside] = (np.asarray(log_density(proposal[inside]), dtype=np.float64)
                                      + 0.5 * np.einsum("ij,ij->i", proposal_z[inside], proposal_z[inside]))
        take = np.log(rng.random(count)) < proposal_value - value          # NaN compares false: such a proposal is rejected
        current[take], z[take], value[take] = proposal[take], proposal_z[take], proposal_value[take]
        rate = float(take.mean())
        if step < steps:
            accepted_tuning += rate
            window.append(rate)
            if len(window) == 10:
                mean = float(np.mean(window))
                if mean > 0.5:
                    beta = min(1.0, beta * 1.25)
                elif mean < 0.25:
                    beta = beta / 1.25
                window = []
        else:
            accepted_held += rate
            held_steps += 1
        if (step + 1) % steps == 0:
            members[:, (step + 1) // steps] = current
    # The training set is in single precision: a member is the single-precision point, kept inside the box, so that
    # the value stored with it is the true value at the stored point. A seed from the chain is one already.
    low32, high32 = lower_fast.astype(np.float32), upper_fast.astype(np.float32)
    low32 = np.where(low32.astype(np.float64) < lower_fast, np.nextafter(low32, np.float32(np.inf)), low32)
    high32 = np.where(high32.astype(np.float64) > upper_fast, np.nextafter(high32, np.float32(-np.inf)), high32)
    members[:, 1:, fast] = np.clip(members[:, 1:, fast].astype(np.float32), low32, high32).astype(np.float64)
    members[:, :, reference.slow] = seeds[:, None, reference.slow]          # the very numbers of the seed

    offsets = np.linalg.solve(factor, (members[:, :, fast] - centre[:, None, :]).reshape(-1, len(fast)).T).T
    offsets = offsets.reshape(count, k, len(fast))

    def cosine(a, b):
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        return float(np.mean(np.einsum("ij,ij->i", a, b) / np.where(norm > 0, norm, 1.0)))

    unmoved = float(np.mean(np.all(members[:, 1:, fast] == members[:, :-1, fast], axis=2)))
    report = dict(
        clusters=int(count), k=int(k), steps=int(steps), beta=float(beta),
        acceptance=float(accepted_held / held_steps) if held_steps else float(accepted_tuning / steps),
        acceptance_tuning=float(accepted_tuning / steps),
        # In the reference's whitened fast coordinates: 0 for independent draws about the conditional mean.
        cosine_next=cosine(offsets[:, 0], offsets[:, 1]),
        cosine_last=cosine(offsets[:, 0], offsets[:, -1]),
        unmoved=unmoved,
    )
    return members.reshape(count * k, ndim), report


def cluster_design(samples, slow, k, cosmologies=None):
    """acquisition.fast_slow.design_k: the design's points in groups of k consecutive rows that share their slow
    coordinates. Every point keeps its own fast coordinates, so those stay the design's: a Latin hypercube of n
    points still has one point in each of the n strata of every fast coordinate.

    cosmologies : a design of n / k points in all the coordinates, drawn as the design itself was; its slow
        coordinates become the groups'. With a Latin hypercube every slow coordinate then has k points in each of
        its n / k strata, so the box is covered at a constant density in every coordinate, slow or fast. Without
        it the groups take the slow coordinates of their first row: as uniform, but not stratified.
    """
    samples = np.array(samples)
    if len(samples) % k:
        raise ValueError(f"acquisition.fast_slow.design_k: prior.n_samples ({len(samples)}) is not a multiple of {k}")
    slow = np.asarray(slow, dtype=int)
    if cosmologies is None:
        cosmologies = samples[::k]
    cosmologies = np.asarray(cosmologies)
    if len(cosmologies) != len(samples) // k:
        raise ValueError(f"acquisition.fast_slow.design_k: {len(cosmologies)} cosmologies for {len(samples) // k} groups")
    samples[:, slow] = np.repeat(cosmologies[:, slow], k, axis=0)
    return samples


def cost(n_points, k, cost_ratio, outer_k=1, outer_ratio=0.0):
    """Full evaluations a clustered batch of n_points costs when a member costs cost_ratio of a full one, or None
    when a ratio is not known. With acquisition.fast_slow.outer a batch is n_points / (outer_k k) clusters of
    outer_k cosmologies, a cosmology after the first costing outer_ratio and each of their members cost_ratio."""
    if cost_ratio is None or (outer_k > 1 and outer_ratio is None):
        return None
    clusters = n_points / (k * outer_k)
    outer = 0.0 if outer_k == 1 else (outer_k - 1) * outer_ratio
    return clusters * (1.0 + outer + outer_k * (k - 1) * cost_ratio)


def describe(report, cost_ratio=None):
    """One line for the log."""
    line = (f"{report['clusters']} clusters of {report['k']} ({report['clusters'] * report['k']} points): "
            f"{report['steps']} chain steps between members, acceptance {report['acceptance']:.2f} "
            f"(step {report['beta']:.2f}); offsets of a member and the next correlate {report['cosine_next']:+.2f}, "
            f"of the first and last {report['cosine_last']:+.2f}")
    if report["unmoved"] > 0:
        line += f"; {100 * report['unmoved']:.1f}% of the members did not move from the one before"
    if cost_ratio is not None:
        line += (f"; at a cost ratio of {cost_ratio:g} these clusters cost "
                 f"{cost(report['clusters'] * report['k'], report['k'], cost_ratio):.0f} full evaluations")
    return line
