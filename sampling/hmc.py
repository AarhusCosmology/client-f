"""Hamiltonian Monte Carlo in TensorFlow: one independent chain per walker, for the T = 1 chain of each mode of a
boost (acquisition.boost.sampler: hmc; sampling/modes.py). Opt-in; AIES stays the default.

Why: the stretch move's autocorrelation time grows as about 5.2 D^1.35 steps (512 walkers, twisted Gaussians,
6 December 2026), 4840 steps at 160 parameters, so the boost's 10 000-step chain holds two autocorrelation times
there and its bridge ln Z missed by up to 10. The network is differentiable, and HMC with the posterior's own
covariance as the inverse mass matrix needs a step size that falls only as D^(-1/4).

The sampler:
  - every walker is a chain of its own; all of them share one step size, one trajectory length and one mass
    matrix, which are fixed after the warm-up, so the walkers are independent chains from then on and any split of
    them (random halves, or "ensembles") has halves with nothing in common;
  - leapfrog in whitened coordinates: x = A y with Sigma = A A^T the walkers' covariance (a dense mass matrix
    Sigma^-1), with the momentum drawn afresh at every iteration;
  - the walls of the box reflect a trajectory (billiard dynamics: the position moves to the wall and the momentum's
    component along the wall's normal, in the whitened metric, is reversed), which keeps the leapfrog map
    reversible and volume preserving, so a posterior cut by the prior box is sampled without rejections at the
    wall. Any other -inf of log_prob_fn (another mode's region) rejects the trajectory at its end;
  - warm-up (`burn_in` iterations):
      - the step size by dual averaging to a mean acceptance probability across the walkers (Hoffman and Gelman
        2014);
      - the covariance re-estimated from all walkers over doubling windows (Stan's scheme, pooled over the chains);
      - the trajectory length T, after every new metric and at the end, as the one that maximises the ChEES rate
        (Hoffman, Radul and Sountsov 2021; ChEES per gradient, as TensorFlow Probability's chees_rate_criterion),
        measured along one probe trajectory from every walker. ChEES is an average over the many chains, so one
        probe measures it at every length at once. The paper's stochastic-gradient (Adam) update of T drifted to
        15-27 times the best length on whitened Gaussians, whose ChEES, D sin^2 t, is flat beyond its first peak;
      - walkers stuck in a steep tail (every trajectory rejected) moved onto other walkers (_reseat).
    Every iteration jitters the trajectory, t = 2 h T with h from a van der Corput sequence in (0, 1); all walkers
    take the same number of leapfrog steps, ceil(t / step size), so the ensemble runs as one batched graph.
  - the chain's length (`max_steps`): after the n_steps iterations, three checks between the walkers
    (walker_settling); while any fails, the walkers run another n_steps and the earlier ones become warm-up, up to
    max_steps in all. On a 160-parameter network the cooling left walkers in a banana's quartic tails that 500
    iterations did not bring in (ln Z 0.34 low, 7 December 2026); the record of the chain itself (autocorrelation
    time, acceptance) showed nothing.

The cost of one iteration is its number of leapfrog steps, each one gradient of log_prob_fn at all walkers;
`gradient_evaluations` counts them (warm-up and probes included).
"""

import numpy as np
import tensorflow as tf

from .autocorr import integrated_time
from .base import BaseSampler


def van_der_corput(n, base=2):
    """The n-th element (n >= 1) of the van der Corput sequence in (0, 1)."""
    q, denominator = 0.0, 1.0
    while n:
        denominator *= base
        n, digit = divmod(n, base)
        q += digit / denominator
    return q


def warmup_windows(iterations):
    """The (start, end) iterations of the warm-up's windows, after each of which the covariance is re-estimated
    from the window's positions: doubling windows between an initial buffer of a tenth and a final buffer of a
    fifth of the warm-up (step size and trajectory length only there)."""
    first = max(5, iterations // 10)
    last = max(10, iterations // 5)
    windows, start, width = [], first, max(5, iterations // 20)
    while start + width <= iterations - last:
        end = start + width
        if end + 2 * width > iterations - last:   # the last window runs up to the final buffer
            end = iterations - last
        windows.append((start, end))
        start, width = end, 2 * width
    return windows


# A chain is settled when all three statistics of walker_settling are below these (512 walkers: memory 0.22). Under
# equilibrium, on chains of 200-500 iterations of 64 or 512 walkers with autocorrelation times up to 20 and log
# densities from Gaussian to a one-parameter chi^2 (synthetic, 7 December 2026), the outlier reached 7.3 with 512
# walkers (11 once with 64 walkers and 10 independent draws each), the memory 0.15 (0.43 with 64), the drift 3.3.
SETTLE_OUTLIER = 10.0
SETTLE_MEMORY_SIGMAS = 5.0
SETTLE_DRIFT = 5.0


def walker_settling(log_prob):
    """Three checks between the walkers of a chain, log_prob (iterations, walkers). The walkers are independent
    chains after the warm-up, so in equilibrium their mean log densities are independent draws of one distribution,
    whatever the autocorrelation time, and none of the checks needs it:
      - outlier: the walker whose mean is furthest from the walkers' median, in robust standard deviations of the
        means (1.4826 times their median absolute deviation): a few walkers still out in a tail;
      - memory: the correlation, across the walkers, of the means of the chain's first and second halves (about
        0 in equilibrium): walkers that keep their own level, as in a part of the mode the others do not reach;
      - drift: the mean over the walkers of second-half minus first-half mean, in standard errors from the
        spread across the walkers: all walkers still moving together.
    Returns a dict with the three and `settled` (all within SETTLE_OUTLIER, SETTLE_MEMORY_SIGMAS / sqrt(walkers),
    SETTLE_DRIFT)."""
    f = np.asarray(log_prob, float)
    n, m = f.shape
    if n < 4 or m < 4 or not np.isfinite(f).all():
        return dict(outlier=float("inf"), memory=float("inf"), drift=float("inf"), settled=False)
    half = n // 2
    first, second, whole = f[:half].mean(axis=0), f[half:].mean(axis=0), f.mean(axis=0)
    deviation = np.abs(whole - np.median(whole))
    mad = 1.4826 * np.median(deviation)
    outlier = float(deviation.max() / mad) if mad > 0 else (0.0 if deviation.max() == 0 else float("inf"))
    spread = np.std(first) * np.std(second)
    memory = float(np.mean((first - first.mean()) * (second - second.mean())) / spread) if spread > 0 else 0.0
    difference = second - first
    error = np.std(difference, ddof=1) / np.sqrt(m)
    drift = float(difference.mean() / error) if error > 0 else (0.0 if difference.mean() == 0 else float("inf"))
    settled = outlier <= SETTLE_OUTLIER and memory <= SETTLE_MEMORY_SIGMAS / np.sqrt(m) and abs(drift) <= SETTLE_DRIFT
    return dict(outlier=outlier, memory=memory, drift=drift, settled=bool(settled))


class HMCTooCostly(RuntimeError):
    """The warm-up stopped because its iterations needed more leapfrog steps than run's max_mean_leapfrog allows.
    `detail`: the warm-up iteration, the mean leapfrog steps per iteration there, the limit, the step size and the
    gradient evaluations spent."""

    def __init__(self, detail):
        super().__init__(f"HMC needed {detail['leapfrog_per_iteration']:.1f} leapfrog steps per iteration (at most "
                         f"{detail['limit']:g}) by iteration {detail['iteration']} of its warm-up")
        self.detail = detail


class HMCSampler(BaseSampler):
    """HMC with n_walkers independent chains of log_prob_fn ((n, ndim) -> (n,), TensorFlow, differentiable).

    lower, upper: the box (reflecting walls); None for none. target_accept: the mean acceptance probability the
    step size is tuned to. trajectory_length: the starting T in whitened units (pi / 2 is a quarter period of a
    whitened Gaussian). max_leapfrog: at most this many leapfrog steps in an iteration. groups is accepted for the
    interface of the AIES sampler (sampling/modes.py, bridge_split "ensembles"): the walkers are independent, so
    every grouping of them is one of independent ensembles. seed: the momenta and the acceptance draws."""

    def __init__(self, n_walkers, ndim, log_prob_fn, lower=None, upper=None, target_accept=0.75,
                 trajectory_length=1.0, max_leapfrog=256, groups=1, seed=None, jit_compile=True,
                 max_reflections=32):
        if (isinstance(ndim, bool) or not isinstance(ndim, (int, np.integer)) or ndim < 1
                or isinstance(n_walkers, bool) or not isinstance(n_walkers, (int, np.integer)) or n_walkers < 2):
            raise ValueError("HMC needs ndim >= 1 and at least 2 walkers")
        if not 0.0 < float(target_accept) < 1.0 or not float(trajectory_length) > 0 or int(max_leapfrog) < 1:
            raise ValueError("HMC needs 0 < target_accept < 1, trajectory_length > 0 and max_leapfrog >= 1")
        self.n_walkers, self.ndim = int(n_walkers), int(ndim)
        self.log_prob_fn = log_prob_fn
        self.target_accept = float(target_accept)
        self.initial_trajectory_length = float(trajectory_length)
        self.max_leapfrog = int(max_leapfrog)
        self.groups = int(groups)
        self.max_reflections = int(max_reflections)
        self._rng = np.random.default_rng(seed)
        self._box = lower is not None
        if self._box:
            lower, upper = np.asarray(lower, np.float32), np.asarray(upper, np.float32)
            if lower.shape != (self.ndim,) or upper.shape != (self.ndim,) or not np.all(upper > lower):
                raise ValueError("lower and upper must be (ndim,) with upper > lower")
            self._lo, self._hi = tf.constant(lower), tf.constant(upper)
        decorate = tf.function(jit_compile=jit_compile, reduce_retracing=True)
        self._trajectory_graph = decorate(self._trajectory)
        self._value_and_grad_graph = decorate(self._value_and_grad)
        self._chees_graph = decorate(self._chees_along)
        self._pos = None
        self._reset_state()

    # ----- state -----

    def _reset_state(self):
        self._chain = None
        self._log_prob = None
        self._accept_count = None
        self._n_proposals = 0
        self._n_rows = 0
        self._max_tau = float("inf")
        self.gradient_evaluations = 0
        self.sampling_leapfrog = 0
        self.mean_accept_prob = float("nan")
        self.stuck_walkers = 0
        self.warmup = {}
        self.probes = []
        self.settling = []          # walker_settling of every block of the chain
        self.settled = None
        self.sampling_iterations = 0  # every block's iterations, the ones that became warm-up included

    def _initialize(self, initial_positions):
        positions = np.asarray(initial_positions, dtype=np.float32)
        if positions.shape != (self.n_walkers, self.ndim) or not np.isfinite(positions).all():
            raise ValueError("initial positions must be finite with shape (n_walkers, ndim)")
        self._reset_state()
        self._pos = positions
        logp, grad = self._value_and_grad_graph(tf.constant(positions))
        self._logp, self._grad = logp.numpy(), grad.numpy()
        if np.isnan(self._logp).any() or np.isposinf(self._logp).any() or not np.isfinite(self._logp).any():
            raise ValueError("initial log probabilities must have walker shape and some finite support")
        self.set_metric(np.cov(positions.astype(float), rowvar=False) if self.n_walkers > self.ndim + 1
                        else np.diag(positions.astype(float).var(axis=0)))
        self.step_size = None
        self.trajectory_length = self.initial_trajectory_length

    def set_metric(self, covariance):
        """The inverse mass matrix: a covariance of the target (made positive definite)."""
        covariance = np.atleast_2d(np.asarray(covariance, float))
        scale = np.sqrt(np.clip(np.diag(covariance), 1e-30, None))
        if self._box:   # a scale no wider than the box (a walker cloud of one point has none)
            width = (self._hi.numpy() - self._lo.numpy()).astype(float)
            scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1e-3 * width)
        correlation = covariance / np.outer(scale, scale)
        correlation = 0.5 * (correlation + correlation.T) + 1e-6 * np.eye(self.ndim)
        chol = np.linalg.cholesky(correlation) * scale[:, None]
        self._A = tf.constant(chol, tf.float32)
        self._A_np = chol
        self._sigma2 = tf.constant(np.sum(chol ** 2, axis=1), tf.float32)

    # ----- the graph: gradient, reflecting drift, leapfrog trajectory -----

    def _value_and_grad(self, x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            logp = self.log_prob_fn(x)
        grad = tape.gradient(logp, x)
        return logp, tf.where(tf.math.is_finite(grad), grad, tf.zeros_like(grad))

    def _drift(self, x, p, eps, A, sigma2):
        """x moves along the velocity A p for a time eps, reflected by the walls of the box."""
        if not self._box:
            return x + eps * tf.matmul(p, A, transpose_b=True), p
        remaining = tf.fill([self.n_walkers], eps)

        def cond(k, x, p, remaining):
            return (k < self.max_reflections) & tf.reduce_any(remaining > 0.0)

        def body(k, x, p, remaining):
            v = tf.matmul(p, A, transpose_b=True)
            safe = tf.where(v == 0.0, tf.ones_like(v), v)
            t = tf.where(v > 0.0, (self._hi - x) / safe,
                         tf.where(v < 0.0, (self._lo - x) / safe, tf.fill(tf.shape(v), np.float32(np.inf))))
            t = tf.maximum(t, 0.0)
            face = tf.argmin(t, axis=1, output_type=tf.int32)
            first = tf.reduce_min(t, axis=1)
            hit = first < remaining
            dt = tf.where(hit, first, remaining)
            x = x + dt[:, None] * v
            # reverse the momentum's component along the wall's normal A[face] / |A[face]| (whitened metric)
            turn = 2.0 * tf.gather(v, face, batch_dims=1) / tf.gather(sigma2, face)
            p = tf.where(hit[:, None], p - turn[:, None] * tf.gather(A, face), p)
            x = tf.clip_by_value(x, self._lo, self._hi)
            return k + 1, x, p, remaining - dt

        _, x, p, remaining = tf.while_loop(cond, body, [tf.constant(0), x, p, remaining])
        # more reflections than allowed (a corner): the rest of the step without walls, rejected if it leaves
        return x + remaining[:, None] * tf.matmul(p, A, transpose_b=True), p

    def _trajectory(self, x, p, logp, grad, eps, n_leap, A, sigma2):
        p = p + 0.5 * eps * tf.matmul(grad, A)

        def body(i, x, p, logp, grad):
            x, p = self._drift(x, p, eps, A, sigma2)
            logp, grad = self._value_and_grad(x)
            kick = tf.where(i + 1 < n_leap, eps, 0.5 * eps)
            return i + 1, x, p + kick * tf.matmul(grad, A), logp, grad

        _, x, p, logp, grad = tf.while_loop(lambda i, *_: i < n_leap, body, [tf.constant(0), x, p, logp, grad])
        return x, p, logp, grad

    def _chees_along(self, x, p, logp, grad, eps, n_leap, A, sigma2):
        """ChEES after 1, 2, ..., n_leap leapfrog steps of one trajectory from every walker: 1/4 of the mean over
        the walkers, weighted by the acceptance probability, of the change in squared (whitened) distance from
        the walkers' centre (Hoffman, Radul and Sountsov 2021)."""
        def white(z):
            return tf.transpose(tf.linalg.triangular_solve(A, tf.transpose(z), lower=True))

        y0 = white(x)
        d0 = tf.reduce_sum(tf.square(y0 - tf.reduce_mean(y0, axis=0)), axis=1)
        h0 = -logp + 0.5 * tf.reduce_sum(p * p, axis=1)
        p = p + 0.5 * eps * tf.matmul(grad, A)
        out = tf.TensorArray(tf.float32, size=n_leap)

        def body(i, x, p, logp, grad, out):
            x, p = self._drift(x, p, eps, A, sigma2)
            logp, grad = self._value_and_grad(x)
            kick = 0.5 * eps * tf.matmul(grad, A)
            p = p + kick                                    # the momentum at the same time as x
            alpha = tf.exp(tf.minimum(h0 + logp - 0.5 * tf.reduce_sum(p * p, axis=1), 0.0))
            alpha = tf.where(tf.math.is_finite(alpha), alpha, tf.zeros_like(alpha))
            y = white(tf.where(tf.math.is_finite(x), x, tf.zeros_like(x)))
            total = tf.reduce_sum(alpha) + 1e-30
            centre = tf.reduce_sum(alpha[:, None] * y, axis=0) / total
            d = tf.reduce_sum(tf.square(y - centre), axis=1)
            out = out.write(i, tf.reduce_sum(alpha * 0.25 * tf.square(d - d0)) / total)
            return i + 1, x, p + kick, logp, grad, out

        *_, out = tf.while_loop(lambda i, *_: i < n_leap, body, [tf.constant(0), x, p, logp, grad, out])
        return out.stack()

    # ----- one iteration -----

    def _propose(self, eps, n_leap):
        p0 = self._rng.standard_normal((self.n_walkers, self.ndim)).astype(np.float32)
        x1, p1, logp1, grad1 = self._trajectory_graph(
            tf.constant(self._pos), tf.constant(p0), tf.constant(self._logp), tf.constant(self._grad),
            tf.constant(eps, tf.float32), tf.constant(int(n_leap), tf.int32), self._A, self._sigma2)
        self.gradient_evaluations += int(n_leap)
        x1, p1, logp1, grad1 = x1.numpy(), p1.numpy(), logp1.numpy(), grad1.numpy()
        log_accept = ((logp1.astype(float) - 0.5 * np.sum(p1.astype(float) ** 2, axis=1))
                      - (self._logp.astype(float) - 0.5 * np.sum(p0.astype(float) ** 2, axis=1)))
        log_accept = np.where(np.isnan(log_accept) | ~np.isfinite(logp1), -np.inf, log_accept)
        return x1, p1, logp1, grad1, log_accept

    def _iterate(self, eps, n_leap):
        x0 = self._pos
        x1, p1, logp1, grad1, log_accept = self._propose(eps, n_leap)
        accepted = np.log(self._rng.uniform(size=self.n_walkers)) < log_accept
        self._pos = np.where(accepted[:, None], x1, x0)
        self._logp = np.where(accepted, logp1, self._logp)
        self._grad = np.where(accepted[:, None], grad1, self._grad)
        return x0, x1, p1, np.exp(np.minimum(log_accept, 0.0)), accepted

    def _first_step_size(self):
        """A step size whose single leapfrog step is accepted about as often as the target (doubling or halving
        from 1 / D^(1/4) in whitened units); the walkers do not move."""
        eps = float(self.ndim) ** -0.25
        accept = lambda e: float(np.mean(np.exp(np.minimum(self._propose(e, 1)[-1], 0.0))))
        direction = 1.0 if accept(eps) > self.target_accept else -1.0
        for _ in range(30):
            trial = eps * 2.0 ** direction
            if (accept(trial) > self.target_accept) != (direction > 0):
                break
            eps = trial
        return eps

    def _choose_trajectory(self, eps):
        """T that maximises the ChEES rate, ChEES per gradient, of jittered trajectories: with t = 2 h T and
        h uniform, an iteration takes 1 to N = 2 T / eps leapfrog steps, (N + 1) / 2 on average, and its expected
        ChEES is the mean of ChEES after 1 to N steps, measured along one trajectory from every walker (the
        walkers do not move). The probe covers t up to 3 pi in whitened units (six quarter periods of a well
        whitened Gaussian, whose best T is about 0.8) and is doubled while the best N is at its end."""
        n_probe = int(min(self.max_leapfrog, max(8, np.ceil(3.0 * np.pi / eps))))
        while True:
            p0 = self._rng.standard_normal((self.n_walkers, self.ndim)).astype(np.float32)
            chees = self._chees_graph(tf.constant(self._pos), tf.constant(p0), tf.constant(self._logp),
                                      tf.constant(self._grad), tf.constant(eps, tf.float32),
                                      tf.constant(n_probe, tf.int32), self._A, self._sigma2).numpy().astype(float)
            self.gradient_evaluations += n_probe
            n = np.arange(1, n_probe + 1)
            rate = np.where(np.isfinite(chees), chees, 0.0).cumsum() / n / ((n + 1) / 2.0)
            best = int(np.argmax(rate)) + 1
            if best < n_probe or n_probe >= self.max_leapfrog:
                break
            n_probe = min(self.max_leapfrog, 2 * n_probe)
        self.probes.append(dict(step_size=float(eps), steps=int(best), probe=int(n_probe),
                                rate=float(rate[best - 1])))
        return 0.5 * best * eps

    def _leapfrog_steps(self, eps, trajectory, iteration):
        t = 2.0 * van_der_corput(iteration + 1) * trajectory
        return int(np.clip(np.ceil(t / eps), 1, self.max_leapfrog))

    def _whiten(self, x):
        from scipy.linalg import solve_triangular

        return solve_triangular(self._A_np, np.asarray(x, float).T, lower=True).T

    # ----- warm-up -----

    def _warmup(self, iterations, max_mean_leapfrog=None):
        """max_mean_leapfrog: stop with HMCTooCostly when the iterations of a metric window from the second on
        (the first runs on the starting metric) average more leapfrog steps than this, or the chain's own
        trajectory would (its length over its step size, at the end)."""
        windows = warmup_windows(iterations)
        ends = [end for _, end in windows]
        self.probes = []
        leaps, per_window = [], []

        def too_costly(iteration, mean, eps):
            per_window.append([int(iteration), float(mean)])
            if max_mean_leapfrog is not None and mean > max_mean_leapfrog:
                raise HMCTooCostly(dict(iteration=int(iteration), leapfrog_per_iteration=float(mean),
                                        limit=float(max_mean_leapfrog), step_size=float(eps),
                                        gradient_evaluations=int(self.gradient_evaluations),
                                        leapfrog_per_window=per_window))
        eps = self._first_step_size()
        trajectory = self._choose_trajectory(eps)

        def restart(eps):
            return dict(mu=np.log(10.0 * eps), h_bar=0.0, log_eps_bar=0.0, t=0)

        dual = restart(eps)
        window, history = [], []
        # Where stuck walkers are moved: the end of the initial buffer, of every window, and the middle of the final
        # buffer (so that a walker moved there has decorrelated from its donor before the chain starts).
        tail = ends[-1] if ends else 0
        checks = sorted({windows[0][0]} | set(ends) if windows else set()) + [tail + (iterations - tail) // 2]
        accepts, since, reseated = np.zeros(self.n_walkers, int), 0, []
        for it in range(iterations):
            n_leap = self._leapfrog_steps(eps, trajectory, it)
            leaps.append(n_leap)
            _, _, _, alpha, accepted = self._iterate(eps, n_leap)
            accepts, since = accepts + accepted, since + 1
            # step size: dual averaging (Hoffman and Gelman 2014, gamma 0.05, t0 10, kappa 0.75)
            dual["t"] += 1
            t = dual["t"]
            dual["h_bar"] += (self.target_accept - float(np.mean(alpha)) - dual["h_bar"]) / (t + 10.0)
            log_eps = dual["mu"] - np.sqrt(t) / 0.05 * dual["h_bar"]
            weight = t ** -0.75
            dual["log_eps_bar"] = weight * log_eps + (1.0 - weight) * dual["log_eps_bar"]
            eps = float(np.exp(log_eps))
            history.append((float(np.mean(alpha)), eps, trajectory, n_leap))
            if any(start <= it < end for start, end in windows):
                window.append(self._pos.copy())
            stuck = np.zeros(self.n_walkers, bool)
            if it + 1 in checks:
                stuck = self._reseat(accepts, since)
                reseated.append(int(stuck.sum()))
                accepts, since = np.zeros(self.n_walkers, int), 0
            if it + 1 in ends:   # a new metric from the window's positions, pooled over every walker that moved
                k = ends.index(it + 1)
                if k:            # the cost of a window on a metric of the walkers' own (not the first window's)
                    too_costly(it + 1, np.mean(leaps[ends[k - 1]: it + 1]), eps)
                pooled = np.concatenate([row[~stuck] for row in window]).astype(float)
                n = len(pooled)
                covariance = np.cov(pooled, rowvar=False)
                covariance = n / (n + 5.0) * covariance + 5.0 / (n + 5.0) * 1e-3 * np.diag(np.diag(covariance))
                self.set_metric(covariance)
                window = []
                eps = self._first_step_size()
                trajectory = self._choose_trajectory(eps)
                dual = restart(eps)
        self.step_size = float(np.exp(dual["log_eps_bar"])) if dual["t"] else eps
        # T once more, measured with the step size the chain will use
        self.trajectory_length = self._choose_trajectory(self.step_size)
        # the chain's mean leapfrog steps per iteration, ceil(2 h T / step) with h uniform in (0, 1)
        too_costly(iterations, self.trajectory_length / self.step_size + 0.5, self.step_size)
        self.warmup = dict(iterations=int(iterations), windows=[[int(a), int(b)] for a, b in windows],
                           step_size=self.step_size, trajectory_length=self.trajectory_length,
                           leapfrog_per_window=per_window,
                           last_accept=float(np.mean([a for a, *_ in history[-max(1, iterations // 10):]])),
                           probes=self.probes, reseated=reseated, gradient_evaluations=int(self.gradient_evaluations))

    def _reseat(self, accepts, iterations):
        """Walkers that accepted less than a quarter of the target's share of their proposals since the last check
        (stuck, as where they started out in a steep tail, the quartic arms of a banana, the step size that suits
        the bulk is unstable and every trajectory is rejected) move to the positions of other walkers drawn at
        random. A walker that accepts at the target rate does that with a probability of about 1e-6 over 15
        iterations. Warm-up only: the chain's walkers are never moved."""
        stuck = accepts < 0.25 * self.target_accept * iterations
        healthy = np.flatnonzero(~stuck)
        if not stuck.any() or len(healthy) < 2:
            return np.zeros(self.n_walkers, bool)
        donors = self._rng.choice(healthy, int(stuck.sum()))
        self._pos[stuck], self._logp[stuck], self._grad[stuck] = self._pos[donors], self._logp[donors], self._grad[donors]
        return stuck

    # ----- the BaseSampler interface -----

    def run(self, n_steps, initial_positions=None, burn_in=0, progress=False, thin=1, chunk_size=None,
            max_steps=None, max_mean_leapfrog=None):
        """n_steps iterations after a warm-up of burn_in iterations (step size, mass matrix, trajectory length);
        every thin-th iteration stored. Without a warm-up the metric is the walkers' covariance, the step size is
        found by a probe, and T is the starting trajectory length.

        max_steps: while walker_settling fails on the stored chain, the walkers run another n_steps iterations
        and only those are kept, until it passes or max_steps iterations have run in all (`settling` has every
        block's checks, `settled` the last one's verdict). None: one block, checked but never extended.

        max_mean_leapfrog: the warm-up stops with HMCTooCostly once the iterations of a metric window, from the
        second window on, average more leapfrog steps than this, or the chain's trajectory would at the end of the
        warm-up (`warmup["leapfrog_per_window"]` has each: [iteration, mean]). None: no limit; no check either
        without a warm-up. Against a hard wall that is not the box's (another mode's region, sampling/modes.py)
        the step size can collapse: on a 22-parameter axion network four small modes, each a sliver of region next
        to the main mode, took a step of 0.001 against the main mode's 0.17 and 125 leapfrog steps per iteration
        (7 December 2026)."""
        if initial_positions is not None:
            self._initialize(initial_positions)
        if self._pos is None:
            raise ValueError("Sampler not initialized. Provide initial_positions.")
        if burn_in:
            self._warmup(int(burn_in), max_mean_leapfrog)
        elif self.step_size is None:
            self.probes = []
            self.step_size = self._first_step_size()
            self.trajectory_length = self._choose_trajectory(self.step_size)
        n_steps = int(n_steps)
        limit = n_steps if max_steps is None else max(n_steps, int(max_steps))
        self.settling, self.sampling_iterations = [], 0
        while True:
            self._block(n_steps, thin, offset=self.sampling_iterations)
            self.sampling_iterations += n_steps
            check = walker_settling(self._log_prob[: self._n_rows])
            self.settling.append(dict(check, iterations=int(self.sampling_iterations)))
            self.settled = check["settled"]
            if self.settled or self.sampling_iterations + n_steps > limit:
                break
        if self._n_rows > 1:
            self._max_tau = float(np.max(integrated_time(self._chain[: self._n_rows], thin=max(1, int(thin)))))

    def _block(self, n_steps, thin, offset=0):
        """n_steps iterations of the chain, every thin-th stored (the chain so far is replaced)."""
        thin = max(1, int(thin))
        n_rows = (n_steps + thin - 1) // thin
        self._chain = np.empty((n_rows, self.n_walkers, self.ndim), dtype=np.float32)
        self._log_prob = np.empty((n_rows, self.n_walkers), dtype=np.float32)
        self._n_rows = 0
        accept_count = np.zeros(self.n_walkers, int)
        alpha_sum, leap = 0.0, 0
        for it in range(int(n_steps)):
            n_leap = self._leapfrog_steps(self.step_size, self.trajectory_length, offset + it)
            leap += n_leap
            _, _, _, alpha, accepted = self._iterate(self.step_size, n_leap)
            accept_count += accepted
            alpha_sum += float(np.mean(alpha))
            if it % thin == 0:
                self._chain[self._n_rows] = self._pos
                self._log_prob[self._n_rows] = self._logp
                self._n_rows += 1
        self._accept_count = accept_count
        self._n_proposals = int(n_steps)
        self.sampling_leapfrog = int(leap)
        self.mean_accept_prob = alpha_sum / max(1, int(n_steps))
        # walkers that hardly moved in the chain: a warning, nothing is changed after the warm-up
        self.stuck_walkers = int(np.sum(accept_count < 0.05 * max(1, int(n_steps))))

    def chain(self, discard=0, thin=1):
        return self._chain[discard: self._n_rows: thin]

    def log_prob(self, discard=0, thin=1):
        return self._log_prob[discard: self._n_rows: thin]

    def last_positions(self):
        return np.array(self._pos)

    def acceptance_fraction(self):
        return tf.constant(self._accept_count / max(1, self._n_proposals), tf.float32)

    @property
    def max_tau(self):
        """In iterations."""
        return self._max_tau

    @property
    def n_steps_run(self):
        return self._n_proposals

    def reset(self):
        self._pos = None
        self._reset_state()
