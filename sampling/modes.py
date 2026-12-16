"""The modes of a posterior that a T = 1 chain cannot travel between, and T = 1 samples and the
evidence of each. For a surrogate network: no true calls.

A tempered chain (the loop's acquisition chain) visits every mode; its split between them is
not a good estimate of their weights at T = 1, and a T = 1 chain stays where it starts. So:

  1. an ensemble started on the tempered chain is cooled to T = 1, and every walker then
     climbs to its local maximum (projected gradient ascent, as the audit's search);
  2. two maxima are in the same mode when the straight path between them never dips more than
     `barrier` log-units below the lower of the two; the connected groups are the modes, and a
     walker belongs to the mode of its maximum (groups holding less than `min_share` of the
     walkers are dropped and reported). The maxima, not the walkers, are compared: a walker of
     a T = 1 chain sits some ndim/2 log-units under its peak, which hides a barrier of that
     size, and one stranded on the barrier would join the two sides;
  3. each mode gets its own T = 1 chain, started on its walkers and kept in its region (the
     region of a mode: where its Gaussian, fitted to its T = 1 walkers, is the nearest);
  4. the evidence of each mode, the integral of exp(log-likelihood) over its region, by bridge
     sampling between the mode's chain and a Gaussian mixture fitted to the walkers of one half
     of it, bridged with the other half (with bridge_split="ensembles", the chain runs as
     independent ensembles and the halves are halves of them). The weights of the modes are the
     ratios of the evidences.

With one mode, steps 1 and 3 are a T = 1 chain and step 4 its evidence.

Step 2 by measured mixing (`mixing`, opt-in). A fixed `barrier` stands in for "a T = 1 chain
cannot travel between them", and how high a barrier a chain crosses depends on the dimension:
measured with this module's own chain on two equal Gaussians, 512 walkers and 10 000 steps
still mix across 6 log-units with 16 parameters and no longer across 3 to 4 with 58. With
`mixing` set, the maxima are first grouped with a low `candidate_barrier` (dips under it are
the network's own wiggles) into candidate basins, a free T = 1 chain of the same length as the
modes' chains is run over all of them, and two basins are one mode when that chain forgets
which of the two it started in: with a = P(in A at t + lag | in A at t) and b = P(in A at
t + lag | in B at t), both among the walkers found in A or B at t + lag, the memory a - b is 1
for basins that never exchange a walker and 0 for basins that exchange them freely. It is
measured at half the chain's length and squared (what is left after the whole chain); basins
whose memory is at most `mixing` are merged. The chain, the walkers and the number of steps
are the ones the modes will be sampled with, so the answer is about them. Where a walker is, is
decided by letting it climb: it is in the basin of the highest maximum the point it reaches is
joined to, the rule by which the candidate basins place a stalled climb (assign_basins).
"""

import time

import numpy as np

_BATCH = 16384


class NoModeFound(RuntimeError):
    """No group of cooled walkers reaches min_share: the network has no mode to draw posterior
    samples from. Seen on a network far from converged, whose surface is so rough that nearly
    every walker climbs to a maximum of its own."""


def split_evenly(n, parts):
    """n as `parts` whole numbers that differ by at most one, the larger ones first."""
    base, extra = divmod(int(n), int(parts))
    return [base + (1 if k < extra else 0) for k in range(parts)]


def as_numpy(predict):
    """A TensorFlow log-likelihood (n, ndim) -> (n,) as a NumPy function, evaluated in batches."""
    import tensorflow as tf

    def values(points):
        points = np.asarray(points, np.float32)
        return np.concatenate([
            np.asarray(predict(tf.constant(points[i:i + _BATCH])), float).reshape(-1)
            for i in range(0, len(points), _BATCH)]) if len(points) else np.zeros(0)

    return values


BOX_RATES = (0.01, 1e-4)        # Adam's step in box units, first and last
WHITENED_RATES = (0.3, 1e-5)    # in units of the climbing points' own spread


def climb(predict, points, lower, upper, steps=600, rates=None, whiten=False, frame=None):
    """The local maximum each point climbs to: Adam, projected onto the box, the step shrinking
    from rates[0] to rates[1]; the highest point visited is returned.

    whiten=False: Adam in box units, rates BOX_RATES unless given. whiten=True: Adam in
    coordinates whitened by the points' own spread, x = lower + width (m + L v) with m and L L^T
    the mean and covariance of the points in box units, rates WHITENED_RATES (in units of that
    spread) unless given; after each step the point is put back into the box and v follows it.
    With fewer than 2 (ndim + 1) points the climb is in box units (whitening() says when).
    frame: (mean, lower Cholesky factor) in box units to whiten by instead of the points' own
    spread (the mixing test's within-basin frame, within_basin_frame); implies whiten.

    Why whitened (acquisition.boost.climb, the default since 7 December 2026): Adam scales each
    box coordinate on its own, and cannot follow a posterior whose widths differ by orders of
    magnitude along directions that are not the box's axes. Measured on the twisted Gaussians of
    the dimension-scaling study (widths 0.1 to 10 along random directions, box +-10 marginal sd;
    512 exact posterior draws climbing, the exact likelihood): in box units the climbs ended a
    median 16 log-units under the maximum at 40 parameters with one twisted pair (3 of 512
    within the boost's barrier of 4), 1.5 for the plain Gaussian, 4.3 for the Gaussian at 80; the
    runs' boosts dropped 400-500 of their 512 cooled walkers at 40 parameters and found no mode
    at all in 17 of 30 iterations of the two twisted runs. Whitened, every climb ended within
    the barrier at 10 to 160 parameters, the median within 1e-7 of the maximum (box units: 0 to
    10 of 512 within it at 160). The steps: (0.01, 1e-4) in whitened units
    travel too little (40 parameters, one pair: median 2 under the maximum); (0.3, 1e-5) also
    brings walkers three times as widely spread as the posterior within the barrier (464-505 of
    512 at 10 to 160 parameters); (1, 1e-5) and (3, 1e-5) overshoot on the curved ridges."""
    import tensorflow as tf

    lower, width = np.asarray(lower, float), np.asarray(upper, float) - np.asarray(lower, float)
    start = np.clip((np.asarray(points, float) - lower) / width, 0.0, 1.0)
    if frame is None:
        frame = whitening(start) if whiten else None
    if rates is None:
        rates = BOX_RATES if frame is None else WHITENED_RATES
    lo_t, width_t = tf.constant(lower, tf.float32), tf.constant(width, tf.float32)
    if frame is None:
        def to_box(v):
            return v

        def from_box(u):
            return u
        v = tf.Variable(start, dtype=tf.float32)
    else:
        mean_t, factor_t = tf.constant(frame[0], tf.float32), tf.constant(frame[1], tf.float32)

        def to_box(v):
            return mean_t + tf.matmul(v, factor_t, transpose_b=True)

        def from_box(u):
            return tf.transpose(tf.linalg.triangular_solve(factor_t, tf.transpose(u - mean_t), lower=True))
        v = tf.Variable(np.linalg.solve(frame[1], (start - frame[0]).T).T, dtype=tf.float32)
    rate = tf.Variable(rates[0], dtype=tf.float32, trainable=False)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lambda: rate)
    best_u = tf.Variable(tf.constant(start, tf.float32))
    best_f = tf.Variable(predict(lo_t + best_u * width_t))

    @tf.function
    def ascend():
        with tf.GradientTape() as tape:
            u = to_box(v)
            f = predict(lo_t + u * width_t)
            loss = -tf.reduce_sum(f)
        better = f > best_f
        best_f.assign(tf.where(better, f, best_f))
        best_u.assign(tf.where(better[:, None], u, best_u))
        optimizer.apply_gradients([(tape.gradient(loss, v), v)])
        v.assign(from_box(tf.clip_by_value(to_box(v), 0.0, 1.0)))

    for step in range(steps):
        rate.assign(rates[0] * (rates[1] / rates[0]) ** (step / max(1, steps - 1)))
        ascend()
    u = to_box(v)
    f = predict(lo_t + u * width_t)
    better = f > best_f
    best_u.assign(tf.where(better[:, None], u, best_u))
    return (lower + np.clip(best_u.numpy().astype(float), 0.0, 1.0) * width).astype(np.float32)


def whitening(start, floor=1e-10):
    """(mean, lower Cholesky factor of the covariance) of points in box units, for
    climb(whiten=True); None with fewer than 2 (ndim + 1) points, or when the covariance is not
    positive definite. `floor` is added to the variances (box units squared, a spread of 1e-5 of
    the box): walkers piled on a bound in one coordinate do not make the factor singular."""
    start = np.asarray(start, float)
    n, ndim = start.shape
    if n < 2 * (ndim + 1):
        return None
    try:
        return start.mean(axis=0), np.linalg.cholesky(np.cov(start, rowvar=False) + floor * np.eye(ndim))
    except np.linalg.LinAlgError:
        return None


def within_basin_frame(points, labels, lower, upper, floor=1e-10):
    """(mean, lower Cholesky factor) in box units of the spread of `points` about the mean of
    their own basin (`labels`, -1: left out), pooled over the basins: the frame climb() whitens
    by in the mixing test. The points' own spread, which whitening() takes, is set by the
    distance between the modes when there are several; a climb whose first steps are a fraction
    of that is thrown from one mode into the other (on a 16-parameter SINU network about 5% of
    the climbs, 8 December 2026). None when there are too few points or the covariance is not
    positive definite (whitening()'s rule)."""
    lower, width = np.asarray(lower, float), np.asarray(upper, float) - np.asarray(lower, float)
    u = np.clip((np.asarray(points, float) - lower) / width, 0.0, 1.0)
    labels = np.asarray(labels)
    keep = labels >= 0
    u, labels = u[keep], labels[keep]
    n, ndim = u.shape
    groups = np.unique(labels)
    if n - len(groups) < 2 * (ndim + 1):
        return None
    centred = np.concatenate([u[labels == g] - u[labels == g].mean(axis=0) for g in groups])
    covariance = centred.T @ centred / (n - len(groups))
    try:
        return u.mean(axis=0), np.linalg.cholesky(covariance + floor * np.eye(ndim))
    except np.linalg.LinAlgError:
        return None


def _paths(values, points, interior):
    """f at the points, and for every pair (i, j) the lowest value on the straight path between."""
    points = np.asarray(points, float)
    f = values(points)
    i, j = np.triu_indices(len(points), 1)
    lowest = np.full(len(i), np.inf)
    for s in np.linspace(0.0, 1.0, interior + 2)[1:-1]:
        lowest = np.minimum(lowest, values(points[i] + s * (points[j] - points[i])))
    return f, i, j, lowest


def _components(n, f, i, j, lowest, barrier):
    """Maxima joined by paths that dip less than `barrier`: (group of every point, number of
    groups, which points are maxima, the joins before the stalled climbs were taken out)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    near = lowest >= np.minimum(f[i], f[j]) - barrier
    # A climb that stalled on a slope or a saddle is not a maximum, and one on the saddle would
    # join the two sides: a point more than `barrier` under a point it is joined to is left out.
    above = np.full(n, -np.inf)
    np.maximum.at(above, i[near], f[j[near]])
    np.maximum.at(above, j[near], f[i[near]])
    top = f >= above - barrier
    joined = near & top[i] & top[j]
    graph = coo_matrix((np.ones(int(joined.sum())), (i[joined], j[joined])), shape=(n, n))
    count, raw = connected_components(graph, directed=False)
    return raw, count, top, near


def find_modes(values, points, barrier, min_share=0.02, interior=8):
    """Labels 0, 1, ... of `points` (local maxima), by size; -1 for points of groups below
    min_share. Returns (labels, number of modes)."""
    points = np.asarray(points, float)
    n = len(points)
    f, i, j, lowest = _paths(values, points, interior)
    raw, count, top, _ = _components(n, f, i, j, lowest, barrier)
    sizes = np.bincount(raw[top], minlength=count)
    kept = np.flatnonzero(sizes >= max(2, min_share * n))
    kept = kept[np.argsort(-sizes[kept], kind="stable")]
    relabel = np.full(count, -1)
    relabel[kept] = np.arange(len(kept))
    return np.where(top, relabel[raw], -1), len(kept)


def find_basins(values, points, barrier, interior=8, return_maxima=False):
    """The candidate basins of the mixing test: `points` (local maxima) grouped as in find_modes
    with a low `barrier`, but nothing is dropped. A stalled climb goes to the basin of the
    highest point it is joined to (it lies on that hill; left out of the grouping, it cannot
    join two hills). Returns (labels 0, 1, ... by size, number of basins, dips): dips[a, b]
    is the smallest dip found on a straight path between a maximum of a and one of b; with
    return_maxima also which of `points` are maxima (not stalled climbs), for assign_basins."""
    points = np.asarray(points, float)
    n = len(points)
    f, i, j, lowest = _paths(values, points, interior)
    raw, count, top, near = _components(n, f, i, j, lowest, barrier)
    label = np.where(top, raw, -1)
    best = np.full(n, -1)                       # the highest point each stalled climb is joined to
    height = np.full(n, -np.inf)
    for a, b in ((i[near], j[near]), (j[near], i[near])):
        better = f[b] > height[a]
        order = np.argsort(f[b][better], kind="stable")      # the highest written last
        best[a[better][order]] = b[better][order]
        np.maximum.at(height, a, f[b])
    for k in np.argsort(-f, kind="stable"):                   # a higher stalled climb is settled first
        if label[k] < 0:
            label[k] = label[best[k]] if best[k] >= 0 and label[best[k]] >= 0 else count
            count += label[k] == count
    used, label = np.unique(label, return_inverse=True)
    sizes = np.bincount(label)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    label = rank[label]
    dips = np.full((len(order), len(order)), np.inf)
    dip = np.minimum(f[i], f[j]) - lowest
    maxima = top[i] & top[j]
    np.minimum.at(dips, (label[i[maxima]], label[j[maxima]]), dip[maxima])
    dips = np.minimum(dips, dips.T)
    np.fill_diagonal(dips, 0.0)
    return (label, len(order), dips) + ((top,) if return_maxima else ())


def mixing_memory(labels, lag, basins=None):
    """How much a chain remembers, `lag` stored steps later, which of two basins it was in.

    labels: (stored steps, walkers) basin of every walker at every stored step (-1: none).
    Returns (memory, counts): counts[a, b] is the number of (step, walker) pairs found in a
    and, `lag` steps later, in b; memory[a, b] = counts[a, a] / (counts[a, a] + counts[a, b])
    - counts[b, a] / (counts[b, a] + counts[b, b]), 1 when no walker changes between a and b,
    0 when where a walker is does not depend on where it was (nan when one of the two was
    never occupied)."""
    labels = np.asarray(labels)
    k = int(labels.max()) + 1 if basins is None else int(basins)
    return _memory(labels[:-lag].ravel(), labels[lag:].ravel(), k)


def _memory(before, after, k):
    seen = (before >= 0) & (after >= 0)
    counts = np.zeros((k, k))
    np.add.at(counts, (before[seen], after[seen]), 1.0)
    stay = np.diag(counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        memory = stay[:, None] / (stay[:, None] + counts) - counts.T / (counts.T + stay[None, :])
    np.fill_diagonal(memory, 0.0)
    return memory, counts


def assign_basins(predict, values, points, peaks, basin, lower, upper, rng, representatives=48,
                  interior=8, chunk=1024, whiten_climb=True, maxima=None, barrier=1.0, frame=None):
    """The basin each of `points` lies in: every point climbs, and is placed by the rule
    find_basins places a stalled climb by. It takes the basin (`basin`, >= 0, of the known
    `peaks`) of the highest maximum it is joined to: the straight path from it to that maximum
    dips no more than `barrier` (the candidate barrier) under the lower of the two ends. Joined
    to none, it takes the basin of the maximum to which the path dips least. Up to
    `representatives` maxima stand for a basin, the highest among them, so that a long ridge is
    not judged from its summit alone. maxima: which of `peaks` are maxima (find_basins(...,
    return_maxima=True)); stalled climbs among the peaks do not stand for a basin (one that
    has nothing else keeps its highest point). frame: whiten the climbs by this frame
    (within_basin_frame) instead of the points' own spread. Returns (labels, dips): the dip to the maximum
    chosen, at least 0, over `barrier` when the point is on a hill none of the known maxima is
    on.

    Before 8 December 2026 every peak stood for its basin and the basin was the one with the
    smallest dip, counted from the lower end and not clipped at 0. A path from a summit down to
    a stalled climb far down a slope never falls under that climb, so its "dip" is negative,
    and the basin holding the lowest stalled climb took nearly every position: on a 22-parameter
    axion network (H0WC comb) only 21% of the basins' own maxima were placed in their own
    basin, one basin of 43 cooled walkers took 6704 of 8192 positions, basins that got none had
    no measured memory ("0 of 0 walker positions") and stayed separate modes, 4 in all. With
    this rule 98.6% of the peaks (all the maxima) are placed in their own basin, and the same
    chain mixed the 20 basins into one mode."""
    count = int(basin.max()) + 1
    peaks = np.asarray(peaks, float)
    height = values(peaks)
    stands = np.ones(len(peaks), bool) if maxima is None else np.asarray(maxima, bool)
    chosen, owner = [], []
    for c in range(count):
        members = np.flatnonzero(basin == c)
        if not len(members):
            continue
        if stands[members].any():
            members = members[stands[members]]
        else:                    # stalled climbs only: the highest stands for the basin
            members = members[[np.argmax(height[members])]]
        take = members if len(members) <= representatives else np.unique(np.r_[
            members[np.argmax(height[members])], rng.choice(members, representatives - 1, replace=False)])
        chosen.append(take)
        owner.append(np.full(len(take), c))
    chosen, owner = np.concatenate(chosen), np.concatenate(owner)
    anchors, anchor_height = peaks[chosen], height[chosen]
    tops = climb(predict, points, lower, upper, whiten=whiten_climb,
                 frame=frame if whiten_climb else None).astype(float)
    top_height = values(tops)
    labels, dips = np.empty(len(tops), int), np.empty(len(tops))
    for start in range(0, len(tops), chunk):
        block = tops[start:start + chunk]
        lowest = np.full((len(block), len(anchors)), np.inf)
        for t in np.linspace(0.0, 1.0, interior + 2)[1:-1]:
            path = block[:, None, :] + t * (anchors[None] - block[:, None, :])
            lowest = np.minimum(lowest, values(path.reshape(-1, path.shape[2])).reshape(len(block), -1))
        # the dip under the lower end, at least 0 (the ends are on the path too)
        dip = np.maximum(np.minimum(top_height[start:start + chunk, None], anchor_height[None]) - lowest, 0.0)
        joined = dip <= barrier
        pick = np.where(joined.any(axis=1), np.argmax(np.where(joined, anchor_height[None], -np.inf), axis=1),
                        dip.argmin(axis=1))
        labels[start:start + chunk] = owner[pick]
        dips[start:start + chunk] = dip[np.arange(len(block)), pick]
    return labels, dips


class Regions:
    """The box divided among the modes: a point belongs to the mode whose Gaussian (mean and
    covariance of its T = 1 walkers, in box units) is nearest in Mahalanobis distance plus
    log-determinant. Between well separated modes the boundary runs through the barrier, where
    there is no posterior to speak of, so its exact course does not matter."""

    def __init__(self, clouds, lower, upper, groups=None):
        """groups: optional, the mode of every cloud (several basins that mix are one mode:
        its region is where any of its basins' Gaussians is the nearest)."""
        self.lower, self.width = np.asarray(lower, float), np.asarray(upper, float) - np.asarray(lower, float)
        self.groups = np.arange(len(clouds)) if groups is None else np.asarray(groups, int)
        ndim = len(self.lower)
        self.means, self.whiten, self.logdet = [], [], []
        for cloud in clouds:
            u = (np.asarray(cloud, float) - self.lower) / self.width
            cov = np.cov(u, rowvar=False) if len(u) > ndim + 1 else np.diag(u.var(axis=0))
            chol = np.linalg.cholesky(np.atleast_2d(cov) + 1e-10 * np.eye(ndim))
            self.means.append(u.mean(axis=0))
            self.whiten.append(np.linalg.inv(chol).T)
            self.logdet.append(2.0 * np.log(np.diag(chol)).sum())
        self.means, self.whiten, self.logdet = map(np.array, (self.means, self.whiten, self.logdet))

    def __len__(self):
        return int(self.groups.max()) + 1

    def labels(self, points):
        u = (np.asarray(points, float) - self.lower) / self.width
        z = np.einsum("knd,kde->kne", u[None] - self.means[:, None], self.whiten)
        return self.groups[np.argmin((z ** 2).sum(axis=2) + self.logdet[:, None], axis=0)]

    def labels_tf(self, x):
        import tensorflow as tf

        u = (x - tf.constant(self.lower, tf.float32)) / tf.constant(self.width, tf.float32)
        z = tf.einsum("knd,kde->kne", u[None] - tf.constant(self.means, tf.float32)[:, None],
                      tf.constant(self.whiten, tf.float32))
        nearest = tf.argmin(tf.reduce_sum(z ** 2, axis=2) + tf.constant(self.logdet, tf.float32)[:, None],
                            axis=0, output_type=tf.int32)
        return tf.gather(tf.constant(self.groups, tf.int32), nearest)


def _ensemble(predict, lower, upper, n_walkers, regions=None, groups=1, kind="aies", seed=None, options=None):
    """An AIES sampler of predict (inside the box, and inside one region when `regions` is
    given) whose temperature and region are set between runs: (sampler, beta, target).
    groups: independent ensembles side by side (sampling/aies.py). kind "hmc": independent HMC
    chains instead (sampling/hmc.py), whose walls are the box's, with `options` for HMCSampler."""
    import tensorflow as tf

    from sampling.base import build_sampler

    lo, hi = tf.constant(lower, tf.float32), tf.constant(upper, tf.float32)
    beta = tf.Variable(1.0, dtype=tf.float32, trainable=False)
    target = tf.Variable(0, dtype=tf.int32, trainable=False)

    def log_prob(x):
        ok = tf.reduce_all((x >= lo) & (x <= hi), axis=1)
        if regions is not None:
            ok = ok & (regions.labels_tf(x) == target)
        return tf.where(ok, predict(x), -float("inf")) * beta

    if kind == "hmc":
        return build_sampler("hmc", n_walkers, len(lower), log_prob, lower=lower, upper=upper, groups=groups,
                             seed=seed, **(options or {})), beta, target
    return build_sampler("aies", n_walkers, len(lower), log_prob,
                         **({} if groups == 1 else {"groups": groups})), beta, target


def _ladder(hot, cold, ratio):
    stages = max(1, int(np.ceil(np.log(hot / cold) / np.log(ratio) - 1e-9)))
    return list(np.geomspace(hot, cold, stages + 1)[1:])


def _cool(sampler, beta, positions, temperatures, steps):
    for temperature in temperatures:
        beta.assign(1.0 / temperature)
        sampler.run(n_steps=steps, initial_positions=positions, progress=False,
                    thin=max(1, steps // 4), chunk_size=5000)
        # The ensemble after the stage's last step. chain()[-1] is the row stored at three
        # quarters of the stage: its last quarter was computed and thrown away, at every
        # temperature of every boost.
        positions = sampler.last_positions()
    return positions


def _fill(cloud, n, lower, upper, accept, rng):
    """n distinct starting walkers from the points of one mode: the points themselves, then
    copies moved by a tenth of the cloud's spread (kept only inside the box and the region)."""
    cloud = np.asarray(cloud, float)
    if len(cloud) >= n:
        return cloud[rng.choice(len(cloud), n, replace=False)].astype(np.float32)
    ndim = cloud.shape[1]
    spread = (np.linalg.cholesky(np.cov(cloud, rowvar=False) + 1e-12 * np.diag((upper - lower) ** 2))
              if len(cloud) > ndim + 1 else np.diag(np.maximum(cloud.std(axis=0), 1e-3 * (upper - lower))))
    out = [cloud]
    need = n - len(cloud)
    for _ in range(50):
        if need <= 0:
            break
        base = cloud[rng.integers(0, len(cloud), 2 * need)]
        trial = (base + 0.1 * rng.normal(size=base.shape) @ spread.T).astype(np.float32)
        good = trial[np.all((trial >= lower) & (trial <= upper), axis=1) & accept(trial)][:need]
        out.append(good)
        need -= len(good)
    if need > 0:
        out.append(cloud[rng.integers(0, len(cloud), need)])
    return np.concatenate(out).astype(np.float32)


def _ensemble_labels(walkers, groups):
    """The group of every walker of an AIES sampler with `groups` independent ensembles (sampling/aies.py)."""
    return (np.arange(walkers) % (walkers // 2)) // (walkers // (2 * groups))


# The ways to split 2 or 4 ensembles into two halves of ensembles: each is used in both directions.
ENSEMBLE_PAIRINGS = {2: [(0,)], 4: [(0, 1), (0, 2), (0, 3)]}
# The correlation of a halving of ensembles with its mirror (mixture fitted to A and bridged with B,
# and fitted to B and bridged with A), as a share of a halving's variance. They share no walker, so
# the first-order error gives them none, but the second-order products of each fit's and each
# sample's fluctuations correlate them: 0.14 +- 0.05 with 2 ensembles and 0.15 +- 0.05 with 4 over
# 140 chains of two 44-parameter Gaussians (5 December 2026). Without it the error read 0.88 and 0.93
# of the scatter between chains; with it 1.01 +- 0.06 for both.
MIRROR_CORRELATION = 0.15


def _halves(count, walkers, repeat, rng, split="walkers", ensembles=2):
    """Rows of a chain of `count` rows, (stored step, walker) as chain().reshape(-1, ndim) has
    them, in two halves that do not depend on each other: the walkers of a random half and the
    others, drawn afresh at every repeat; for one walker the first and the second half of its
    steps, in turn. split "time": the walkers of the random half over one half of the stored
    steps and the others over the other half, the first half of the steps for the mixture at
    even repeats and the second at odd ones. split "ensembles": the walkers of the independent
    ensembles of an AIES sampler with groups=`ensembles` (2 or 4; sampling/aies.py) in two halves
    of ensembles, one for the mixture and the other for the bridge, each way in turn; with 4,
    the three ways of pairing them in turn (repeats 0-5: {0 1 | 2 3} both ways, {0 2 | 1 3}, ...)."""
    if walkers == 1:
        first, second = np.arange(count // 2), np.arange(count // 2, count)
        return (first, second) if repeat % 2 == 0 else (second, first)
    if split == "ensembles":
        pairings = ENSEMBLE_PAIRINGS[ensembles]
        first = np.isin(_ensemble_labels(walkers, ensembles), pairings[(repeat // 2) % len(pairings)])
        in_fit = np.tile(first if repeat % 2 == 0 else ~first, count // walkers)
        return np.flatnonzero(in_fit), np.flatnonzero(~in_fit)
    chosen = np.zeros(walkers, bool)
    chosen[rng.permutation(walkers)[:walkers // 2]] = True
    in_fit = np.tile(chosen, count // walkers)
    if split == "walkers":
        return np.flatnonzero(in_fit), np.flatnonzero(~in_fit)
    early = np.arange(count) < (count // walkers // 2) * walkers
    if repeat % 2:
        early = ~early
    return np.flatnonzero(in_fit & early), np.flatnonzero(~in_fit & ~early)


ERROR_TIME_BLOCKS = 20     # clusters of one walker's rows for the error: consecutive blocks


def _error_clusters(count, walkers):
    """The cluster of every row for the error of the bridge: groups of rows whose noise is
    independent of the other groups'. Walkers of an ensemble chain (rows as
    chain().reshape(-1, ndim) has them), consecutive blocks of one walker, or single rows."""
    if walkers is None:
        return np.arange(count)
    if walkers == 1:
        return np.arange(count) * min(ERROR_TIME_BLOCKS, count) // count
    return np.arange(count) % walkers


def _bridge_error_terms(l1, l2, r, s1, s2, clusters, count):
    """First-order (delta-method) pieces of the error of one bridge estimate r (Fruhwirth-Schnatter
    2004; at the optimal bridge's fixed point the dependence of both means on r cancels):
    r - ln Z = d ln(mean u) - d ln(mean v), with u = l(y) / (s1 l(y) + s2 Z) at the mixture's
    draws y and v = 1 / (s1 l(x) + s2 Z) at the posterior samples x. Returns what each of
    `count` clusters of the x (`clusters`, one per x) contributes to d ln(mean v), the sum of
    (v / mean v - 1) / n1 over its x, and the variance of d ln(mean u) for independent draws."""
    from scipy.special import logsumexp

    log_v = -np.logaddexp(s1 + l1, s2 + r)
    log_u = l2 - np.logaddexp(s1 + l2, s2 + r)
    v = np.exp(log_v - logsumexp(log_v) + np.log(len(l1)))      # mean 1
    u = np.exp(log_u - logsumexp(log_u) + np.log(len(l2)))
    return (np.bincount(clusters, weights=(v - 1.0) / len(l1), minlength=count),
            float(np.sum((u - 1.0) ** 2) / (len(l2) * max(len(l2) - 1, 1))))


def bridge_log_evidence(x, f, values, inside, lower, upper, components, rng, n=20000, widen=1.3,
                        repeats=3, walkers=None, return_error=False, split="walkers", ensembles=2):
    """log of the integral of exp(values) over the region `inside`, from samples x of
    exp(values) there (f = values(x)): bridge sampling (Meng and Wong) against a Gaussian
    mixture fitted to one half of the samples, widened, and cut to the region, with n samples
    of the other half. Returns the mean over `repeats` halvings, their spread, and the
    efficiency of the mixture as an importance proposal (1: it is the posterior; near 0: do
    not trust the number); with `return_error`, also the standard error of the mean.

    The spread is the standard deviation of three halvings of one chain, which share its noise:
    it is not an error. On network 14 of the 44-parameter Euclid e2e run (24 chains of a boost's
    settings, 4 December 2026) it went from 0.0009 to 0.027, where the chains' ln Z scatter by
    0.0105. The error is the delta-method error of the mean over the halvings (Fruhwirth-Schnatter
    2004): the noise of the mixture's draws, which are independent (with that of the share of them
    inside the region, which normalises the mixture there), and that of the chain, from
    the scatter between its walkers. Every walker of an ensemble chain is a chain of its own, and
    what it contributes over all its stored rows holds its whole autocorrelation, without an
    estimate of the autocorrelation time. A walker's contributions to the halvings are summed
    before the scatter is taken, which counts the chain they share. One walker: 20 consecutive
    blocks of its rows instead (batch means); no `walkers`: independent rows. It costs nothing
    beyond the estimate, draws no random numbers and changes neither the estimate nor the spread.
    On those 24 chains it was 0.0093 to 0.0103 (0.0097 in rms). It reads 5 to 10% low there and on
    AR(1) chains (tests/test_bridge_error.py): the halvings' mixtures, each fitted to walkers the
    other halvings bridge with, couple the halvings a little beyond the walkers they share, at
    second order, which the error leaves out, as it leaves out the noise of the fit itself.

    The mixture must not have seen the samples it is bridged with: a mixture fitted to points
    lies higher at them than at other draws of the posterior, and the estimate comes out low.
    For x from an ensemble chain, pass `walkers`, its number of walkers, with the rows as
    chain().reshape(-1, ndim) gives them (stored step, then walker): the mixture is fitted to
    the walkers of one random half and bridged with the others, a new halving at every repeat
    (one walker: the first and the second half of its steps). Random rows, the halves until
    21 November 2026, share their points where the autocorrelation time spans many stored
    rows: on two 44-parameter Euclid networks (512 walkers, 10 000 steps, an autocorrelation
    time of 675 steps) they gave ln Z 0.27 and 0.26 below halves by walker, halves by time and
    importance sampling (docs/boost.md, "Weights"). Without `walkers` the rows are taken to be
    independent draws and halved at random, as before.

    Halves by walker are not quite independent either: the stretch move ties a walker to its
    partners, and the empirical second moments of two random halves of an AIES chain's walkers
    correlate by 0.024 +- 0.003 (44-parameter Gaussian, 512 walkers, 10 000 steps; the means not
    at all). The mixture fitted to one half sits a little high at the other's samples, and the
    estimate reads low by about two thirds of its error: 0.0035 +- 0.0005 in the box, 0.0038 +- 0.0006 for
    a Gaussian the box cuts (4 December 2026). `split` chooses the halves of a chain of walkers:
    "walkers" (the default) as above; "time", the fit's walkers over one half of the stored steps
    and the others over the other half, which removes only half of the bias (the coupling lasts
    long) and scatters 1.3 to 1.7 times more; "ensembles", for a chain of `ensembles` (2 or 4)
    independent ensembles (an AIES sampler with groups=ensembles, sampling/aies.py), the mixture
    fitted to half of them and bridged with the others, both ways and, for 4, all three pairings
    in turn. Nothing couples those halves: no bias (-0.0003 +- 0.0005, +0.0007 +- 0.0008). A
    halving and its mirror (fitted to A and bridged with B, and the reverse) share no walker but
    correlate through the second-order products of fit and sample fluctuations; the error adds
    MIRROR_CORRELATION (0.15) of their variances for each such pair, measured on two Gaussians."""
    from scipy.special import logsumexp
    from sklearn.mixture import GaussianMixture

    x, f = np.asarray(x, float), np.asarray(f, float)
    lower, width = np.asarray(lower, float), np.asarray(upper, float) - np.asarray(lower, float)
    if split not in ("walkers", "time", "ensembles"):
        raise ValueError(f"split must be 'walkers', 'time' or 'ensembles', not {split!r}")
    if walkers is None:
        n = min(n, len(x) // 2)
    else:
        walkers = int(walkers)
        if walkers < 1 or len(x) % walkers or len(x) < 2 * walkers:
            raise ValueError(f"{len(x)} samples are not a chain of {walkers} walkers of at least two stored steps each")
        if split == "ensembles" and (ensembles not in ENSEMBLE_PAIRINGS or walkers % (2 * ensembles)):
            raise ValueError(f"split='ensembles' needs 2 or 4 ensembles of equal halves ({ensembles} ensembles, "
                             f"{walkers} walkers)")
        if walkers == 1:
            n = min(n, len(x) // 2)
        elif split == "time":
            steps = len(x) // walkers
            n = min(n, walkers // 2 * (steps // 2))
        else:
            n = min(n, walkers // 2 * (len(x) // walkers))
    out, efficiency = [], []
    cluster = _error_clusters(len(x), walkers)
    influence, draw_variance, used, own = np.zeros(cluster.max() + 1), 0.0, [], []
    for repeat in range(repeats):
        if walkers is None:
            order = rng.permutation(len(x))
            fit, use = order[:n], order[n:2 * n]
        else:
            fit, use = _halves(len(x), walkers, repeat, rng, split, ensembles)
            fit, use = rng.choice(fit, n, replace=False), rng.choice(use, n, replace=False)
        unit = lambda y: (y - lower) / width
        mixture = GaussianMixture(min(components, max(1, n // (20 * x.shape[1]))), covariance_type="full",
                                  reg_covar=1e-9, random_state=int(rng.integers(2 ** 31))).fit(unit(x[fit]))
        mixture.covariances_ = mixture.covariances_ * widen
        mixture.precisions_cholesky_ = mixture.precisions_cholesky_ / np.sqrt(widen)
        # scikit-learn returns a mixture's draws component by component: without the shuffle the
        # n kept below are the first components' alone, against the density of the whole mixture.
        draws = rng.permutation(mixture.sample(4 * n)[0]) * width + lower
        keep = inside(draws)
        if not keep.any():                     # no estimate: the callers refuse a non-finite one
            return (float("nan"), float("nan"), 0.0) + ((float("nan"),) if return_error else ())
        accepted = max(keep.mean(), 1.0 / len(keep))
        y = draws[keep][:n]
        log_g = lambda z: mixture.score_samples(unit(z)) - np.log(accepted) - np.log(width).sum()
        l1, l2 = f[use] - log_g(x[use]), values(y) - log_g(y)
        n1, n2 = len(l1), len(l2)
        s1, s2 = np.log(n1 / (n1 + n2)), np.log(n2 / (n1 + n2))
        r = np.median(l1)
        for _ in range(1000):
            new = (logsumexp(l2 - np.logaddexp(s1 + l2, s2 + r)) - np.log(n2)
                   - logsumexp(-np.logaddexp(s1 + l1, s2 + r)) + np.log(n1))
            done = abs(new - r) < 1e-10
            r = new
            if done:
                break
        out.append(r)
        w = np.exp(l2 - logsumexp(l2))
        efficiency.append(1.0 / np.sum(w ** 2) / n2)
        if return_error:
            by_cluster, of_draws = _bridge_error_terms(l1, l2, r, s1, s2, cluster[use], len(influence))
            influence += by_cluster
            # and that of the share of the draws inside the region, which shifts r one for one
            of_draws += (1.0 - accepted) / (accepted * len(keep))
            draw_variance += of_draws
            used.append(len(np.unique(cluster[use])))
            own.append((float(np.sum(by_cluster ** 2)), of_draws))
    result = float(np.mean(out)), float(np.std(out, ddof=1)) if repeats > 1 else 0.0, float(np.mean(efficiency))
    if not return_error:
        return result
    # The mean over the halvings: each cluster's contributions summed over them (they share the
    # chain), the draws independent. m / (m - 1) for the mean taken out of every halving.
    m = float(np.mean(used))
    chain_variance = m / max(m - 1.0, 1.0) * np.sum((influence / repeats) ** 2)
    if split == "ensembles" and walkers is not None and walkers > 1:
        # each halving's own variance, and MIRROR_CORRELATION of it for every pair of mirrors:
        # the same pairing of the ensembles, the other way round
        own_variance = [m / max(m - 1.0, 1.0) * squares + draws for squares, draws in own]
        pairings = len(ENSEMBLE_PAIRINGS[ensembles])
        for i in range(repeats):
            for j in range(i + 1, repeats):
                if (i // 2) % pairings == (j // 2) % pairings and (i - j) % 2:
                    chain_variance += (2.0 * MIRROR_CORRELATION * np.sqrt(own_variance[i] * own_variance[j])
                                       / repeats ** 2)
    return result + (float(np.sqrt(chain_variance + draw_variance / repeats ** 2)),)


def mode_log_evidence(k, *arguments, **options):
    """bridge_log_evidence of mode k, or a stop before any true call: all the modes' weights are
    fractions of one sum, so one that is not finite leaves none of them known."""
    found = bridge_log_evidence(*arguments, **options)
    log_z, efficiency = found[0], found[2]
    if not np.isfinite(found).all() or efficiency <= 0:
        raise ValueError(f"mode {k + 1}: the bridge estimate of its evidence failed (log evidence {log_z}, "
                         f"proposal efficiency {efficiency}), so the modes' weights are not known")
    return found


def modes_by_mixing(predict, values, peaks, at_one, lower, upper, *, mixing, candidate_barrier,
                    barrier, min_share, walkers, steps, rng, log=print, whiten_climb=True):
    """Step 2 by measured mixing (see the module text). Returns (labels of the walkers, number
    of modes, clouds of the candidate basins, mode of every basin, report)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    basin, n_basins, dips, maxima = find_basins(values, peaks, candidate_barrier, return_maxima=True)
    sizes = np.bincount(basin, minlength=n_basins)
    large = sizes >= max(2, min_share * len(peaks))
    # A group too small to stand for itself joins the large basin with the lowest barrier to it
    # when that barrier is under `barrier` (one mode by the fixed rule too); else it is left out.
    home = np.where(large, np.arange(n_basins), -1)
    for k in np.flatnonzero(~large):
        if large.any():
            nearest = np.flatnonzero(large)[np.argmin(dips[k, large])]
            if dips[k, nearest] < barrier:
                home[k] = nearest
    kept = np.flatnonzero(large)
    index = np.full(n_basins, -1)
    index[kept] = np.arange(len(kept))
    candidate = np.where(home[basin] >= 0, index[home[basin]], -1)
    k = len(kept)
    peak_values = values(peaks)
    report = dict(threshold=float(mixing), candidate_barrier=float(candidate_barrier),
                  basins=[dict(walkers=int(np.sum(candidate == c)),
                               peak_value=float(peak_values[candidate == c].max())) for c in range(k)],
                  small_groups_joined=int(np.sum((candidate >= 0) & ~large[basin])),
                  left_out=int(np.sum(candidate < 0)), pairs=[])
    if k == 0:
        return candidate, 0, [], None, report
    clouds = [at_one[candidate == c] for c in range(k)]
    groups = np.zeros(k, int)
    if k > 1:
        started = time.monotonic()
        sampler, beta, _ = _ensemble(predict, lower, upper, walkers)
        beta.assign(1.0)
        thin = max(1, steps // 400)
        sampler.run(n_steps=steps, progress=False, thin=thin, chunk_size=5000,
                    initial_positions=_fill(at_one[candidate >= 0], walkers, lower, upper,
                                            lambda y: np.ones(len(y), bool), rng))
        chain = np.array(sampler.chain())
        sampler.reset()
        # Where every walker is at a few times and half the chain later: the hill it climbs
        # to. (A nearest-Gaussian label is not good enough here: fitted to the few walkers of
        # a small basin in many dimensions it gave such a basin away, measured.)
        lag = max(1, len(chain) // 2)
        origins = np.unique(np.linspace(0, len(chain) - lag - 1, min(8, len(chain) - lag)).astype(int))
        before = chain[origins].reshape(-1, len(lower))
        after = chain[origins + lag].reshape(-1, len(lower))
        known = candidate >= 0
        where, dip_to_basin = assign_basins(predict, values, np.concatenate([before, after]), peaks[known],
                                            candidate[known], lower, upper, rng, whiten_climb=whiten_climb,
                                            maxima=maxima[known], barrier=candidate_barrier,
                                            frame=within_basin_frame(at_one[candidate >= 0], candidate[candidate >= 0],
                                                                     lower, upper) if whiten_climb else None)
        memory, counts = _memory(where[:len(before)], where[len(before):], k)
        # what is left of the memory after the whole chain; a basin never met is not mixed with
        left = np.clip(np.nan_to_num(memory, nan=1.0), 0.0, 1.0) ** (len(chain) / lag)
        a, b = np.triu_indices(k, 1)
        merged = left[a, b] <= mixing
        graph = coo_matrix((np.ones(int(merged.sum())), (a[merged], b[merged])), shape=(k, k))
        _, groups = connected_components(graph, directed=False)
        for i, j, one in zip(a, b, merged):
            report["pairs"].append(dict(
                basins=[int(i), int(j)], dip=float(dips[kept[i], kept[j]]),
                memory_at_half=float(memory[i, j]) if np.isfinite(memory[i, j]) else None,
                memory_after_chain=float(left[i, j]), exchanged=int(counts[i, j] + counts[j, i]),
                pairs=int(counts[i, i] + counts[j, j] + counts[i, j] + counts[j, i]), one_mode=bool(one)))
            log(f"   mixing: basins {i + 1} and {j + 1} ({report['basins'][i]['walkers']} and "
                f"{report['basins'][j]['walkers']} walkers; the straight path between their maxima dips "
                f"{dips[kept[i], kept[j]]:.1f} log-units): memory {left[i, j]:.2f} after {steps} steps "
                f"({int(counts[i, j] + counts[j, i])} of {report['pairs'][-1]['pairs']} walker positions half a chain "
                f"apart had changed basin): {'one mode' if one else 'separate modes'}")
        report.update(steps=int(steps), lag=int(lag * thin), positions=int(len(where)),
                      on_no_known_hill=int(np.sum(dip_to_basin > candidate_barrier)),
                      seconds=time.monotonic() - started)
        log(f"   mixing: the free chain and {len(where)} climbs took {report['seconds']:.0f} s")
        # the regions of the basins from every labelled position, not only the cooled walkers
        clouds = [np.concatenate([clouds[c], np.concatenate([before, after])[where == c]]) for c in range(k)]
    # modes by size, as find_modes numbers them
    size = np.bincount(groups, weights=[len(c) for c in clouds])
    rank = np.empty(len(size), int)
    rank[np.argsort(-size, kind="stable")] = np.arange(len(size))
    groups = rank[groups]
    labels = np.where(candidate >= 0, groups[np.maximum(candidate, 0)], -1)
    return labels, int(groups.max()) + 1, clouds, groups, report


def cooled_peaks(predict, lower, upper, tempered, temperature, walkers=512, cool_steps=2000, seed=None,
                 whiten_climb=True):
    """Where the walkers of a chain at `temperature` end when cooled to T = 1 and climbed, and
    the cooled walkers themselves: (summits, walkers), each (walkers, ndim). The first steps of
    posterior_modes, walker for walker with the same seed, without its grouping, sampling and
    evidences: for the audit's chain search (training/audit.py, audit_optima's `peaks`), which
    asks only whether the chain reaches a maximum that the audit's own climbs do not."""
    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    tempered = np.asarray(tempered, np.float32).reshape(-1, len(lower))
    start = tempered[rng.choice(len(tempered), walkers, replace=len(tempered) < walkers)]
    sampler, beta, _ = _ensemble(predict, lower, upper, walkers)
    down = _ladder(max(float(temperature), 1.0), 1.0, 1.7) if temperature > 1.0 else [1.0]
    at_one = _cool(sampler, beta, start, down, cool_steps)
    sampler.reset()
    return climb(predict, at_one, lower, upper, whiten=whiten_climb), np.asarray(at_one, float)


def posterior_modes(predict, lower, upper, tempered, temperature, *, barrier=4.0, min_share=0.02,
                    walkers=512, cool_steps=2000, steps=10000, components=6, seed=None, log=print,
                    mixing=None, candidate_barrier=1.0, mode_depth=None, bridge_split="walkers",
                    bridge_ensembles=None, chain_sampler="aies", hmc_iterations=500, hmc_warmup=300,
                    hmc_max_blocks=10, hmc_fallback_leapfrog=64, whiten_climb=True, cooled=None):
    """The modes of exp(predict) inside the box, with T = 1 samples and the evidence of each.

    cooled: None (the default), or what cooled_peaks returned for this very predict, tempered,
    temperature, walkers, cool_steps, seed and whiten_climb: (summits, cooled walkers). The
    walkers are then not cooled and climbed again (the audit's chain search has just done both,
    acquisition.audit.chain); the generator's draws are the same either way, and
    info["cooled_walkers"] says "reused".

    predict: TensorFlow function (n, ndim) -> (n,). tempered: positions from a chain at
    `temperature` (at least `walkers` of them are used). Returns (modes, info): modes is a list,
    heaviest first, of dicts with x (samples, float32), f (predict at them), log_evidence,
    log_evidence_error (its standard error), log_evidence_spread (the spread of the bridge's
    halvings), efficiency, weight, walkers; info has the temperatures, the number of
    walkers dropped and the shares of dropped groups.

    mixing: None (the default) groups the maxima with the fixed `barrier`. A number in (0, 1)
    decides instead by a free T = 1 chain between candidate basins (`candidate_barrier`): two
    basins are one mode when the memory left after `steps` steps is at most `mixing`; info then
    has the test under "mixing".

    mode_depth: None (the default) keeps every mode. A number of log-units: a mode whose highest
    maximum lies more than that below the highest mode's is left out before its chain is run,
    and counted in info["deep_modes"] (acquisition.boost.mode_depth). In the axion run the first
    boost of a branch, searched over the whole box, found a "mode" 1030 below the posterior's,
    in a corner where the likelihood refuses every point, and spent half the boost there.
    "auto": temperature * ndim / 2, the depth of the tempered chain's own reach (84 for the
    axion run's 24 parameters at T = 7).

    bridge_split: how each mode's chain is halved for its bridge estimate (bridge_log_evidence's
    split). "walkers" (the default, 3 halvings) as until now; "time" with 4 halvings; "ensembles"
    on a chain of `bridge_ensembles` (2 or 4) independent ensembles (an AIES sampler with
    groups=...), with 4 halvings for 2 and 6 for 4; None: 4 where each ensemble keeps at least
    2 ndim walkers, else 2 (acquisition.boost.bridge_split, bridge_ensembles).

    chain_sampler: the sampler of each mode's T = 1 chain (acquisition.boost.sampler). "aies"
    (the default): `steps` steps after steps / 5 of burn-in, every 20th stored. "hmc": the walkers
    as independent HMC chains (sampling/hmc.py), `hmc_iterations` iterations after a warm-up of
    `hmc_warmup` (step size, mass matrix, trajectory length), every iteration stored. While the
    walkers fail the checks between them (sampling/hmc.py, walker_settling), they run another
    `hmc_iterations` and only the last are kept, up to `hmc_max_blocks` such blocks (1: never
    extended). The cooling, the climbs and the mixing test use AIES either way. The walkers of an
    HMC chain are independent once the warm-up is over, so the bridge's halves by walker share
    nothing. hmc_fallback_leapfrog: a mode whose HMC warm-up needs more leapfrog steps per
    iteration than this (from its second metric window on, or for the chain itself) is run by
    AIES instead, as with chain_sampler "aies" (the mode's record then has sampler "aies" and
    hmc_fallback); None: never. On the axion truth's network 10 (22 parameters, 7 December 2026)
    four modes of 0.03-0.3% of the evidence, each a sliver of region next to the main mode
    (their means within about 1 sd of its, their widths 0.6-0.8 of its), took a step of 0.001
    against the main mode's 0.17: 125 leapfrog steps per iteration against 5, 40 times the main
    mode's time each, and none settled, so their blocks ran to hmc_max_blocks and the boost
    stalled. The published networks' modes needed 2-34 (one of 0.5% of the evidence, 92).

    whiten_climb: the walkers climb in coordinates whitened by their own spread (True, the
    default; acquisition.boost.climb: whitened) or in box units (False; climb: box, as before 7
    December 2026), see climb. info["climb"] says which was used."""
    from scipy.special import logsumexp

    if chain_sampler == "hmc":
        from sampling.hmc import HMCTooCostly
    if bridge_split not in ("walkers", "time", "ensembles"):
        raise ValueError(f"bridge_split must be 'walkers', 'time' or 'ensembles', not {bridge_split!r}")
    if chain_sampler not in ("aies", "hmc"):
        raise ValueError(f"chain_sampler must be 'aies' or 'hmc', not {chain_sampler!r}")
    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if bridge_split != "ensembles":
        bridge_ensembles = 1
    elif bridge_ensembles is None:
        bridge_ensembles = 4 if walkers // 4 >= 2 * len(lower) else 2
    elif isinstance(bridge_ensembles, bool) or bridge_ensembles not in ENSEMBLE_PAIRINGS:
        raise ValueError(f"bridge_ensembles must be 2, 4 or None, not {bridge_ensembles!r}")
    if isinstance(mode_depth, str):
        if mode_depth != "auto":
            raise ValueError(f"mode_depth must be a number, 'auto' or None, not {mode_depth!r}")
        mode_depth = 0.5 * float(temperature) * len(lower)
    values = as_numpy(predict)
    tempered = np.asarray(tempered, np.float32).reshape(-1, len(lower))
    start = tempered[rng.choice(len(tempered), walkers, replace=len(tempered) < walkers)]
    down = _ladder(max(float(temperature), 1.0), 1.0, 1.7) if temperature > 1.0 else [1.0]
    if cooled is None:
        sampler, beta, _ = _ensemble(predict, lower, upper, walkers)
        at_one = _cool(sampler, beta, start, down, cool_steps)
        sampler.reset()
        peaks = climb(predict, at_one, lower, upper, whiten=whiten_climb)
    else:
        # single precision, as the sampler returns them (cooled_peaks hands them on as float64)
        peaks, at_one = cooled[0], np.asarray(cooled[1], np.float32)
        if np.shape(at_one) != (walkers, len(lower)) or np.shape(peaks) != (walkers, len(lower)):
            raise ValueError(f"cooled: {np.shape(peaks)} summits and {np.shape(at_one)} walkers, "
                             f"not {walkers} of each in {len(lower)} dimensions")
        log("   the walkers are those the audit's last look cooled and climbed for this network: not done again")
    climbed = "whitened" if whiten_climb and whitening(np.clip(
        (np.asarray(at_one, float) - lower) / (upper - lower), 0.0, 1.0)) is not None else "box"
    test = None
    if mixing is None:
        labels, count = find_modes(values, peaks, barrier, min_share)
        clouds, groups = [at_one[labels == k] for k in range(count)], None
    else:
        labels, count, clouds, groups, test = modes_by_mixing(
            predict, values, peaks, at_one, lower, upper, mixing=mixing,
            candidate_barrier=candidate_barrier, barrier=barrier, min_share=min_share,
            walkers=walkers, steps=steps, rng=rng, log=log, whiten_climb=whiten_climb)
    if count == 0:
        raise NoModeFound(f"no group of the {walkers} cooled walkers reaches min_share ({min_share:g}): no mode found")
    dropped = int(np.count_nonzero(labels < 0))
    deep = []
    if mode_depth is not None and count > 1:
        # By the modes' highest maxima, before any chain is run on them. The highest mode is
        # never deep, so at least one stays.
        tops = np.array([values(peaks[labels == k]).max() for k in range(count)])
        keep = tops >= tops.max() - mode_depth
        if not keep.all():
            deep = [dict(walkers=int(np.sum(labels == k)), peak_value=float(tops[k]),
                         below=float(tops.max() - tops[k])) for k in np.flatnonzero(~keep)]
            new = np.full(count, -1)
            new[keep] = np.arange(int(keep.sum()))
            labels = np.where(labels >= 0, new[np.maximum(labels, 0)], -1)
            if groups is None:
                clouds = [at_one[labels == k] for k in range(int(keep.sum()))]
            else:
                basins = keep[groups]
                clouds = [c for c, kept in zip(clouds, basins) if kept]
                groups = new[groups[basins]]
            count = int(keep.sum())
    depths = ", ".join(f"{d['below']:.0f}" for d in deep)
    log(f"   cooled {walkers} walkers from T = {temperature:g} through {', '.join(f'{t:.3g}' for t in down)} and climbed: "
        f"{count} mode{'s' if count > 1 else ''} "
        + (f"(barrier {barrier:g} log-units)" if mixing is None else
           f"of {len(clouds)} candidate basin{'s' if len(clouds) > 1 else ''} (measured mixing, memory at most {mixing:g})")
        + (f"; {dropped} walkers in smaller groups left out" if dropped else "")
        + (f"; {len(deep)} mode{'s' if len(deep) > 1 else ''} of {sum(d['walkers'] for d in deep)} walkers left out, "
           f"whose highest maximum lies {depths} "
           f"below the highest mode's (acquisition.boost.mode_depth {mode_depth:g})" if deep else "")
        + (f"; each mode's chain in {bridge_ensembles} independent ensembles for the bridge"
           if bridge_split == "ensembles" else "; the bridge halves by time" if bridge_split == "time" else "")
        + (f"; each mode's chain by HMC ({hmc_iterations} iterations after {hmc_warmup} of warm-up, "
           f"up to {hmc_max_blocks} blocks until the walkers have settled"
           + (f"; AIES where HMC needs more than {hmc_fallback_leapfrog:g} leapfrog steps per iteration"
              if hmc_fallback_leapfrog is not None else "") + ")"
           if chain_sampler == "hmc" else ""))
    regions = Regions(clouds, lower, upper, groups) if count > 1 else None
    sampler, beta, target = _ensemble(predict, lower, upper, walkers, regions,
                                      groups=bridge_ensembles, kind=chain_sampler,
                                      seed=int(rng.integers(2 ** 31)) if chain_sampler == "hmc" else None)
    modes, aies = [], None
    for k in range(count):
        cloud = at_one[labels == k]
        in_region = (lambda y, k=k: regions.labels(y) == k) if regions is not None else (lambda y: np.ones(len(y), bool))
        inside = lambda y, in_region=in_region: np.all((y >= lower) & (y <= upper), axis=1) & in_region(y)
        own = cloud[inside(cloud)]
        beta.assign(1.0)
        target.assign(k)
        start = _fill(own if len(own) else cloud, walkers, lower, upper, in_region, rng)
        chain_started = time.monotonic()
        used, fallback = sampler, None
        if chain_sampler == "hmc":
            try:
                sampler.run(n_steps=hmc_iterations, initial_positions=start, burn_in=hmc_warmup, progress=False,
                            thin=1, max_steps=hmc_iterations * max(1, int(hmc_max_blocks)),
                            max_mean_leapfrog=hmc_fallback_leapfrog)
            except HMCTooCostly as stop:   # this mode's chain by AIES, as with chain_sampler "aies"
                fallback = dict(stop.detail, seconds=float(time.monotonic() - chain_started))
                if aies is None:
                    aies = _ensemble(predict, lower, upper, walkers, regions, groups=bridge_ensembles)
                used = aies[0]
                aies[1].assign(1.0)
                aies[2].assign(k)
        if used is not sampler or chain_sampler == "aies":
            used.run(n_steps=steps, initial_positions=start, burn_in=max(1, steps // 5), progress=False, thin=20,
                     chunk_size=5000)
        chain_seconds = time.monotonic() - chain_started
        chain = np.array(used.chain())                     # (stored steps, walkers, ndim)
        x = chain.reshape(-1, len(lower))
        f = np.array(used.log_prob(), float).reshape(-1)
        log_z, spread, efficiency, error = mode_log_evidence(k, x, f, values, inside, lower, upper, components, rng,
                                                             walkers=chain.shape[1], return_error=True,
                                                             split=bridge_split, ensembles=bridge_ensembles,
                                                             repeats={"walkers": 3, "time": 4}.get(
                                                                 bridge_split, {2: 4, 4: 6}.get(bridge_ensembles)))
        peak = peaks[labels == k][np.argmax(values(peaks[labels == k]))]
        modes.append(dict(x=x, f=f, log_evidence=log_z, log_evidence_spread=spread, log_evidence_error=error,
                          efficiency=efficiency,
                          walkers=int(len(cloud)), peak=peak, peak_value=float(values(peak[None])[0]),
                          acceptance=float(np.mean(used.acceptance_fraction().numpy()))))
        modes[-1].update(max_tau=float(used.max_tau),
                         steps=int(hmc_iterations if used is sampler and chain_sampler == "hmc" else steps),
                         chain_walkers=int(walkers), stored_samples=int(len(x)), chain_seconds=float(chain_seconds))
        if fallback is not None:     # HMC's warm-up gave up on this mode: the chain is AIES's
            modes[-1].update(sampler="aies", hmc_fallback=fallback)
        elif chain_sampler == "hmc":   # max_tau in iterations; the cost in gradients at all walkers
            modes[-1].update(sampler="hmc", step_size=float(sampler.step_size),
                             trajectory_length=float(sampler.trajectory_length),
                             leapfrog_per_iteration=sampler.sampling_leapfrog / max(1, hmc_iterations),
                             gradient_evaluations=int(sampler.gradient_evaluations),
                             accept_prob=float(sampler.mean_accept_prob), stuck_walkers=int(sampler.stuck_walkers),
                             warmup=sampler.warmup, settled=bool(sampler.settled), settling=sampler.settling,
                             chain_iterations=int(sampler.sampling_iterations))
    sampler.reset()
    if aies is not None:
        aies[0].reset()
    order = np.argsort([-m["log_evidence"] for m in modes], kind="stable")
    modes = [modes[k] for k in order]
    total = logsumexp([m["log_evidence"] for m in modes])
    for m in modes:
        m["weight"] = float(np.exp(m["log_evidence"] - total))
    for k, m in enumerate(modes):
        log(f"   mode {k + 1}: weight {100 * m['weight']:.1f}% (log evidence {m['log_evidence']:.3f} +- {m['log_evidence_error']:.3f}, "
            f"spread of the halvings {m['log_evidence_spread']:.3f}, "
            f"proposal efficiency {m['efficiency']:.2f}); {m['walkers']} walkers; highest value {m['peak_value']:.2f}"
            + (f"; HMC step {m['step_size']:.3g}, {m['leapfrog_per_iteration']:.1f} leapfrog steps per iteration, "
               f"acceptance {m['accept_prob']:.2f}, max tau {m['max_tau']:.1f} iterations"
               + (f", {m['stuck_walkers']} walkers stuck" if m["stuck_walkers"] else "")
               + _settling_note(m) if m.get("sampler") == "hmc" else "")
            + (f"; by AIES ({m['steps']} steps): HMC's warm-up needed {m['hmc_fallback']['leapfrog_per_iteration']:.0f} "
               f"leapfrog steps per iteration by its iteration {m['hmc_fallback']['iteration']} (step "
               f"{m['hmc_fallback']['step_size']:.3g}; at most {m['hmc_fallback']['limit']:g}, "
               f"acquisition.boost.hmc_fallback_leapfrog)" if "hmc_fallback" in m else ""))
    return modes, dict(temperatures=[float(t) for t in down], dropped_walkers=dropped,
                       walkers=int(walkers), barrier=float(barrier), climb=climbed,
                       **({} if cooled is None else {"cooled_walkers": "reused"}),
                       **({} if test is None else {"mixing": test}),
                       **({} if mode_depth is None else {"mode_depth": float(mode_depth), "deep_modes": deep}),
                       **({} if bridge_split == "walkers" else {"bridge_split": bridge_split,
                                                               "bridge_ensembles": int(bridge_ensembles)}),
                       **({} if chain_sampler == "aies" else {"sampler": chain_sampler,
                                                             "hmc_iterations": int(hmc_iterations),
                                                             "hmc_warmup": int(hmc_warmup),
                                                             "hmc_max_blocks": int(hmc_max_blocks),
                                                             "hmc_fallback_leapfrog": hmc_fallback_leapfrog,
                                                             "hmc_fallbacks": sum("hmc_fallback" in m for m in modes)}))


def _settling_note(mode):
    """The log's words on an HMC chain's length: nothing when the first block settled."""
    blocks, last = len(mode["settling"]), mode["settling"][-1]
    if mode["settled"] and blocks == 1:
        return ""
    checks = f"outlier {last['outlier']:.1f}, memory {last['memory']:.2f}, drift {last['drift']:.1f}"
    if mode["settled"]:
        return f"; settled in block {blocks} ({mode['chain_iterations']} iterations; {checks})"
    return (f"; WARNING: the walkers had not settled after {mode['chain_iterations']} iterations ({checks}), "
            f"the last {mode['steps']} are used")
