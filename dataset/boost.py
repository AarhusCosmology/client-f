"""acquisition.boost: an iteration whose new training points are posterior samples of the network.

The loop's batches are drawn at the acquisition temperature T, some T ndim / 2 log-units under
the peak; the posterior itself lies ndim / 2 under it, and a batch puts a few points in a
thousand there. The network's level in the core of each mode is then set by extrapolation, and
the weights of separated modes, which depend on the difference of that level between them
exponentially, come out anywhere (SINU, 16 parameters: 12.7%, 35.7% and 38.1% for the strong
mode from three good networks; 24.8% measured).

A boost iteration replaces the tempered batch by `n` true evaluations at T = 1 samples of the
network: the modes are found (sampling/modes.py: groups of local maxima that a T = 1 chain
cannot travel between), each gets its own T = 1 chain, and each contributes the same number of
points, n / modes, whatever its weight. With one mode it is n posterior samples. The points
join the training set as a batch does; the next network is trained on them.

The true values also measure the network where it matters. With D = true minus network at a
mode's points, the true evidence of the mode is the network's times the mean of exp(D), so the
report gives the weights of the modes as the network has them and as corrected, and the
effective number of points behind each mean: a correction resting on a handful of points (the
network is off by more than a log-unit or so on its own samples) is not to be trusted, and the
boost was premature.

Opt-in `balance_floor` (mode_shares): a mode lighter than the floor gets its equal share times
its weight over the floor, so that a small group of walkers, which the posterior pilot cannot
check, does not take as many points as the posterior. Without it every mode has the same share.

The description above is the default unfiltered path. Opt-in density filtering
uses a balanced posterior reference and may accept fewer or unequal numbers per
mode; those selected rows do not support the unweighted correction of the mode
weights. See docs/posterior_density_boost.md.

The evidence (boost_evidence): ln Z of the network, the sum of its modes' bridge evidences,
and ln Z with the true values, each mode's times the mean of exp(D) at its points. With the
density filter the points are not posterior draws and that ln Z is marked approximate; on
analytic likelihoods with an exact ln Z and on three Euclid networks against independent
posterior samples it agreed with the exact correction (docs/boost.md, "The evidence"). Where
the points come in clusters (acquisition.fast_slow.boost_k) the error of that mean is taken
over the clusters, not over the points: the network's error is correlated within a cluster.

Files: RUN/boost/boost_it_N.csv (parameters, loglkl, the network's value, the mode) and
boost_it_N.json (the report).
"""

import json
import time
from pathlib import Path

import numpy as np

from run.storage import atomic_path
from sampling.modes import posterior_modes, split_evenly


def _write(path, record):
    """A record of the boosts, whole or not at all. start.json is written between two phases
    and read at the next start: torn by a job's end, it stopped every later one with a JSON
    error. (The text is what json.dumps gave before: a report may hold a NaN.)"""
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(record, indent=1))


def mode_shares(weights, floor):
    """The share of a boost each mode gets, the largest 1: min(weight / floor, 1), over the largest
    of those. Modes at or above the floor share equally, as without it; a lighter one gets the
    fraction weight / floor of an equal share. None (no floor): None, every mode the same."""
    if floor is None:
        return None
    units = np.minimum(np.asarray(weights, float) / float(floor), 1.0)
    if not len(units) or not np.all(np.isfinite(units)) or units.max() <= 0:
        raise ValueError("balance_floor needs finite mode weights with a positive largest")
    return units / units.max()


def split_by_shares(n, shares):
    """n as whole numbers in proportion to `shares` (largest remainders), at least one each."""
    shares = np.asarray(shares, float)
    exact = n * shares / shares.sum()
    counts = np.maximum(np.floor(exact).astype(int), 1)
    for k in np.argsort(-(exact - np.floor(exact)), kind="stable"):
        if counts.sum() >= n:
            break
        counts[k] += 1
    while counts.sum() > n and counts.max() > 1:
        counts[int(np.argmax(counts))] -= 1
    return counts.tolist()


def draw_boost(predict, lower, upper, tempered, temperature, config, seed=None, log=print, dataset=None,
               clusters=None, cooled=None, extra=0, extra_seed=None, n=None):
    """Draw up to config.n points (`n`, where given: acquisition.idle_points, whose extras took the place of the
    others; it may be 0, and the modes are found all the same); optionally apply posterior density filtering.

    The default samples equally from each mode. Filtered counts can differ and
    underfill. Returns (points, draw); finish_boost receives the true values.

    clusters (acquisition.fast_slow.boost_k; dict with k, slow, steps): the n points are n / k
    drawn as before, each then the first of a cluster of k that share its slow coordinates
    (dataset/fast_slow.py; the others from exp(predict) at those coordinates, T = 1). With an
    entry outer (acquisition.fast_slow.outer.boost_k; dict with k and slow) the n points are
    n / (outer k * k) drawn points, each first outer k cosmologies at its outer coordinates and
    then each cosmology a cluster of k: outer k * k consecutive rows share the outer coordinates.
    draw["cluster_index"] then numbers the cluster of every point (the outer cluster where there
    is one): the points that come from one drawn point, which boost_evidence takes as the unit
    of its error. The extras have their own (draw["extra"]["cluster_index"]).

    cooled: the audit's cooled walkers and their summits for this network, tempered chain and
    seed, when its chain search has just made them (posterior_modes' `cooled`); None otherwise.

    extra (acquisition.idle_points, docs/idle_points.md): up to this many more points in draw["extra"] (points, the
    network's values and the modes), clustered as the boost is. With config.density_filter they come out of the
    filter after the boost's own points (one weighted draw with the retention factors the next point would have);
    without it, rows of the modes' chains in the boost's shares. From a generator of their own (extra_seed).
    """
    rng = np.random.default_rng(seed)
    outer = None if clusters is None else clusters.get("outer")
    group = 1 if clusters is None else int(clusters["k"]) * (1 if outer is None else int(outer["k"]))
    n = -(-(config.n if n is None else int(n)) // group)
    modes, info = posterior_modes(
        predict, lower, upper, tempered, temperature, barrier=config.barrier,
        min_share=config.min_share, walkers=config.walkers, cool_steps=config.cool_steps,
        steps=config.steps, components=config.components, seed=seed, log=log,
        **({} if getattr(config, "mixing", None) is None else
           {"mixing": config.mixing, "candidate_barrier": config.candidate_barrier}),
        **({} if getattr(config, "mode_depth", None) is None else {"mode_depth": config.mode_depth}),
        **({} if getattr(config, "bridge_split", "walkers") == "walkers" else
           {"bridge_split": config.bridge_split, "bridge_ensembles": config.bridge_ensembles}),
        **({} if getattr(config, "sampler", "aies") == "aies" else
           {"chain_sampler": config.sampler, "hmc_iterations": config.hmc_iterations,
            "hmc_warmup": config.hmc_warmup, "hmc_max_blocks": config.hmc_max_blocks,
            "hmc_fallback_leapfrog": getattr(config, "hmc_fallback_leapfrog", 64.0)}),
        whiten_climb=getattr(config, "climb", "whitened") == "whitened",
        **({} if cooled is None else {"cooled": cooled}))
    points, predicted, label = [], [], []
    selection = None
    floor = getattr(config, "balance_floor", None)
    shares = None if floor is None else mode_shares([m["weight"] for m in modes], floor)
    if shares is not None and np.any(shares < 1):
        log(f"   balance floor {config.balance_floor:g}: shares of the modes "
            + ", ".join(f"{s:.3g}" for s in shares) + " (a mode lighter than the floor gets its weight over it)")
    # acquisition.idle_points: with the density filter the extras come out of the same filter, after the boost's
    # own points (select_posterior_boost's extra), from a pool drawn for the whole boost, so that they go where the
    # training set and this boost leave points missing, as the boost's own do.
    n_extra = -(-int(extra) // group) if extra else 0
    filtered = bool(config.density_filter) and (n > 0 or n_extra > 0)
    filtered_extra = None
    if filtered:
        if dataset is None:
            raise ValueError("filtered boost requires the current training dataset")
        from dataset.posterior_boost import select_posterior_boost
        selected, selection = select_posterior_boost(
            dataset, [m["x"] for m in modes], n,
            seed=seed, pool_factor=config.pool_factor,
            **({} if shares is None else {"shares": shares}),
            **({} if not n_extra else dict(extra=n_extra, extra_seed=extra_seed,
                                           pool_n=-(-int(config.n) // group))))
        filtered_extra = selection.pop("extra", None)
        # Keep the mode membership of the sampled states, not a new classifier.
        keys = {row.tobytes() for row in selected}
        for k, mode in enumerate(modes):
            _, first = np.unique(mode["x"].astype(np.float32), axis=0, return_index=True)
            rows = []
            for i in first:
                key = mode["x"][i].astype(np.float32).tobytes()
                if key in keys:
                    rows.append(i)
                    keys.remove(key)
            points.append(mode["x"][rows])
            predicted.append(mode["f"][rows])
            label.append(np.full(len(rows), k))
        if n and not len(selected):
            raise RuntimeError("posterior density filter accepted no points; no unfiltered top-up")
        if keys:
            raise RuntimeError("selected boost coordinates lost their sampled mode membership")
        if "pool_factor_used" in selection:
            log(f"   density filter: {selection['distinct_states']} distinct states, too few for a pool of "
                f"{config.pool_factor} x {n} and a reference sample: pool factor {selection['pool_factor_used']}")
        log(f"   density filter: {len(selected)}/{n} accepted; no unweighted evidence correction"
            + ("" if filtered_extra is None else f"; {len(filtered_extra)}/{n_extra} extras drawn after them"))
    counts = split_evenly(n, len(modes)) if shares is None else split_by_shares(n, shares)
    for k, (mode, count) in enumerate(zip(modes, counts)):
        if filtered:
            break
        # Sample chain rows, not distinct coordinates: rejected proposals carry mass.
        rows = rng.choice(len(mode["x"]), size=count, replace=count > len(mode["x"]))
        points.append(mode["x"][rows])
        predicted.append(mode["f"][rows])
        label.append(np.full(len(rows), k))
    extra_draw = None
    if extra:
        extra_started = time.monotonic()
        extra_rng = np.random.default_rng(extra_seed)
        extra_points, extra_predicted, extra_label = [], [], []
        if filtered:
            # The filter's extras, with the mode membership of their sampled states (as the boost's own above).
            keys = {row.tobytes() for row in np.ascontiguousarray(filtered_extra, dtype=np.float32)}
            for k, mode in enumerate(modes):
                _, first = np.unique(mode["x"].astype(np.float32), axis=0, return_index=True)
                rows = []
                for i in first:
                    key = mode["x"][i].astype(np.float32).tobytes()
                    if key in keys:
                        rows.append(i)
                        keys.remove(key)
                extra_points.append(mode["x"][rows])
                extra_predicted.append(mode["f"][rows])
                extra_label.append(np.full(len(rows), k))
            if keys:
                raise RuntimeError("the filtered extras lost their sampled mode membership")
        else:
            extra_counts = (split_evenly(n_extra, len(modes)) if shares is None
                            else split_by_shares(n_extra, shares))
            for k, (mode, count) in enumerate(zip(modes, extra_counts)):
                rows = extra_rng.choice(len(mode["x"]), size=count, replace=count > len(mode["x"]))
                extra_points.append(mode["x"][rows])
                extra_predicted.append(mode["f"][rows])
                extra_label.append(np.full(len(rows), k))
        if outer is not None:
            _cluster(predict, lower, upper, modes, extra_points, extra_predicted, extra_label,
                     dict(k=outer["k"], slow=outer["slow"], steps=clusters["steps"]), extra_rng, lambda *_: None)
        if clusters is not None:
            _cluster(predict, lower, upper, modes, extra_points, extra_predicted, extra_label, clusters, extra_rng,
                     lambda *_: None)
        # whole clusters: with boost_k the extras are ceil(extra / group) clusters, up to group - 1 points more
        extra_draw = dict(points=np.concatenate(extra_points).astype(np.float32),
                          predicted=np.concatenate(extra_predicted).astype(float), label=np.concatenate(extra_label),
                          seconds=time.monotonic() - extra_started)
        if clusters is not None:
            extra_draw["cluster_index"] = _cluster_index(extra_label, group)
    summary = [dict(weight=m["weight"], log_evidence=m["log_evidence"], log_evidence_error=m.get("log_evidence_error"),
                    log_evidence_spread=m["log_evidence_spread"], efficiency=m["efficiency"],
                    walkers=m["walkers"], peak=np.asarray(m["peak"], float).tolist(),
                    peak_value=m["peak_value"], acceptance=m["acceptance"],
                    mean=m["x"].mean(axis=0).tolist(), std=m["x"].std(axis=0).tolist(),
                    # an HMC chain: whether its walkers settled, after how many iterations in all; a mode that
                    # HMC gave up on (run by AIES): where and why
                    **{key: m[key] for key in ("settled", "chain_iterations", "hmc_fallback") if key in m})
               for m in modes]
    if shares is not None:
        for entry, share in zip(summary, shares):
            entry["share"] = float(share)
    cluster_reports = outer_reports = None
    if outer is not None:
        # acquisition.fast_slow.outer.boost_k: first the cosmologies at each posterior point's outer coordinates
        outer_reports = _cluster(predict, lower, upper, modes, points, predicted, label,
                                 dict(k=outer["k"], slow=outer["slow"], steps=clusters["steps"]), rng, log,
                                 what="cosmologies at its outer coordinates")
    if clusters is not None:
        cluster_reports = _cluster(predict, lower, upper, modes, points, predicted, label, clusters, rng, log)
    points = np.concatenate(points).astype(np.float32)
    log(f"   {len(points)} boost points: {', '.join(str(int(np.sum(np.concatenate(label) == k))) for k in range(len(modes)))} per mode")
    return points, dict(points=points, predicted=np.concatenate(predicted).astype(float),
                        label=np.concatenate(label), modes=summary, info=info,
                        selection=selection,
                        # a cluster's members are not independent draws: no unweighted correction from them either
                        evidence_correction_valid=not (config.density_filter and n) and clusters is None,
                        **({} if clusters is None else {"clusters": dict(
                            k=int(clusters["k"]), modes=cluster_reports,
                            **({} if outer is None else {"outer": dict(k=int(outer["k"]), modes=outer_reports)})),
                            "cluster_index": _cluster_index(label, group)}),
                        **({} if extra_draw is None else {"extra": extra_draw}))


def _cluster(predict, lower, upper, modes, points, predicted, label, clusters, rng, log, what="a cluster"):
    """acquisition.fast_slow.boost_k: every drawn point becomes the first of a cluster of k, in place in the
    per-mode lists points, predicted and label. A mode's members come from exp(predict) at their seed's slow
    coordinates, by the chain of dataset/fast_slow.py about the conditional Gaussian of that mode's own samples (of
    all the modes' samples where a mode has too few for a covariance). Returns the chains' reports, one per mode."""
    from dataset.fast_slow import draw_clusters, reference_from_chain

    k, slow, steps = int(clusters["k"]), np.asarray(clusters["slow"], int), int(clusters["steps"])
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)

    def density(x):
        return np.asarray(predict(np.asarray(x, np.float32)), float).reshape(-1)

    pooled, reports = None, []
    for m, mode in enumerate(modes):
        if not len(points[m]):
            reports.append(None)
            continue
        try:
            reference = reference_from_chain(mode["x"], slow, rng)
        except ValueError:
            if pooled is None:
                pooled = reference_from_chain(np.concatenate([other["x"] for other in modes]), slow, rng)
            reference = pooled
        members, report = draw_clusters(density, points[m], reference, lower, upper, k, steps, rng)
        seeds = np.array(points[m])
        points[m] = members.astype(np.float32)
        points[m][::k] = seeds                      # the drawn points themselves, to the last digit
        values = density(points[m])
        values[::k] = predicted[m]
        predicted[m] = values
        label[m] = np.repeat(label[m], k)
        reports.append(report)
        log(f"   mode {m + 1}: {len(seeds)} posterior points, each the first of "
            + (f"a cluster of {k} " if what == "a cluster" else f"{k} {what} ")
            + f"(chain of {steps} steps between members: acceptance {report['acceptance']:.2f}, a member against the "
            f"one before {report['cosine_next']:+.2f}, against the first {report['cosine_last']:+.2f})")
    return reports


def _cluster_index(label, group):
    """The cluster of every point of a clustered draw, numbered from 0 over the modes: each mode's rows (the
    per-mode list `label`) are its drawn points one after the other, each with the `group` - 1 members made from it
    (_cluster, the outer block first), so `group` consecutive rows of a mode are one cluster."""
    sizes = [len(rows) for rows in label]
    if any(size % group for size in sizes):
        raise ValueError(f"a mode's points are not whole clusters of {group}: {sizes}")
    return np.arange(sum(sizes)) // group


def join_cluster_index(first, second):
    """The cluster numbers of two sets of points of one boost, one after the other (its fresh points and its
    extras, acquisition.idle_points), the second set's numbered after the first's."""
    first, second = np.asarray(first, int), np.asarray(second, int)
    return np.concatenate([first, second + (int(first.max()) + 1 if len(first) else 0)])


def boost_report(draw, truth, ignore=None, zero_density=None):
    """Per mode: the network's error on its own posterior samples and the weights before and
    after the correction by the true values (aligned with draw["points"]).

    ignore : the finite value a launcher gives a point the likelihood refused
        (hpc/refused.py); such points are left out of the pooled error
        (utils/held_out.py) and counted there.
    zero_density : the -inf returns that are refusals of the likelihood (finish_boost marks
        every one, as hpc/analysis/true_check.py counts them).

    A refused point, by either mark, is a point where the true posterior is zero: it has
    weight zero and stays in the denominator of its mode's mean of exp(truth - network), as
    in hpc/analysis/true_check.py, and is counted (`refused`, `zero_density`). A point without any
    value (NaN, +inf, a -inf that is not marked) is another matter: what the mean would have
    been is not known, and the corrected weights are withheld for every mode (`failed`)."""
    from scipy.special import logsumexp

    truth = np.asarray(truth, float).ravel()
    modes = []
    zero_density = np.zeros(len(truth), bool) if zero_density is None else np.asarray(zero_density, bool)
    if zero_density.shape != truth.shape or np.any(zero_density & ~np.isneginf(truth)):
        raise ValueError("zero_density must mark only explicitly confirmed -inf returns")
    refused = np.zeros(len(truth), bool) if ignore is None else truth == ignore
    unresolved = ~np.isfinite(truth) & ~zero_density
    missing_mode = any(not np.any(draw["label"] == k) for k in range(len(draw["modes"])))
    correction_valid = bool(not missing_mode and draw.get("evidence_correction_valid", True) and not unresolved.any())
    reason = ("selection is not a posterior draw" if not draw.get("evidence_correction_valid", True)
              else "objective returns without a value (NaN or +inf)" if unresolved.any() else
                "one or more modes have no draws" if missing_mode else None)
    for k, mode in enumerate(draw["modes"]):
        rows = draw["label"] == k
        ok = rows & np.isfinite(truth) & ~refused
        d = truth[ok] - draw["predicted"][ok]
        record = dict(points=int(rows.sum()), failed=int(np.count_nonzero(rows & unresolved)),
                      refused=int(np.count_nonzero(rows & refused)),
                      zero_density=int(np.count_nonzero(rows & zero_density)), weight=mode["weight"])
        if len(d):
            w = np.exp(d - logsumexp(d))
            record.update(error_mean=float(-d.mean()), error_sd=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                          best_true=float(truth[ok].max()))
        if correction_valid and rows.any():
            # Refused draws (the refused value, a marked -inf) have weight zero but stay in the denominator.
            record.update(log_mean_exp=float(logsumexp(d) - np.log(rows.sum())),
                          effective_points=float(1.0 / np.sum(w ** 2)) if len(d) else 0.0)
        modes.append(record)
    known = [m for m in modes if "log_mean_exp" in m]
    if len(known) == len(modes):
        log_w = np.array([np.log(m["weight"]) + m["log_mean_exp"] for m in modes])
        if not np.isfinite(logsumexp(log_w)):
            correction_valid, reason = False, "all sampled importance weights are zero"
        for m, value in zip(modes if correction_valid else [], np.exp(log_w - logsumexp(log_w)) if correction_valid else []):
            m["corrected_weight"] = float(value)
    # The network against the true values over all the points, whatever the selection: an
    # error of the network where its posterior is, not a correction of anything.
    from utils.held_out import held_out_error

    return dict(modes=modes, n=int(len(truth)), failed=int(np.count_nonzero(unresolved)), refused=int(refused.sum()),
                zero_density=int(zero_density.sum()),
                evidence_correction_valid=correction_valid, correction_withheld_reason=reason, selection=draw.get("selection"),
                error=held_out_error(draw["predicted"], truth, ignore=ignore),
                evidence=boost_evidence(draw, truth, refused, unresolved))


# Below this fraction of effective points (Kish) in a mode that carries the evidence, the
# corrected ln Z is not `reliable`: the mean of exp(D) rests on the few points where the network
# is lowest against the truth, and it reads low with an error that is too small. Measured on the
# twisted Gaussians (6 December 2026): 101 boosts with at least half their points effective were
# all within 0.015 of the exact ln Z; the two below, 2% and 13% effective (network scatter at
# the points 0.94 and 0.79), read 0.54 and 0.20 low, three times their error.
EFFECTIVE_FLOOR = 0.5

# A point of a mode whose true value lies more than FALSE_DEPTH below the network, against the
# mode's median of true minus network, is a point where the network has posterior and the truth
# has none. Where more than FALSE_SHARE of the points of a mode that carries the evidence are
# such points, a part of that mode of the network is false, its chain and bridge were made on a
# distribution that is not the posterior, and the corrected ln Z is not `reliable` although most
# of its points are effective. One real boost did this (a w0wa network with a false maximum
# 1700 above the best true value at a corner of the prior, 21 December 2026): 4.8% of the real
# mode's points lay on the slope of the false maximum, 90% of its points were effective, and its
# corrected ln Z was 0.2 above the run's other boosts, ten times its error. Of 2411 earlier
# boosts with at least half their points effective (279 runs: twisted Gaussians to 160
# parameters, Euclid, axion, SIDR+DRMD, SInu, DUNE, CMB at 49 to 152 parameters) no other had
# more than 1% of a mode's points 50 below. Points the likelihood refused are not counted: they
# are zeros of the true posterior, not errors of the network.
FALSE_DEPTH = 50.0
FALSE_SHARE = 0.01


def boost_evidence(draw, truth, refused, unresolved):
    """ln Z of the boost's network and ln Z with the true values at the boost's points.

    The network's: ln sum_k Z_k over the modes' bridge evidences, with the error of the sum
    from the modes' `log_evidence_error`. With the true values: Z = sum_k Z_k <exp(D)>_k, D =
    true minus network at mode k's points, the mean over all of them, a refused point (the
    refused value, a marked -inf) with weight zero, as for the corrected weights. Its error
    adds each mode's bridge error and the standard error of ln <exp(D)>_k (delta method) in
    quadrature, weighted by the corrected shares.

    The unit of that standard error (`error_unit`) is the point, or the cluster where the points
    come in clusters that share their slow parameters (acquisition.fast_slow.boost_k; the outer
    cluster with outer.boost_k; draw["cluster_index"]): the network's error is correlated within
    a cluster, and n points in clusters of k say less about the mean than n independent ones.
    With w = exp(D) (0 at a refused point), m its mean over the mode's n points and s_j the sum
    of w - m over cluster j of G, the error of ln m is sqrt(G / (G - 1) sum_j s_j^2) / (n m),
    which is std(w) / (m sqrt(n)) for clusters of one point. On the saved boosts of 21 real runs
    with clusters of 4 or 8 (25 December 2026) it is 1.0 to 1.9 times what the same points would
    give as independent ones. The value itself, `effective_fraction` and `false_fraction` are
    over the points, as without clusters.

    Unfiltered points are posterior draws of the network and the identity is exact. Filtered
    points (acquisition.boost.density_filter) are not, and lean towards where the training set
    is thin: the value is then `approximate`. Measured (6 December 2026): on twisted Gaussians
    of 10 to 40 parameters with an exact ln Z, the filtered correction left 0.001-0.005 of the
    exact ln Z from the second boost on (0.002-0.05 without it); on three 44-parameter Euclid
    networks it agreed with the same correction at independent posterior samples to within
    0.01 from the fifth boost on.

    `effective_fraction` is the smallest fraction of effective points over the modes that carry
    at least 1% of the corrected evidence; below EFFECTIVE_FLOOR the value is not `reliable`.
    `false_fraction` is the largest share, over the same modes, of points whose true value is
    more than FALSE_DEPTH below the network (against the mode's median of true minus network);
    above FALSE_SHARE the value is not `reliable` either.

    Withheld (`withheld` gives the reason) when a point has no value (NaN, +inf, an unmarked
    -inf), a mode has no point, or every point of every mode was refused."""
    from scipy.special import logsumexp

    filtered = not draw.get("evidence_correction_valid", True)
    modes = draw["modes"]
    out = dict(points="density filter" if filtered else "posterior draws", approximate=filtered)
    values = [m.get("log_evidence") for m in modes]
    if not modes or any(v is None or not np.isfinite(v) for v in values):
        return dict(out, network=None, corrected=None, withheld="a mode without a finite bridge evidence")
    values = np.array(values, float)
    errors = [m.get("log_evidence_error") for m in modes]
    errors = None if any(e is None for e in errors) else np.array(errors, float)
    network = float(logsumexp(values))
    shares = np.exp(values - network)
    out["network"] = dict(log_evidence=network,
                          error=None if errors is None else float(np.sqrt(np.sum((shares * errors) ** 2))))
    label = np.asarray(draw["label"])
    reason = ("objective returns without a value (NaN or +inf)" if unresolved.any() else
              "one or more modes have no points" if any(not np.any(label == k) for k in range(len(modes))) else None)
    if reason is not None:
        return dict(out, corrected=None, withheld=reason)
    cluster = draw.get("cluster_index")
    if cluster is not None:
        cluster = np.asarray(cluster)
        if cluster.shape != label.shape:
            raise ValueError("the draw's cluster_index does not number its points")
    log_mean, standard, effective, false = [], [], [], []
    for k in range(len(modes)):
        rows = label == k
        ok = rows & np.isfinite(truth) & ~refused
        d = truth[ok] - np.asarray(draw["predicted"], float)[ok]
        n = int(rows.sum())
        if not len(d):
            log_mean.append(-np.inf)
            standard.append(0.0)
            effective.append(0.0)
            false.append(0.0)
            continue
        if cluster is None:
            w = np.concatenate([np.exp(d - d.max()), np.zeros(n - len(d))])   # refused points: weight zero, counted
        else:
            w = np.zeros(n)                              # in the rows' order: a refused point stays in its cluster
            w[ok[rows]] = np.exp(d - d.max())
        log_mean.append(float(d.max() + np.log(w.mean())))
        standard.append(_error_of_log_mean(w, None if cluster is None else cluster[rows]))
        effective.append(float(w.sum() ** 2 / np.sum(w ** 2) / n))
        false.append(float(np.count_nonzero(d < np.median(d) - FALSE_DEPTH) / n))
    corrected_k = values + np.array(log_mean)
    if not np.any(np.isfinite(corrected_k)):
        return dict(out, corrected=None, withheld="every point of every mode was refused")
    corrected = float(logsumexp(corrected_k))
    weights = np.exp(corrected_k - corrected)
    standard = np.array(standard)
    correction_error = float(np.sqrt(np.sum((weights * standard) ** 2)))
    fraction = float(min(f for f, c in zip(effective, weights) if c >= 0.01))
    false_fraction = float(max(f for f, c in zip(false, weights) if c >= 0.01))
    out["corrected"] = dict(
        log_evidence=corrected, correction=corrected - network, correction_error=correction_error,
        error=None if errors is None else float(np.sqrt(np.sum(weights ** 2 * (errors ** 2 + standard ** 2)))),
        effective_fraction=fraction, false_fraction=false_fraction,
        reliable=fraction >= EFFECTIVE_FLOOR and false_fraction <= FALSE_SHARE,
        error_unit="point" if cluster is None else "cluster")
    out["withheld"] = None
    return out


def _error_of_log_mean(w, cluster=None):
    """The standard error of ln mean(w) (delta method). cluster: the cluster of each weight where they come in
    clusters, which are then the independent units: with s_j the sum of w - mean(w) over cluster j of G, the
    variance of the sum of the weights is G / (G - 1) sum_j s_j^2 (clusters of any sizes; n var(w) for clusters of
    one). Infinite with fewer than two units."""
    n = len(w)
    if cluster is None:
        return float(np.std(w, ddof=1) / w.mean() / np.sqrt(n)) if n > 1 else float("inf")
    sums = np.bincount(np.unique(cluster, return_inverse=True)[1], weights=w - w.mean())
    units = len(sums)
    if units < 2:
        return float("inf")
    return float(np.sqrt(units / (units - 1.0) * np.sum(sums ** 2)) / (n * w.mean()))


def evidence_line(evidence):
    """The boost's line of the log on its evidence."""
    net = evidence.get("network")
    if net is None:
        return f"ln Z: not known ({evidence['withheld']})"
    pm = lambda e: "" if e is None else f" +- {e:.4f}"
    line = f"ln Z of the network {net['log_evidence']:.4f}{pm(net['error'])}"
    c = evidence.get("corrected")
    if c is None:
        return line + f"; with the true values withheld ({evidence['withheld']})"
    return (line + f"; with the true values at the boost points {c['log_evidence']:.4f}{pm(c['error'])} (correction "
            f"{c['correction']:+.4f} +- {c['correction_error']:.4f})"
            + ("" if c["reliable"] else
               f"; NOT RELIABLE, only {100 * c['effective_fraction']:.0f}% effective points: the "
               "correction rests on a few of them, reads low and its error is too small"
               if c["effective_fraction"] < EFFECTIVE_FLOOR else
               f"; NOT RELIABLE, {100 * c.get('false_fraction', 0.0):.1f}% of the points of a mode that carries the evidence "
               f"have a true value more than {FALSE_DEPTH:g} below the network: a part of that mode of the network is false")
            + ("; approximate, the points are density-filtered, not posterior draws" if evidence["approximate"] else ""))


def mode_line(k, m, report):
    """A mode's line of the boost's log, from its record."""
    without = m["failed"] + m.get("refused", 0) + m["zero_density"]
    refused = m.get("refused", 0) + m["zero_density"]
    if not report["evidence_correction_valid"]:
        return (f"mode {k + 1}: {m['points'] - without} usable points; "
                f"posterior weight correction withheld ({report['correction_withheld_reason']})")
    if "log_mean_exp" not in m:
        return f"mode {k + 1}: no finite true value among its {m['points']} points"
    return (f"mode {k + 1}: {m['points'] - without} true values"
            + (f" ({refused} refused: zero weight, counted in the mean)" if refused else "")
            + f"; network minus truth {m.get('error_mean', float('nan')):+.2f} "
            f"(sd {m.get('error_sd', float('nan')):.2f}), {m['effective_points']:.0f} effective points; weight {100 * m['weight']:.1f}% "
            + (f"-> {100 * m['corrected_weight']:.1f}% with the true values" if "corrected_weight" in m else ""))


# A launcher may round a batch to single precision and keep it inside the box as single
# precision holds it (hpc/launch.py): a point within the last digit of an edge is then
# evaluated one step inside. Farther than this from every drawn point, in units in the last
# place of single precision, an evaluated point is not one of the boost's.
MOVED_BY_A_LAUNCHER = 2


def finish_boost(directory, iteration, names, draw, inputs, targets, log=print, ignore=None):
    """Report and files of a boost, from the evaluated (inputs, targets) in whatever order.

    An evaluated point is the drawn point with the same single-precision coordinates. One
    that a launcher moved by the last digit to keep it inside the box (MOVED_BY_A_LAUNCHER)
    is the nearest drawn point not yet matched, and the boost's file records it where it was
    evaluated, which is where the training set has it. Any other point stops the run."""
    import pandas as pd

    from collections import defaultdict, deque
    drawn = np.ascontiguousarray(draw["points"], np.float32)
    position = defaultdict(deque)
    for i, point in enumerate(drawn):
        position[point.tobytes()].append(i)
    truth = np.full(len(drawn), np.nan)
    recorded = np.array(draw["points"])              # a copy, of the draw's own precision: the file is as it was
    matched, moved = np.zeros(len(drawn), bool), []
    for point, value in zip(np.ascontiguousarray(inputs, np.float32), np.asarray(targets, float).ravel()):
        key = point.tobytes()
        if position[key]:
            row = position[key].popleft()
            truth[row], matched[row] = value, True
        else:
            moved.append((point, value))
    for point, value in moved:
        free = np.flatnonzero(~matched)
        if len(free):
            step = np.spacing(np.maximum(np.abs(drawn[free]), np.abs(point))).astype(float)
            apart = np.max(np.abs(drawn[free].astype(float) - point.astype(float)) / step, axis=1)
            nearest = int(np.argmin(apart))
        if not len(free) or apart[nearest] > MOVED_BY_A_LAUNCHER:
            raise ValueError("unexpected or extra boost evaluation coordinate: an evaluated point is not a drawn one, "
                             f"nor within {MOVED_BY_A_LAUNCHER} units in the last place of single precision of one")
        row = free[nearest]
        truth[row], matched[row], recorded[row] = value, True, point
    if moved:
        log(f"   {len(moved)} of the {len(drawn)} boost points were evaluated one step of single precision from where they "
            "were drawn, inside an edge of the box (the launcher's rounding), and are recorded as evaluated")
    # A -inf return is the likelihood's refusal of the point (a logged error of the Boltzmann
    # code, hpc/refused.py; the prior outside its support), as the true check counts it.
    report = boost_report(draw, truth, ignore=ignore, zero_density=np.isneginf(truth))
    for k, m in enumerate(report["modes"]):
        log("   " + mode_line(k, m, report))
    log("   " + evidence_line(report["evidence"]))
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(recorded, columns=list(names))
    frame["loglkl"] = truth
    frame["predicted"] = draw["predicted"]
    frame["mode"] = draw["label"] + 1
    with atomic_path(directory / f"boost_it_{iteration}.csv") as temporary:
        frame.to_csv(temporary, index=False)
    report.update(iteration=int(iteration), search=draw["info"], created=time.strftime("%Y-%m-%d %H:%M:%S"),
                  # acquisition.idle_points: the boost's own points the report stands on (fresh and extras)
                  **({"idle": draw["idle"]} if "idle" in draw else {}))
    for m, extra in zip(report["modes"], draw["modes"]):
        m.update({key: extra[key] for key in extra if key != "weight"})
    _write(directory / f"boost_it_{iteration}.json", report)
    # What the user needs to decide whether another boost is worth its true calls: the error of
    # the network at this boost's points, which it had not seen, and the same for the boosts before.
    from utils.held_out import describe

    log(f"   network {iteration} at its boost points, which it had not seen: network minus truth " + describe(report["error"]))
    history = boost_errors(directory, iteration)
    if len(history) > 1:
        log("   scatter at the boost points, boost by boost: " + ", ".join(f"{value:.3g}" for _, value in history))
    return report


def record_start(directory, iteration, configured, verdict, temperature, threshold):
    """The ordinary loop converged at `iteration`, before acquisition.boost.start_iteration:
    the boosts begin there. RUN/boost/start.json; a continued run reads it (recorded_start)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / "start.json",
           dict(start_iteration=int(iteration), configured=int(configured), reason="the ordinary loop converged",
                scatter_at_the_tempered_batches=verdict["used"], threshold=float(threshold), temperature=float(temperature),
                limit=verdict["limit"], created=time.strftime("%Y-%m-%d %H:%M:%S")))


def recorded_start(directory):
    """The iteration at which a run's boosts began because its ordinary loop had converged
    (RUN/boost/start.json), or None."""
    file = Path(directory) / "start.json"
    return int(json.loads(file.read_text())["start_iteration"]) if file.exists() else None


def record_fallback(directory, iteration, reason):
    """A boost iteration that could not draw its points and acquired as an ordinary iteration
    instead: RUN/boost/fallback_it_N.json. It has no boost_it_N files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / f"fallback_it_{iteration}.json",
           dict(iteration=int(iteration), reason=str(reason), acquired="tempered batch",
                created=time.strftime("%Y-%m-%d %H:%M:%S")))


def boost_errors(directory, through=None):
    """[(iteration, scatter of network minus truth at that boost's points)] from the boost
    reports of a run, up to iteration `through`."""
    out = []
    for file in Path(directory).glob("boost_it_*.json"):
        saved = json.loads(file.read_text())
        error = saved.get("error")
        if error is None and len(saved.get("modes", [])) == 1:      # a report written before the pooled error
            error = dict(sd=saved["modes"][0].get("error_sd"))
        if error and error.get("sd") is not None and (through is None or saved["iteration"] <= through):
            out.append((int(saved["iteration"]), float(error["sd"])))
    return sorted(out)
