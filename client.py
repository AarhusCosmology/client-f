import argparse
import json
import os
from functools import wraps
from run.storage import PhaseStore, RunLock, save_model
import time
from pathlib import Path

import numpy as np

from likelihood.base import build_likelihood
from utils.mpi_utils import (
    bcast,
    bcast_idle,
    broadcast_and_evaluate,
    get_size,
    is_master,
    is_mpi_available,
    print_master,
)


_CHECKOUT_WARNED = {}   # the changed checkout write_run_index last warned about


def write_run_index(run_dir):
    """RUN/run.json (run/layout.py): what the run holds per iteration. Only an index, built
    from the files: a failure to write it is reported and the run goes on."""
    from run.layout import write_index

    try:
        client = write_index(run_dir).get("client") or {}
    except Exception as error:          # noqa: BLE001 - the index must never stop a run
        print_master(f"Warning: run.json not written ({type(error).__name__}: {error})")
        return
    changed = client.get("changed_to")
    if changed and changed != _CHECKOUT_WARNED.get("changed_to"):
        # client.py imports its modules as it needs them: a module first imported from here on is the new one.
        _CHECKOUT_WARNED["changed_to"] = changed
        print_master(f"Warning: the CLiENT checkout has changed under this run: it began at {str(client.get('commit'))[:7]}"
                     f"{' (modified)' if client.get('modified') else ''} and is at {str(changed.get('commit'))[:7]}"
                     f"{' (modified)' if changed.get('modified') else ''} now. Modules imported from here on are the new "
                     "ones; run.json records both (client.changed_to).")


def draw_peak_samples(cfg, likelihood, inputs, targets, master,
                      n_draw, seed, context=""):
    """Points drawn from the Gaussian the quadratic response surface implies.

    Returns the NEW (inputs, targets) only; the caller decides where they go. The
    surface's vertex is a good estimate of where the maximum is, but a poor training
    point on its own: its log-likelihood sits hundreds of units above the rest of the
    design, so the msre weighting collapses onto it and the network fits one point. A
    *sample* from the same fit lands 0.5*T*ndim +/- 0.5*T*sqrt(2*ndim) below the vertex
    instead -- a few loss margins down, spread over a comparable width -- which is the
    regime the weighting expects.

    Drawn at the acquisition temperature, so the injected points span the log-likelihood
    range the sampler will actually visit. Costs n_draw true evaluations per call.

    Note the interaction with training.msre_ess_floor: the injected set is bimodal, and
    the floor targets an effective sample size over the *whole* training set, so it is
    forced to a very large c unless n_draw > alpha * n_train / (1 - alpha). See the
    README.
    """
    if master:
        from dataset.peak_samples import INJECT_WINDOW, gaussian_peak_samples

        bounds = np.array(
            [[lo, hi] for lo, hi in likelihood.prior_bounds.values()], dtype=float
        )
        injected, info = gaussian_peak_samples(
            inputs,
            np.asarray(targets).reshape(-1),
            n_draw=n_draw,
            temperature=cfg.acquisition.target_temperature,
            bounds=bounds,
            seed=seed,
            window=INJECT_WINDOW,
        )
        fitted = (f"{len(targets)} points" if info["window_depth"] is None else
                  f"the {info['n_fit']} of {info['n_all']} points within "
                  f"{info['window_depth']:.0f} log-units of the best ({info['best_fitted']:.1f}; "
                  f"{info['n_projected']} wrong-sign curvatures, width capped along "
                  f"{info['n_capped']} directions)")
        print_master(
            f"{context}Injecting {len(injected)} points from the quadfit Gaussian at "
            f"T={cfg.acquisition.target_temperature:g}: fitted on "
            f"{fitted}, vertex value "
            f"{info['model_value']:.1f}, predicted deficit {info['deficit'].mean():.1f} "
            f"+/- {info['deficit'].std():.1f} (law {info['deficit_mean_expected']:.1f} "
            f"+/- {info['deficit_sd_expected']:.1f}), draw acceptance "
            f"{info['acceptance']:.2f}, fit rms {info['resid']:.1f}"
        )
    else:
        injected = None

    journal = getattr(likelihood, "_client_calls", None)
    previous_stage = None if journal is None else journal.stage
    if journal is not None:
        journal.stage = previous_stage + "/injection"
    try:
        new_inputs, new_targets, new_derived = evaluate_true(likelihood, injected)
    finally:
        if journal is not None:
            journal.stage = previous_stage
    if not master:
        return None, None, None

    # A point the backend refuses (a Boltzmann code's error, turned into -inf by the
    # backend) is left out, as everywhere else in the loop; all of them may be.
    ok = np.isfinite(new_targets)
    if ok.any():
        print_master(
            f"   injected log-likelihood range "
            f"[{new_targets[ok].min():.1f}, {new_targets[ok].max():.1f}]"
        )
    if not ok.all():
        print_master(
            f"   {ok.size - np.count_nonzero(ok)} of the {ok.size} injected points have no "
            f"finite log-likelihood and are left out"
        )
    return new_inputs[ok], new_targets[ok], new_derived[ok]


def evaluate_true(likelihood, samples, group=1):
    """True evaluations of master-owned `samples` across MPI ranks.

    Returns (inputs, targets, derived) with derived of shape (n, n_derived): every
    true evaluation already computes the backend's derived parameters, so they are
    kept at no extra cost. Workers get empty arrays back, as from
    broadcast_and_evaluate.

    group (acquisition.fast_slow, the same on every rank): consecutive samples in groups of
    this many are evaluated one after the other on one rank.
    """
    try:
        inputs, values = broadcast_and_evaluate(samples=samples, evaluator=_evaluator(likelihood),
                                                **({} if group == 1 else {"group": group}))
    finally:
        _journal_written(likelihood)
    targets, derived = likelihood.split_evaluations(values)
    return inputs, targets, derived


def count_idle_points(collected, likelihood, boost, cap):
    """acquisition.idle_points (docs/idle_points.md), master only: of the extras `idle_points.collect` returned, those
    that take the place of points of this acquisition's batch: drawn beside a batch of its kind (`boost`), in whole
    clusters, at most `cap` points (whole clusters of it). Returns (inputs, targets, derived, record): every counted
    point, in clusters as drawn, with NaN where its evaluation failed, as a batch's values are; record["counted"] how
    many points of the batch they take the place of."""
    from utils import idle_points

    points, values, record = collected
    group = max(1, int(record.get("group", 1)))
    same = bool(record["boost"]) == bool(boost)
    rows = np.flatnonzero(idle_points.whole_clusters(record))[:max(0, int(cap)) // group * group] if same else []
    width = 1 + likelihood.n_derived
    table = np.vstack([np.full(width, np.nan) if values[i] is None else np.asarray(values[i], float).reshape(-1)
                       for i in rows]) if len(rows) else np.empty((0, width))
    targets, derived = likelihood.split_evaluations(table)
    failed = sum(1 for i in rows if values[i] is None)
    record.update(counted=int(len(rows)), other_kind=not same,
                  cut_off=int(np.count_nonzero(~idle_points.whole_clusters(record))) if len(values) else 0,
                  nonfinite=int(np.count_nonzero(~np.isfinite(targets)) - failed))
    inputs = np.asarray(points, np.float32)[rows] if len(rows) else np.empty((0, likelihood.ndim), np.float32)
    return inputs, targets, derived, record


def complete_boost_report(pending, collected, likelihood, directory, ignore, log=print_master):
    """acquisition.idle_points, master only: the report of the boost of network pending["iteration"] once more, on its
    fresh points and the extras it drew that came back from the gap after it (posterior draws of the same network,
    which no network before the next one has seen; dataset/boost.py finish_boost). Returns the report, or None where
    none of them came back."""
    from dataset.boost import finish_boost, join_cluster_index

    points, values, _ = collected
    extra = pending["extra"]
    position = {row.tobytes(): i for i, row in enumerate(np.ascontiguousarray(extra["points"], np.float32))}
    rows, inputs, found = [], [], []
    for x, value in zip(np.ascontiguousarray(points, np.float32), values):
        i = position.get(x.tobytes())
        if i is not None and value is not None:
            rows.append(i)
            inputs.append(x)
            found.append(np.asarray(value, float).reshape(-1))
    if not rows:
        return None
    targets, _ = likelihood.split_evaluations(np.vstack(found))
    draw = pending["draw"]
    combined = dict(draw, points=np.concatenate([draw["points"], extra["points"][rows]]),
                    predicted=np.concatenate([draw["predicted"], extra["predicted"][rows]]),
                    label=np.concatenate([draw["label"], extra["label"][rows]]),
                    idle=dict(draw["idle"], own_extras=int(len(rows))),
                    # acquisition.fast_slow.boost_k: an extra keeps its cluster, whole or not, for the error of ln Z
                    **({} if "cluster_index" not in draw else {"cluster_index": join_cluster_index(
                        draw["cluster_index"], extra["cluster_index"][rows])}))
    log(f"   the report of boost {pending['iteration']} once more, with {len(rows)} of its extras, evaluated in the gap "
        "after it:")
    return finish_boost(directory, pending["iteration"], likelihood.param_names, combined,
                        np.concatenate([np.asarray(pending["inputs"], np.float32).reshape(-1, likelihood.ndim),
                                        np.asarray(inputs, np.float32)]),
                        np.concatenate([np.asarray(pending["targets"], float).ravel(), targets]), log=log,
                        ignore=ignore)


def store_held_out(metrics_tracker, iteration, error):
    """acquisition.idle_points: a boost's error at its points, once its report is complete, in its acquisition's row."""
    row = metrics_tracker.acquisition_metrics.get(iteration)
    if row is not None:
        error = error or {}
        row.held_out_n, row.held_out_rms, row.held_out_bias = error.get("n"), error.get("rms"), error.get("bias")
        row.held_out_sd, row.held_out_largest = error.get("sd"), error.get("largest")


def record_idle_points(record, directory, iteration, added, handed_out=0, drawing_seconds=None, log=print_master):
    """acquisition.idle_points, master only: RUN/idle_points/idle_it_N.json, the extras collected at acquisition N
    (drawn by network N - 1: how many were handed out, evaluated, counted and added, per rank) and those handed out
    after it, and the log's lines on them."""
    record.update(iteration=int(iteration), drawn_by_network=int(iteration) - 1 if record["handed"] else None,
                  added=int(added), handing_out=int(handed_out or 0),
                  drawing_seconds=None if drawing_seconds is None else round(float(drawing_seconds), 2))
    directory.mkdir(exist_ok=True)
    (directory / f"idle_it_{iteration}.json").write_text(json.dumps(record, indent=1))
    if record["handing_out"]:
        log(f"   idle ranks: {record['handing_out']} extras of network {iteration} handed out"
            + ("" if drawing_seconds is None else f" (drawn in {drawing_seconds:.1f} s)"))


def _journal_written(likelihood):
    """This rank's share of a batch is done: its call journal writes what it holds (run/objective_calls.py)."""
    journal = getattr(likelihood, "_client_calls", None)
    if journal is not None:
        journal.write()


def _evaluator(likelihood):
    """The likelihood's evaluate_with_derived, through the run's call journal when it has one."""
    journal = getattr(likelihood, "_client_calls", None)
    return likelihood.evaluate_with_derived if journal is None else lambda x: journal.evaluate(likelihood, x)


def draw_boost_points(cfg, predict, lower, upper, tempered, iteration, dataset, directory, master, clusters=None,
                      cooled=None, extra=0, n=None):
    """The points of a boost iteration: the master draws them while the workers sleep.

    Returns (points, draw, boosting) on every rank; points and draw are None on a worker.
    boosting comes back False, on every rank, when the network has no mode to draw posterior
    samples from (sampling.modes.NoModeFound): it is not ready for a boost, and the iteration
    then acquires as an ordinary one does, which is what such a network needs. The master
    writes RUN/boost/fallback_it_N.json. predict, tempered, dataset and directory are the
    master's; a worker passes None. clusters: acquisition.fast_slow.boost_k (dataset/boost.py draw_boost).
    cooled: the cooled walkers of the audit's chain search when the chain is this network's (draw_boost).
    extra, n: acquisition.idle_points, the extras drawn beside the boost (draw["extra"]) and the boost's own points
    where extras of the gap before it took the place of the others.
    """
    points = draw = None
    boosting = True
    if master:
        from dataset.boost import draw_boost, record_fallback
        from sampling.modes import NoModeFound

        try:
            points, draw = draw_boost(
                predict, lower, upper, tempered, cfg.sampling.temperature, cfg.acquisition.boost,
                seed=None if cfg.seed is None else cfg.seed + 104729 * (iteration + 1),
                log=print_master,
                dataset=dataset,
                **({} if clusters is None else {"clusters": clusters}),
                **({} if cooled is None else {"cooled": cooled}),
                **({} if not extra else {"extra": extra, "extra_seed": None if cfg.seed is None
                                         else cfg.seed + 179424691 * (iteration + 1)}),
                **({} if n is None else {"n": n}),
            )
        except NoModeFound as error:
            points = draw = None
            boosting = False
            record_fallback(directory, iteration, error)
            print_master(
                f"   {error}. The network is not ready for a boost: this iteration acquires "
                "as an ordinary one does instead"
            )
    # The workers slept through the master's sampling; they learn here whether it is a boost.
    return points, draw, bcast_idle(boosting)


def tempered_convergence(cfg, metrics_tracker, iteration, use_convergence, boosts_follow):
    """The criterion of the ordinary loop on its own true evaluations (convergence.metric:
    tempered_batch_scatter; convergence/convergence.py). Master only, in an ordinary iteration,
    once network `iteration` is trained. Prints the verdict, records it, and returns
    (stop, hand over, verdict): stop when the loop has converged and nothing follows; hand
    over when it has converged and the run has boosts still to begin (`boosts_follow`).
    With the number of iterations given (-i) the verdict is printed and nothing follows."""
    from convergence.convergence import TEMPERED_BATCH_SCATTER, tempered_verdict

    scatters = {k: m.held_out_sd for k, m in metrics_tracker.acquisition_metrics.items()}
    verdict = tempered_verdict(scatters, iteration, cfg.sampling.temperature,
                               cfg.convergence.threshold, cfg.convergence.consecutive)
    first = iteration - cfg.convergence.consecutive
    if first < 0:
        print_master(f"{TEMPERED_BATCH_SCATTER}: not yet, it takes the tempered batches of "
                     f"{cfg.convergence.consecutive} networks")
        return False, False, verdict
    shown = ", ".join("not known" if v is None else f"{v:.3g}" for v in verdict["used"])
    print_master(
        f"{TEMPERED_BATCH_SCATTER}: {shown} at the tempered batch"
        + (f"es of networks {first} to {iteration - 1}" if cfg.convergence.consecutive > 1 else f" of network {first}")
        + f", against {cfg.convergence.threshold:g} x T = {verdict['limit']:.3g}: "
        + ("converged" if verdict["converged"] else "not converged")
    )
    if verdict["value"] is not None:
        metrics_tracker.add_convergence_metrics(
            iteration=iteration,
            metric_value=verdict["value"],
            converged=verdict["converged"],
            metric_name=TEMPERED_BATCH_SCATTER,
        )
        metrics_tracker.save_all_metrics()
    if not verdict["converged"]:
        return False, False, verdict
    if not use_convergence:
        print_master("   nothing follows from it: the number of iterations was given (-i)")
        return False, False, verdict
    if boosts_follow:
        return False, True, verdict
    print_master("Convergence criterion met, stopping...")
    return True, False, verdict


def audit_network(cfg, likelihood, master, run_audit=False, evaluation_journal=None, penalty_source=None, **arguments):
    """Audit collectives transport evaluation errors before all ranks stop together."""
    from utils.mpi_utils import _MESSAGE_TOLD, broadcast_and_evaluate_checked

    def batch(points):
        try:
            x, values, errors = broadcast_and_evaluate_checked(
                points, _evaluator(likelihood), 1 + likelihood.n_derived)
        finally:
            _journal_written(likelihood)
        y, d = likelihood.split_evaluations(values)
        return x, y, d, errors

    if not master:
        while True:
            command = bcast_idle(None)
            if isinstance(command, dict) and "audit_error" in command:
                raise RuntimeError(command["audit_error"])
            if isinstance(command, dict) and "audit_search" in command:
                # acquisition.audit.search_ranks: this rank's share of a search's climbs, if it has one
                from training.audit_search import serve as serve_search
                from utils.mpi_utils import _get_communicator

                serve_search(_get_communicator())
                continue
            if not command:
                return None
            batch(None)
    if not run_audit:
        bcast_idle(False)
        return None
    from training.audit import audit_optima

    def evaluate(points):
        bcast_idle(True)
        x, y, d, errors = batch(points)
        if evaluation_journal is not None:
            import json
            path = Path(evaluation_journal)
            path.parent.mkdir(parents=True, exist_ok=True)
            by_point = {np.asarray(e["x"], float).tobytes(): e for e in errors}
            with path.open("a") as stream:
                for point, value in zip(x, y):
                    error = by_point.get(np.asarray(point, float).tobytes())
                    record = dict(x=point.tolist(), value=float(value) if np.isfinite(value) else None,
                                  status=("recoverable_exception" if error["recoverable"] else "fatal_exception")
                                  if error else ("finite" if np.isfinite(value) else "nonfinite"),
                                  error=error)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
        fatal = [e for e in errors if not e["recoverable"]]
        if fatal:
            raise RuntimeError(f"Fatal audit backend evaluation: {fatal[0]}")
        return x, y, d

    termination = False
    try:
        if penalty_source is not None and cfg.acquisition.audit.failure_policy == "penalize":
            from training.audit_failures import load_penalties
            arguments["penalties"] = load_penalties(*penalty_source)
        return audit_optima(evaluate=evaluate, config=cfg.acquisition.audit,
                            log=print_master, **arguments)
    except Exception as error:
        # Trimmed for the workers' receive (32 KiB): a long TensorFlow error does not fit it.
        termination = {"audit_error": str(error)[:_MESSAGE_TOLD]}
        raise
    finally:
        bcast_idle(termination)


def check_settings_for(cfg, ndim):
    """What the settings parser cannot know and the loop used to meet only after the initial
    design was paid for: the names Keras resolves, and the walkers against the dimension."""
    import tensorflow as tf

    problems = []
    # CLiENT's own: msre (training/losses.py) and alsing (model/activations.py).
    for setting, name, own, resolve in (("training.loss", cfg.training.loss, "msre", tf.keras.losses.get),
                                        ("model.activation", cfg.model.activation, "alsing", tf.keras.activations.get)):
        if name != own:
            try:
                resolve(name)
            except (ValueError, TypeError):
                problems.append(f"{setting}: {name!r} is neither CLiENT's own nor a name Keras knows")
    ensembles = [("sampling.n_walkers", cfg.sampling.n_walkers)]
    if cfg.acquisition.boost is not None:
        ensembles.append(("acquisition.boost.walkers", cfg.acquisition.boost.walkers))
    for setting, walkers in ensembles:
        if walkers < 2 * ndim:
            problems.append(f"{setting}: {walkers} walkers for {ndim} parameters; the ensemble "
                            f"sampler needs at least twice the dimension ({2 * ndim})")
    if problems:
        raise ValueError("The settings do not fit this problem: " + "; ".join(problems))


def fast_slow_index(cfg, likelihood):
    """acquisition.fast_slow: the indices of the slow parameters (the master's; needs the likelihood)."""
    from dataset.fast_slow import slow_indices

    slow_names = cfg.acquisition.fast_slow.slow
    if slow_names == "auto":
        slow_names = getattr(likelihood, "slow_parameters", lambda: None)()
        if not slow_names:
            raise ValueError(
                "acquisition.fast_slow.slow: auto found no sampled parameter that reaches a theory code "
                f"in the {cfg.likelihood.wrapper} likelihood; name the slow parameters")
    return slow_indices(likelihood.param_names, slow_names)


def fast_slow_outer_index(cfg, likelihood, slow_index):
    """acquisition.fast_slow.outer: the indices of the outer parameters, or None without the block (the master's)."""
    outer = cfg.acquisition.fast_slow.outer
    if outer is None:
        return None
    from dataset.fast_slow import outer_indices

    return outer_indices(likelihood.param_names, outer.slow, slow_index)


def build_initial_design(cfg, likelihood, master):
    """The initial design: a Latin hypercube (or whatever prior.sampling_strategy asks).

    Returns the samples on master only (None elsewhere), matching sample_prior's contract
    so the caller's broadcast_and_evaluate is unchanged.
    """
    if not master:
        return None
    from sampling.prior_sampler import sample_prior

    print_master(
        f"Generating {cfg.prior.n_samples} {cfg.prior.sampling_strategy} samples")
    return sample_prior(likelihood=likelihood, n_samples=cfg.prior.n_samples,
                        strategy=cfg.prior.sampling_strategy)


def inject_peak_samples(cfg, likelihood, inputs, targets, derived, master):
    """One-shot injection after the initial design (`prior.n_inject`)."""
    new_inputs, new_targets, new_derived = draw_peak_samples(
        cfg, likelihood, inputs, targets, master,
        n_draw=cfg.prior.n_inject, seed=cfg.seed,
    )
    if not master:
        return inputs, targets, derived

    inputs = np.vstack([inputs, new_inputs])
    targets = np.concatenate([targets, new_targets])
    derived = np.vstack([derived, new_derived])
    print_master(f"   training set now {len(targets)} points")
    return inputs, targets, derived


def _stop_peers_on_error(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except BaseException:
            import traceback
            from utils.mpi_utils import _get_communicator
            comm = _get_communicator()
            if comm is not None:
                traceback.print_exc()
                comm.Abort(1)
            raise
    return guarded


def schedule_note(environ=None):
    """A warning when CLIENT_MPI_SCHEDULE names no schedule (static, chunked), or None. The
    default, static, is then used."""
    import os

    environ = os.environ if environ is None else environ
    schedule = environ.get("CLIENT_MPI_SCHEDULE", "").strip().lower()
    if schedule and schedule not in ("static", "chunked"):
        return (f"CLIENT_MPI_SCHEDULE={environ['CLIENT_MPI_SCHEDULE']!r} is not a schedule (static, chunked): "
                "the default, static, is used.")
    return None


def rewind_to_start(run, args):
    """-s N in a run that has gone further than network N. The loop would do iteration N again
    in place and leave the later networks and training sets where they are: every phase record
    stays complete, and the next start without -s takes the latest files, which are the earlier
    line's and do not hold the points of the iteration done again. So it is refused, unless
    --rewind sets what belongs to the later iterations aside first (run.storage.set_later_aside)."""
    from run.run import latest_iteration
    from run.storage import set_later_aside

    if run.is_new or args.start is None:
        if args.rewind:
            raise RuntimeError("--rewind goes with -s N on a run directory: the network to go back to must be named")
        return
    latest = latest_iteration(run.run_dir)
    if args.start >= latest:
        if args.rewind:
            print_master(f"--rewind: the run holds nothing after iteration {args.start}; nothing is set aside")
        return
    if not args.rewind:
        raise RuntimeError(
            f"{run.run_dir} has gone on to iteration {latest}: -s {args.start} would do iteration {args.start} "
            "again in place and leave the later networks and training sets, which the next start without -s "
            "would continue from, without the points of the iteration done again. Add --rewind to set the "
            f"files of the iterations after {args.start} aside under {run.run_dir.name}/interrupted/ (nothing is "
            f"deleted) and go on from network {args.start}; to keep this run as it is, make another directory "
            "from it (for boosts from an earlier network: hpc/analysis/branch_run.py).")
    set_later_aside(run.run_dir, args.start, log=print_master)


def parse_arguments():
    """The command line. --help, a wrong argument and a combined emulator stop every rank alike
    here, before any rank waits for another: ordinary exits, not a job to abort."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input_or_dir", help="Input YAML file (new run) or run directory (continue)"
    )
    parser.add_argument(
        "-n", "--name", help="Run name/tag for organization (new runs only)"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="results",
        help="Base output directory (new runs only)",
    )
    parser.add_argument(
        "-r",
        "--retrain",
        action="store_true",
        help="Force retrain even if a saved model exists",
    )
    parser.add_argument(
        "-s",
        "--start",
        type=int,
        help="Starting iteration (continue only, auto-detected if omitted)",
    )
    parser.add_argument(
        "-i",
        "--iterations",
        type=int,
        help="Number of (additional) iterations to run (overrides convergence criterion)",
    )
    parser.add_argument("--rewind", action="store_true",
                        help="With -s N in a run that has gone further: set the files of the iterations after N "
                             "aside under RUN/interrupted/ (nothing is deleted) and go on from network N")
    parser.add_argument("--accept-identity-change", action="store_true",
                        help="Continue a run whose recorded objective identity differs from the current one, "
                             "after checking that the objective itself is unchanged; the old record is kept")
    args = parser.parse_args()
    if (Path(args.input_or_dir) / "combine.json").exists():
        raise SystemExit(f"{args.input_or_dir} is a combined emulator (client.py combine, its combine.json), "
                         "not a run to continue: continue its parts")
    return args


def main():
    run_client(parse_arguments())


@_stop_peers_on_error
def run_client(args):
    using_mpi = is_mpi_available()
    master = is_master()
    mpi_status = f"Enabled ({get_size()} processes)" if using_mpi else "Disabled"
    print_master(f"\nMPI status: {mpi_status}\n")

    # ---- Configuration (master loads the run and broadcasts it to workers) ----
    if master:
        from run.layout import note_start
        from run.metrics import MetricsTracker
        from run.run import Run

        note_start()   # the checkout's commit as this job found it, for run.json (run/layout.py)
        run = Run.from_args(args)
        if run.is_new:
            run.create_directories(args.input_or_dir)

        run_lock = RunLock(run.run_dir)
        import atexit
        atexit.register(run_lock.close)
        from run.storage import recover_rewind
        if not run.is_new and recover_rewind(run.run_dir, log=print_master):
            # The directory may have held only part of the old line when from_args first
            # chose an automatic start. Choose again after finishing the recorded rewind.
            run = Run.from_args(args)
        phases = PhaseStore(run.run_dir)
        # A phase the previous job began and did not commit is set aside and done again; where
        # the run starts is read once more, from what is committed.
        if not run.is_new and phases.recover(log=print_master):
            run = Run.from_args(args)
        rewind_to_start(run, args)
        phases.check()

        metrics_tracker = MetricsTracker(
            results_dir=run.run_dir,
            start_iteration=run.start_iteration,
            preserve_start_metrics=False if run.is_new else True,
        )

        print_master(f"Run ID: {run.run_id}")
        print_master(f"Run mode: {run.mode}")
        print_master(f"Run directory: {run.run_dir}\n")
    else:
        run = None
        metrics_tracker = None

    run = bcast(run)
    cfg = run.config

    # ---- Devices (utils/devices.py) ----
    # Before TensorFlow or a likelihood code touches a device: rank 0 and the members' ranks take
    # one GPU each, with memory growth, and every other rank hides the GPUs from itself.
    from utils.devices import set_up_devices, set_up_tensorflow
    from utils.mpi_utils import _get_communicator, _get_rank

    set_up_devices(cfg, _get_communicator(), _get_rank())
    if master:
        print_master(f"TensorFlow on rank 0: {set_up_tensorflow()}")

    # Seed before anything draws.
    if cfg.seed is not None:
        if master:
            import tensorflow as tf

            tf.keras.utils.set_random_seed(cfg.seed)
        else:
            # What set_random_seed does besides TensorFlow's own seed. A rank that only
            # evaluates the likelihood has no use for that one, and importing TensorFlow
            # for it cost 3.7 s and about 450 MB on every rank.
            import random

            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
        print_master(f"Seed: {cfg.seed} (AIES proposals excepted -- XLA discards them)")
    note = schedule_note()
    if note:
        print_master(f"WARNING: {note}")

    # ---- Likelihood ----
    print_master("initializing likelihood...")

    likelihood = build_likelihood(
        wrapper=cfg.likelihood.wrapper,
        input_path=cfg.likelihood.input,
    )
    if cfg.prior.n_sigma is not None:
        likelihood.restrict_prior_bounds(cfg.prior.n_sigma)
    if likelihood.n_derived:
        print_master(
            f"Recording {likelihood.n_derived} derived parameters with every true "
            f"evaluation: {', '.join(likelihood.derived_names)}"
        )

    from run.objective_calls import ObjectiveCalls
    from utils.mpi_utils import _get_rank
    likelihood._client_calls = ObjectiveCalls(run.run_dir, _get_rank(), every=cfg.storage.call_journal == "every")
    if master:
        from run.identity import identity, verify
        verify(run.run_dir, identity(likelihood, cfg), new=run.is_new,
               accept_change=args.accept_identity_change)

    # ---- Surrogate metadata ----
    if master:
        from dataset.dataset import TrainingDataset
        from likelihood.surrogate import SurrogateLikelihood, SurrogateMetadata

        surrogate_metadata = SurrogateMetadata.from_likelihood(likelihood)
        check_settings_for(cfg, len(surrogate_metadata.param_names))
        if run.is_new:
            surrogate_metadata.save(run.run_dir / "metadata.json")

        # Written on continued runs too, unlike metadata.json: a run recorded before
        # derived parameters existed starts recording them when it is continued.
        derived_metadata = None
        if not run.is_new:
            from derived.metadata import changed_since_recorded

            change = changed_since_recorded(run.derived_data_dir, likelihood.derived_names)
            if change is not None:
                added, removed = change
                print_master(
                    "Warning: the derived parameters differ from those this run was "
                    f"recorded with (added: {', '.join(added) or 'none'}; removed: "
                    f"{', '.join(removed) or 'none'}). With some backends that changes the "
                    "likelihood itself: Cobaya + CAMB computes sigma8 with high-precision "
                    "transfer functions, which moved Planck TT by 1.5 in log L at a fixed "
                    "point. Earlier targets may not be comparable with new ones."
                )
        if likelihood.n_derived:
            from derived.metadata import DerivedMetadata

            derived_metadata = DerivedMetadata.from_likelihood(likelihood)
            derived_metadata.save(run.derived_data_dir)
            if cfg.derived is not None:
                print_master(
                    "Derived-parameter emulator retrained every iteration, on "
                    f"{', '.join(derived_metadata.inputs)}"
                )
    else:
        surrogate_metadata = None


    # ---- Training data (new run) ----
    if run.is_new:
        prior_samples = build_initial_design(cfg, likelihood, master)
        # acquisition.fast_slow.design_k: the design in clusters that share their slow coordinates
        design_group = 1
        if cfg.acquisition.fast_slow is not None and cfg.acquisition.fast_slow.design_k is not None:
            design_group = cfg.acquisition.fast_slow.design_group
            if master:
                from dataset.fast_slow import cluster_design

                from sampling.prior_sampler import sample_prior

                if cfg.prior.n_samples % design_group:
                    raise ValueError(f"acquisition.fast_slow.design_k: prior.n_samples ({cfg.prior.n_samples}) "
                                     f"is not a multiple of {design_group}")
                design_k = cfg.acquisition.fast_slow.design_k
                slow_index = fast_slow_index(cfg, likelihood)
                # the cosmologies are a design of their own, of the same kind: stratified as the points are
                cosmologies = sample_prior(likelihood=likelihood, n_samples=cfg.prior.n_samples // design_k,
                                           strategy=cfg.prior.sampling_strategy)
                outer = cfg.acquisition.fast_slow.outer
                if outer is not None and outer.design_k is not None:
                    # acquisition.fast_slow.outer.design_k: the cosmologies in groups that share their outer
                    # coordinates, from a third design of the same kind
                    cosmologies = cluster_design(
                        cosmologies, fast_slow_outer_index(cfg, likelihood, slow_index), outer.design_k,
                        cosmologies=sample_prior(likelihood=likelihood, n_samples=cfg.prior.n_samples // design_group,
                                                 strategy=cfg.prior.sampling_strategy))
                prior_samples = cluster_design(prior_samples, slow_index, design_k, cosmologies=cosmologies)
                print_master(f"acquisition.fast_slow.design_k: the design's {len(prior_samples)} points are "
                             f"{len(prior_samples) // design_k} cosmologies, {design_k} points at each"
                             + ("" if design_group == design_k else
                                f"; outer.design_k: {len(prior_samples) // design_group} values of "
                                + ", ".join(outer.slow) + f", {design_group // design_k} cosmologies at each"))

        if master:
            phases.begin("initial")
        inputs, targets, derived = evaluate_true(likelihood, prior_samples, group=design_group)

        if master:
            valid = np.isfinite(targets)
            if not valid.all():
                inputs, targets, derived = inputs[valid], targets[valid], derived[valid]
                print_master(
                    f"Warning: filtered {valid.size - np.count_nonzero(valid)} targets with non-finite loglkl values"
                )


        if cfg.prior.n_inject > 0:
            inputs, targets, derived = inject_peak_samples(
                cfg, likelihood, inputs, targets, derived, master
            )

        if master:
            dataset = TrainingDataset(
                inputs=inputs,
                targets=targets,
                likelihood=likelihood,
                n_neighbors=cfg.acquisition.n_neighbors,
                target_temperature=cfg.acquisition.target_temperature,
                derived=derived,
            )
            written = dataset.save_set(run.run_dir, 0)          # the first set is always whole
            phases.complete("initial", [*written, run.run_dir / "metadata.json"])
            write_run_index(run.run_dir)
        else:
            dataset = None

    # --- Training data (continue run) ----
    else:
        if master:
            dataset = TrainingDataset.load(
                training_data_dir=run.training_data_dir,
                likelihood=likelihood,
                n_neighbors=cfg.acquisition.n_neighbors,
                target_temperature=cfg.acquisition.target_temperature,
                iteration=run.start_iteration,
                derived_data_dir=run.derived_data_dir,
            )
            from run.layout import set_files
            print_master(
                f"Loaded {len(dataset.inputs)} training samples from "
                + " + ".join(f.name for f in set_files(run.run_dir, run.start_iteration))
            )
            # Points selected by `client.py augment` for this training set (dataset/augment.py).
            augment_path = run.run_dir / "augmentation" / f"augment_it_{run.start_iteration}.csv"
            if augment_path.exists():
                from dataset.augment import read_augmentation

                extra_inputs, extra_targets = read_augmentation(augment_path, likelihood.param_names)
                dataset.add_data(inputs=extra_inputs, targets=extra_targets)
                print_master(
                    f"   plus {len(extra_targets)} augmentation points from {augment_path.name}: "
                    f"{len(dataset.inputs)} training samples"
                )
            start_model = run.trained_models_dir / f"model_it_{run.start_iteration}.keras"
            # Points the members' pilot added after training this iteration's saved network
            # (training.member_pilot, training/members.py), before its audit's.
            pilot_path = run.trained_models_dir / "members" / f"pilot_it_{run.start_iteration}.csv"
            if pilot_path.exists() and start_model.exists() and not run.retrain:
                from training.members import load_pilot

                extra_inputs, extra_targets, extra_derived = load_pilot(
                    run.run_dir, run.start_iteration, likelihood.param_names, likelihood.derived_names)
                if len(extra_targets):
                    dataset.add_data(inputs=extra_inputs, targets=extra_targets, derived=extra_derived)
                    print_master(
                        f"   plus {len(extra_targets)} pilot points from {pilot_path.name}: "
                        f"{len(dataset.inputs)} training samples"
                    )
            # Points the audit added while training this iteration's saved network
            # (training/audit.py). A network that will be retrained is audited again.
            audit_path = run.run_dir / "audit" / f"audit_it_{run.start_iteration}.csv"
            if audit_path.exists() and start_model.exists() and not run.retrain:
                from training.audit import load_audit

                extra_inputs, extra_targets, extra_derived = load_audit(
                    audit_path.parent, run.start_iteration, likelihood.param_names,
                    likelihood.derived_names)
                if len(extra_targets):
                    dataset.add_data(inputs=extra_inputs, targets=extra_targets,
                                     derived=extra_derived)
                    print_master(
                        f"   plus {len(extra_targets)} audit points from {audit_path.name}: "
                        f"{len(dataset.inputs)} training samples"
                    )
            if dataset.derived_names:
                n_known = int(np.count_nonzero(np.isfinite(dataset.derived).any(axis=1)))
                print_master(
                    f"   derived parameters known for {n_known}/{len(dataset.inputs)} of them"
                )
        else:
            dataset = None

    # ---- Convergence metric ----
    previous_chain_summary = None
    if master:
        from convergence.convergence import build_convergence_metric

        metric = build_convergence_metric(cfg.convergence.metric)
        if not run.is_new and run.start_iteration > 0:
            previous_chain_summary = metric.load_chain_summary(
                run.convergence_stats_dir, run.start_iteration - 1
            )
            print_master(
                f"Loaded previous chain summary from chain_summary_it_{run.start_iteration - 1}.npz"
            )
    else:
        metric = None

    final_iteration = run.final_iteration
    use_convergence = run.use_convergence

    # Opt-in (convergence.metric: tempered_batch_scatter): the ordinary loop converges on the
    # error of its networks at their tempered batches, and hands over to the boosts when the
    # run has any (convergence/convergence.py, docs/tempered_convergence.md).
    from convergence.convergence import TEMPERED_BATCH_SCATTER

    batch_criterion = cfg.convergence.metric == TEMPERED_BATCH_SCATTER
    # The iteration at which the boosts begin: acquisition.boost.start_iteration, or the
    # earlier one at which the ordinary loop of this run converged (RUN/boost/start.json).
    boost_start = None if cfg.acquisition.boost is None else cfg.acquisition.boost.start_iteration
    if batch_criterion and cfg.acquisition.boost is not None:
        if master:
            from dataset.boost import recorded_start

            earlier = recorded_start(run.run_dir / "boost")
            if earlier is not None and earlier < boost_start:
                boost_start = earlier
                print_master(f"The ordinary loop of this run converged at iteration {earlier}: its boosts began there")
        boost_start = bcast(boost_start)
    # Opt-in (acquisition.boost.boosts): a run of no given length ends after that many boosts.
    if use_convergence and cfg.acquisition.boost is not None and cfg.acquisition.boost.boosts is not None:
        final_iteration = min(final_iteration, boost_start + cfg.acquisition.boost.boosts)
    # Opt-in (acquisition.fast_slow): the tempered batches as clusters that share their slow
    # coordinates (dataset/fast_slow.py, docs/fast_slow.md).
    fast_slow = cfg.acquisition.fast_slow
    slow_index = outer_index = None
    if fast_slow is not None and master:
        slow_index = fast_slow_index(cfg, likelihood)
        outer_index = fast_slow_outer_index(cfg, likelihood, slow_index)
        print_master(
            f"acquisition.fast_slow: tempered batches of {cfg.acquisition.n_append} clusters of {fast_slow.group} points "
            f"({cfg.acquisition.n_append * fast_slow.group} true evaluations)"
            + (f", {cfg.acquisition.n_append_step} clusters more after every network (acquisition.n_append_step)"
               if cfg.acquisition.n_append_step else "")
            + ("" if outer_index is None else
               f"; a cluster is {fast_slow.outer.k} cosmologies that share "
               + ", ".join(likelihood.param_names[i] for i in outer_index)
               + f" (acquisition.fast_slow.outer), each with {fast_slow.k} points")
            + ("; a cluster shares " if outer_index is None else "; a cosmology shares ")
            + ", ".join(likelihood.param_names[i] for i in slow_index)
            + (f"; schedule {os.environ.get('CLIENT_MPI_SCHEDULE') or 'static'}: a cluster runs on one rank, "
               "its members one after the other" if get_size() > 1 else ""))
        if fast_slow.boost_k is not None and cfg.acquisition.boost is not None:
            boost_n = cfg.acquisition.boost.n
            print_master(
                f"acquisition.fast_slow.boost_k: a boost's {boost_n} points are {-(-boost_n // fast_slow.boost_group)} "
                f"posterior points, each the first of a cluster of {fast_slow.boost_group}"
                + ("" if fast_slow.boost_group == fast_slow.boost_k else
                   f" ({fast_slow.outer.boost_k} cosmologies at its outer coordinates, {fast_slow.boost_k} points at "
                   "each)"))
    # the same on every rank: a boost's points come in groups of this many (1: not clustered)
    boost_group = 1 if fast_slow is None else fast_slow.boost_group
    # training.members acts in the boost phase only (training/members.py, trains_members).
    from training.members import trains_members

    if cfg.training.members > 1:
        print_master(f"training.members: {cfg.training.members} trainings of every network trained on boost points "
                     "(after the boosts' start); the networks before are trained once")

    # Hoist loop-invariant values and master-only imports out of the iteration loop.
    if master:
        ndim = likelihood.ndim
        prior_bounds = np.asarray(list(likelihood.prior_bounds.values()), dtype=float)
        prior_lower = prior_bounds[:, 0]
        prior_upper = prior_bounds[:, 1]
        inverse_sampling_temperature = 1.0 / cfg.sampling.temperature

        import tensorflow as tf

        from dataset.acquisition import select_points
        from model.network import build_model, load_model, transfer_warm_start
        from sampling.base import build_sampler
        from training.losses import build_loss
        from training.training import keeps_last_weights, save_history, train_model

        def loss_for(values):
            """The training loss for a network trained on the targets `values`."""
            return build_loss(
                name=cfg.training.loss,
                sigma_level=cfg.training.sigma_level,
                chi2_dof=ndim,
                max_loglkl=float(np.max(values)),
                targets=values,
                ess_floor=cfg.training.msre_ess_floor,
            )

    # ---- Points for the idle ranks (acquisition.idle_points, docs/idle_points.md) ----
    # Which ranks get extras, once; without the setting none, and the loop is exactly as it was.
    idle_ranks = 0
    idle_extras = None      # the master's extras drawn beside this iteration's batch: (points, group, seconds, boost)
    idle_pending = None     # the master's boost whose report waits for its extras (complete_boost_report)
    if cfg.acquisition.idle_points is not None:
        from utils import idle_points

        idle_ranks = idle_points.setup(cfg.acquisition.idle_points.keep_cores)
        keep = idle_points.keep_cores(cfg.acquisition.idle_points.keep_cores)
        kept = "the ranks of rank 0's socket" if keep == "socket" else f"the first {keep} ranks of rank 0's node"
        after = cfg.acquisition.idle_points.after
        print_master(
            f"acquisition.idle_points: extras beside the boosts (none beside a tempered batch) for {idle_ranks} of "
            f"{get_size()} ranks, {kept} kept for its training"
            + (f"; none beside the first {after} boosts" if after else "")
            if idle_ranks else
            f"acquisition.idle_points: no rank to give extras to ({kept} are all there are, or there is no MPI): no "
            "extras are drawn")

    # ---- Main loop ----
    for iteration in range(run.start_iteration, final_iteration + 1):
        if iteration > final_iteration:  # the run was shortened at the hand-over to its boosts
            break
        print_master(f"\n--- Iteration {iteration}/{final_iteration} ---")
        members_on = trains_members(cfg.training.members, boost_start, iteration)
        tail = None   # training.target_tail: (best, D') of this iteration's training, when its targets were compressed
        if master:
            iteration_start_time = time.monotonic()
            model_path = run.trained_models_dir / f"model_it_{iteration}.keras"
            # Train for new/retrain runs, after acquisition updates, or if a continued run has no saved model.
            should_train = (
                run.is_new
                or run.retrain
                or iteration != run.start_iteration
                or not model_path.exists()
            )
            if should_train:
                if not model_path.exists() and not run.is_new:
                    print_master(
                        f"No saved model found for iteration {iteration}; retraining..."
                    )
                print_master(f"Training model on {len(dataset.inputs)} samples...")
            else:
                print_master(f"Loading existing model: {model_path}")

        # ---- Training ----
        if master and should_train:
            phases.begin(f"training_it_{iteration}")
            tf.keras.backend.clear_session()

            # Shuffle the training data to avoid biasing the validation set
            shuffle_indices = np.random.permutation(len(dataset.inputs))
            inputs, targets = (
                dataset.inputs[shuffle_indices],
                dataset.targets[shuffle_indices],
            )
            # training.members > 1 (training/members.py): the rows acquired since the previous
            # training, from which the selection set is held out below.
            newest = None
            member_results = None
            if members_on and not cfg.training.member_pilot:
                from training.members import newest_rows, previous_rows

                newest = newest_rows(len(dataset.inputs),
                                     previous_rows(run.run_dir, iteration))[shuffle_indices]

            # ---- Training domain ----
            # Opt-in (acquisition.boost.train_domain, training/domain.py): from the first
            # training after the boosts' start on, the network is trained only on the points
            # inside a fixed ellipsoid around those near the best, built at that first
            # training. The others stay in the training set's files and its other uses.
            if (cfg.acquisition.boost is not None
                    and cfg.acquisition.boost.train_domain is not None
                    and iteration > boost_start):
                from run.storage import atomic_path
                from training.domain import TrainDomain, saved_domain

                domain_edge = cfg.acquisition.boost.train_domain
                domain_path, train_domain = saved_domain(run.run_dir / "boost", iteration)
                built = train_domain is None
                if built:
                    try:
                        train_domain = TrainDomain.build(
                            dataset.inputs, dataset.targets,
                            depth=cfg.acquisition.target_temperature * ndim)
                    except ValueError as error:
                        print_master(f"No training domain this iteration: {error}; every point is trained on")
                    else:
                        domain_path = run.run_dir / "boost" / f"train_domain_it_{iteration}.npz"
                        with atomic_path(domain_path) as temporary:
                            train_domain.save(temporary, iteration=iteration)
                if train_domain is not None:
                    keep = train_domain.kept(inputs, domain_edge, domain_path.name)
                    inputs, targets = inputs[keep], targets[keep]
                    if newest is not None:
                        newest = newest[keep]
                    print_master(
                        f"Training domain ({domain_path.name}"
                        + (", built from this training set" if built else "") + "): "
                        f"{int(keep.sum())} of {len(keep)} points inside {domain_edge:g} times the "
                        f"farthest of the {train_domain.rows} within {train_domain.depth:g} of the "
                        f"best; log L {float(targets.min()):.1f} to {float(targets.max()):.2f}. "
                        f"The other {int((~keep).sum())} are not trained on"
                    )

            # ---- Members' selection set (training.members) ----
            # A share of the newest rows, held out from every member's training this time: unseen
            # by all of them, the warm-started one included. Drawn with its own generator.
            selection = None
            if newest is not None:
                from training.members import member_seed, selection_rows

                held = selection_rows(newest, cfg.training.selection_share,
                                      np.random.default_rng(member_seed(cfg.seed, iteration, 0)))
                if held.any():
                    selection = (inputs[held], targets[held])
                    inputs, targets = inputs[~held], targets[~held]
                    print_master(
                        f"Members: {cfg.training.members} trainings of this network; {int(held.sum())} of the "
                        f"{int(newest.sum())} points acquired since the previous training held out to choose "
                        f"between them (training.selection_share {cfg.training.selection_share:g})")
                else:
                    print_master("Members: no point acquired since the previous training, so nothing to choose "
                                 "on; this network is trained once")

            # ---- Far tail of the targets (training.target_tail) ----
            # By default (1000; null: the targets as they are): depths beyond D' below the best compressed in the
            # arrays this training, its members and the audit's fine-tunes see (training/target_tail.py). The dataset
            # keeps true values. In the boost phase too, unless training.target_tail_boosts is false.
            tail = None
            in_boost_phase = boost_start is not None and iteration > boost_start
            if (cfg.training.target_tail is not None
                    and (cfg.training.target_tail_boosts or not in_boost_phase)):
                from training.target_tail import compress, tail_scale

                tail = (float(np.max(targets)),
                        tail_scale(cfg.training.target_tail, cfg.acquisition.target_temperature, ndim))
                spread = float(np.std(targets))
                n_far = int(np.count_nonzero(tail[0] - np.asarray(targets, float) > tail[1]))
                targets = compress(targets, *tail)    # the identity, value for value, when n_far is 0
                if selection is not None:     # the members' selection set is compared with their compressed output
                    selection = (selection[0], compress(selection[1], *tail))
                if n_far:
                    print_master(f"Far tail of the targets (training.target_tail {cfg.training.target_tail:g}"
                                 + ("; boost phase" if in_boost_phase else "")
                                 + f"): the {n_far} depths beyond {tail[1]:.0f} below the best compressed; target "
                                 f"spread {spread:.3g} -> {float(np.std(targets)):.3g}")

            # ---- Background ----
            # Opt-in (acquisition.boost.background): once the training set holds boost
            # points the network is a fixed quadratic plus a network for the difference.
            # The quadratic is the previous model's when it has one; otherwise it is fitted
            # here, and this one training starts from random weights.
            background = None
            cold_start = False
            # Loaded once, by whichever of the background and the warm start needs it first. When
            # the previous network is the members' average (training.member_combine), its kept member.
            from training.members import warm_source

            previous_model_path = warm_source(run.trained_models_dir, iteration - 1)
            previous_model = None
            if (cfg.acquisition.boost is not None
                    and cfg.acquisition.boost.background == "quadratic"
                    and iteration > boost_start):
                from model.network import fit_background, model_background

                if previous_model_path.exists():
                    previous_model = load_model(previous_model_path)
                    background = model_background(previous_model)
                if background is None and cfg.acquisition.boost.background_fit == "least_squares":
                    from model.network import fit_background_least_squares

                    try:
                        background = fit_background_least_squares(
                            inputs, targets, temperature=cfg.acquisition.target_temperature,
                            window=cfg.acquisition.boost.background_window)
                    except ValueError as error:
                        print_master(f"No quadratic background this iteration: {error}")
                    else:
                        cold_start = True
                        print_master(
                            f"Quadratic background fitted by least squares to the "
                            f"{background['rows']} training points within "
                            f"{background['depth']:.0f} log-units of the best (fit rms "
                            f"{background['resid']:.3g}, {background['flipped']} curvatures "
                            f"flipped); it stays fixed from here on, and this training starts "
                            f"from random weights"
                        )
                elif background is None:
                    try:
                        background = fit_background(
                            inputs, targets,
                            depth=cfg.acquisition.target_temperature * ndim)
                    except ValueError as error:
                        print_master(f"No quadratic background this iteration: {error}")
                    else:
                        cold_start = True
                        print_master(
                            f"Quadratic background fitted to the {background['rows']} "
                            f"training points within "
                            f"{cfg.acquisition.target_temperature * ndim:g} log-units of "
                            f"the best (scale kappa = {background['kappa']:.3f}); it stays "
                            f"fixed from here on, and this training starts from random "
                            f"weights"
                        )

            model = build_model(
                inputs=inputs,
                targets=targets,
                n_layers=cfg.model.n_layers,
                n_neurons=cfg.model.n_neurons,
                activation=cfg.model.activation,
                **({} if background is None else {"background": background}),
            )

            # ---- Warm start ----
            # Keep newly adapted scalers and compensate the first/last Dense layers
            # so the warm start preserves raw predictions before fine-tuning.
            keep_last = False
            warm_started = False
            if cfg.training.warm_start and iteration > 0 and not cold_start:
                if previous_model_path.exists():
                    if previous_model is None:
                        previous_model = load_model(previous_model_path)
                    try:
                        transfer_warm_start(previous_model, model)
                    except ValueError as error:
                        print_master(f"Warm start SKIPPED: {error}; using random initialisation")
                    else:
                        warm_started = True
                        keep_last = keeps_last_weights(True, boost_start is not None and iteration > boost_start)
                        print_master(
                            f"Warm start: inherited {len(model.trainable_weights)} weight "
                            f"tensors from iteration {iteration - 1} "
                            f"(scalers re-adapted)"
                            + ("; the last weights are kept (boost phase)" if keep_last else "")
                        )
                else:
                    print_master(
                        f"Warm start: no model at {previous_model_path.name}, "
                        "training from a random initialisation"
                    )
            previous_model = None
            # training.weight_decay: the boost phase's warm-started trainings only (config/config.py).
            rank0_decay = (cfg.training.weight_decay
                           if warm_started and boost_start is not None and iteration > boost_start else 0.0)
            if rank0_decay:
                print_master(f"Weight decay {rank0_decay:g} (training.weight_decay; warm-started training of the boost phase)")
            if not warm_started and keeps_last_weights(False, boost_start is not None and iteration > boost_start,
                                                       cfg.training.random_start_weights):
                keep_last = True
                print_master("Random start: the last weights are kept (boost phase, training.random_start_weights: last)")
            loss = loss_for(targets)
            # The first training with points from `client.py augment` runs a longer
            # schedule: a warm start assumes a training set that changed little.
            from dataset.augment import mark_trained, pending_augmentations

            fresh_augmentations = pending_augmentations(run.run_dir, dataset.inputs)
            schedule_factor = cfg.training.augment_schedule_factor if fresh_augmentations else 1.0
            if schedule_factor != 1.0:
                print_master(
                    f"First training with the points of "
                    f"{', '.join(path.name for path in fresh_augmentations)}: lr_patience, "
                    f"lr_grace and patience x{schedule_factor:g} "
                    f"(training.augment_schedule_factor)"
                )
            training_start_time = time.monotonic()
            schedule = dict(
                learning_rate=cfg.training.learning_rate,
                n_epochs=cfg.training.n_epochs,
                batch_size=cfg.training.batch_size,
                validation_split=cfg.training.validation_split,
                patience=int(round(cfg.training.patience * schedule_factor)),
                lr_schedule=cfg.training.lr_schedule,
                lr_factor=cfg.training.lr_factor,
                lr_patience=int(round(cfg.training.lr_patience * schedule_factor)),
                lr_min=cfg.training.lr_min,
                lr_grace=int(round(cfg.training.lr_grace * schedule_factor)),
            )
            member_tasks = []
            if selection is not None or (members_on and cfg.training.member_pilot):
                from training.members import dispatch as dispatch_members
                from training.members import member_ranks, member_seed, oversubscription

                ranks = member_ranks(get_size(), cfg.training.members)
                members_dir = run.trained_models_dir / "members"
                members_dir.mkdir(parents=True, exist_ok=True)

                threads = cfg.training.member_threads or int(os.environ.get("TF_NUM_INTRAOP_THREADS") or 4)
                # training.member_settings: each member's own settings (docs/members.md, "Members
                # with different settings"); without the key every member has the run's.
                from training.members import (member_schedule, member_settings_for, member_weight_decay, scale_rows,
                                              settings_label)

                member_lines = []
                for k in range(1, cfg.training.members):
                    own = member_settings_for(cfg.training.member_settings, k)
                    warm_member = own.get("start") == "warm" and warm_started
                    member_tasks.append(dict(
                        member=k, seed=member_seed(cfg.seed, iteration, k), threads=threads,
                        device=cfg.training.member_device, inputs=inputs, targets=targets,
                        selection_inputs=None if selection is None else selection[0],
                        selection_targets=None if selection is None else selection[1], background=background,
                        model=dict(n_layers=cfg.model.n_layers, n_neurons=cfg.model.n_neurons,
                                   activation=cfg.model.activation),
                        loss=dict(name=cfg.training.loss, sigma_level=cfg.training.sigma_level,
                                  chi2_dof=ndim, ess_floor=cfg.training.msre_ess_floor),
                        schedule=member_schedule(
                            schedule, {key: value for key, value in own.items() if key != "weight_decay"},
                            member_weight_decay(own, cfg.training.weight_decay, warm_member),
                            None if warm_member else cfg.training.member_epochs_limit, schedule_factor),
                        restore_best=not (warm_member or keeps_last_weights(
                            False, True, own.get("random_start_weights", cfg.training.random_start_weights))),
                        settings=own,
                        scale_rows=scale_rows(own.get("input_scale"), dataset.inputs, prior_lower, prior_upper),
                        warm_path=str(previous_model_path) if warm_member else None,
                        model_path=str(members_dir / f"model_it_{iteration}_member{k}.keras"),
                        history_path=str(run.training_history_dir / f"history_it_{iteration}_member{k}.csv"),
                        rank=ranks[k - 1] if k - 1 < len(ranks) else 0))
                    if cfg.training.member_settings:
                        member_lines.append(
                            f"member {k}: {settings_label(own)}"
                            + (" (no warm start this network: from random weights)"
                               if own.get("start") == "warm" and not warm_member else "")
                            + (f", at most {member_tasks[-1]['schedule']['n_epochs']} epochs"
                               if not warm_member and cfg.training.member_epochs_limit is not None else ""))
                if get_size() > 1:
                    from utils.mpi_utils import _get_communicator

                    dispatch_members(_get_communicator(), {t["rank"]: t for t in member_tasks if t["rank"]})
                print_master(
                    f"   members 1-{cfg.training.members - 1} from random weights"
                    + (f" on ranks {', '.join(str(r) for r in ranks)}" if ranks else "")
                    + (f", {sum(1 for t in member_tasks if not t['rank'])} after this one on rank 0"
                       if any(not t["rank"] for t in member_tasks) else "")
                    + f", {threads} TensorFlow threads each, training.member_device {cfg.training.member_device}")
                if member_lines:
                    print_master("   training.member_settings: " + "; ".join(member_lines))
                # Members on GPUs (rank 0 has one and member_device is not cpu) do not take a core
                # each: only members left over for rank 0 are worth a warning then.
                from utils import devices

                on_gpus = cfg.training.member_device != "cpu" and str(devices.DEVICE).startswith("GPU")
                warning = oversubscription(get_size(), cfg.training.members, threads,
                                           int(os.environ.get("TF_NUM_INTRAOP_THREADS") or threads),
                                           10 ** 9 if on_gpus else (os.cpu_count() or 1))
                if warning:
                    print_master(warning)
            elif members_on and get_size() > 1:
                from training.members import dispatch as dispatch_members
                from utils.mpi_utils import _get_communicator

                dispatch_members(_get_communicator(), {})
            history, training_metrics = train_model(
                model=model,
                inputs=inputs,
                targets=targets,
                loss=loss,
                learning_rate=cfg.training.learning_rate,
                n_epochs=cfg.training.n_epochs,
                batch_size=cfg.training.batch_size,
                validation_split=cfg.training.validation_split,
                patience=int(round(cfg.training.patience * schedule_factor)),
                lr_schedule=cfg.training.lr_schedule,
                lr_factor=cfg.training.lr_factor,
                lr_patience=int(round(cfg.training.lr_patience * schedule_factor)),
                lr_min=cfg.training.lr_min,
                lr_grace=int(round(cfg.training.lr_grace * schedule_factor)),
                # training.weight_decay acts on the boost phase's warm-started trainings only.
                weight_decay=rank0_decay,
                # A warm-started network's validation loss is an in-sample one at first: the
                # split is drawn afresh from a set it was mostly trained on, so its lowest
                # validation loss comes before it has learnt the new points. In the boost
                # phase the last weights are kept. Measured on the 49-parameter, SINU and
                # HiLLiK runs (15 October 2026): where the best epoch was one of the first
                # few, the last weights had 0.48 to 0.86 of the error at true values.
                restore_best=not keep_last,
            )
            if selection is not None:
                from training.members import keep_member

                model, history, training_metrics = keep_member(
                    cfg, run, iteration, model, history, training_metrics, loss, selection, member_tasks,
                    warm=warm_started)
            elif member_tasks:
                from training.members import gather as gather_members

                # Chosen by the pilot, after the region: rank 0's network stands in until then.
                member_results = gather_members(cfg, run, iteration, model, history, training_metrics, loss,
                                                None, member_tasks, warm=warm_started)
            training_time = time.monotonic() - training_start_time
            print_master(f"Finished training in {training_time:.2f}s")
            save_model(model, model_path)
            mark_trained(fresh_augmentations, iteration, training_metrics["epoch"], schedule_factor)
            save_history(
                history.history,
                run.training_history_dir / f"history_it_{iteration}.csv",
            )
            metrics_tracker.add_training_metrics(
                iteration=iteration,
                epoch=training_metrics["epoch"],
                loss=training_metrics["loss"],
                val_loss=training_metrics["val_loss"],
                training_time=training_time,
            )
            metrics_tracker.save_all_metrics()

        # ---- Members on the other ranks (training.members) ----
        # A worker waits here, asleep, for rank 0's message: a member to train or nothing.
        if members_on and get_size() > 1:
            from training.members import dispatch as dispatch_members
            from training.members import serve as serve_member
            from utils.mpi_utils import _get_communicator

            if not master:
                serve_member(_get_communicator())
            elif not should_train:
                dispatch_members(_get_communicator(), {})

        # ---- Region of the boosts ----
        # Opt-in (acquisition.boost.region, sampling/region.py): from the second boost on,
        # the audit's searches, this iteration's chain and the boost's own sampling see the
        # network only inside the region that the earlier boosts' posterior points reach.
        region = None
        if (master and cfg.acquisition.boost is not None
                and cfg.acquisition.boost.region is not None
                and iteration > boost_start):
            from run.storage import atomic_path
            from sampling.region import Region, boost_region

            region_path = run.run_dir / "boost" / f"region_it_{iteration}.npz"
            saved_region = not should_train and region_path.exists()
            if saved_region:
                # The saved network is seen in the region it was audited and sampled in. Built
                # again here, from a training set that now holds its own audit's points, the
                # region could differ, and the file is a committed one.
                region, region_info = Region.load(region_path), dict(dropped=0)
            else:
                region, region_info = boost_region(
                    run.run_dir / "boost", likelihood.param_names, prior_lower, prior_upper,
                    cfg.acquisition.boost.region, before=iteration,
                    best=float(np.max(dataset.targets)),
                    depth=0.5 * cfg.acquisition.target_temperature * ndim,
                    quantile=cfg.acquisition.boost.region_quantile,
                )
            left_out = region_info.get("left_out") or []
            aside = (f"{len(left_out)} cloud(s) of {' + '.join(str(n) for n in left_out)} verified boost point(s) left out "
                     "(a single point, or too few while no cloud is well sampled, gives no shape)") if left_out else ""
            if region is None:
                print_master("Region: " + (aside + "; no region yet" if aside else "no verified boost points yet")
                             + "; the network is used over the whole box")
            else:
                if not saved_region:
                    with atomic_path(region_path) as temporary:
                        region.save(temporary, iteration=iteration, **region_info)
                print_master(
                    (f"Region of the saved network ({region_path.name}): " if saved_region else "Region: ") +
                    f"{' + '.join(str(n) for n in region.rows)} verified boost points "
                    f"in {len(region)} mode(s), farthest at "
                    f"{', '.join(f'{r:.2f}' for r in region.reach)} sigma of its cloud"
                    + (f" (the {region_info['quantile']:g} quantile of its points' distances)"
                       if region_info.get("quantile") is not None else "")
                    + f"; edge at {region.inflate:g} times that"
                    + (f"; {region_info['dropped']} boost points left out (true value not "
                       f"finite or too low)" if region_info["dropped"] else "")
                    + (f"; {region_info['small_clouds']} sparse cloud(s) with the shape of a well-sampled one"
                       if region_info.get("small_clouds") else "")
                    + ("; " + aside if aside else "")
                )
                if cfg.acquisition.boost.train_domain is not None:
                    # The network is trained inside the domain and used inside the region:
                    # where the region reaches beyond the domain it is used without data.
                    from training.domain import region_coverage_message, region_outside, saved_domain

                    _, domain = saved_domain(run.run_dir / "boost", iteration)
                    if domain is not None:
                        coverage = region_outside(domain, cfg.acquisition.boost.train_domain, region,
                                                  np.random.default_rng(iteration), diagnostics=True)
                        print_master("   " + region_coverage_message(coverage))

        # ---- Members' pilot (training.member_pilot) ----
        # Every member's own posterior points, evaluated once with the true likelihood on all
        # ranks; the member with the smallest error over them is kept (training/members.py).
        if members_on and cfg.training.member_pilot:
            from training.members import dispatch_pilot, serve_pilot
            from utils.mpi_utils import _get_communicator

            if getattr(likelihood, "_client_calls", None) is not None:
                likelihood._client_calls.stage = f"members/it{iteration}"
            if master and should_train and member_results:
                from training.members import kept_network, run_pilot

                kept, pilot_record, pilot_inputs, pilot_targets, pilot_derived = run_pilot(
                    cfg, run, iteration, member_results,
                    None if region is None else run.run_dir / "boost" / f"region_it_{iteration}.npz",
                    dataset.inputs, dataset.targets, list(likelihood.param_names),
                    evaluate=lambda points: evaluate_true(likelihood, points), warm=warm_started,
                    derived_names=likelihood.derived_names, ignore=getattr(likelihood, "refused_value", None))
                valid = np.isfinite(pilot_targets)          # as the acquisition adds its points
                pilot_inputs, pilot_targets, pilot_derived = (pilot_inputs[valid], pilot_targets[valid],
                                                              pilot_derived[valid])
                if len(pilot_targets):
                    dataset.add_data(inputs=pilot_inputs, targets=pilot_targets, derived=pilot_derived)
                    print_master(f"   {len(pilot_targets)} pilot points added: {len(dataset.inputs)} training samples")
                if kept != 0:
                    model, history, training_metrics = kept_network(member_results, kept, model, history,
                                                                    training_metrics)
                    save_model(model, model_path)
                    save_history(history.history, run.training_history_dir / f"history_it_{iteration}.csv")
                    metrics_tracker.add_training_metrics(
                        iteration=iteration, epoch=training_metrics["epoch"], loss=training_metrics["loss"],
                        val_loss=training_metrics["val_loss"], training_time=training_time)
                    metrics_tracker.save_all_metrics()
                # training.member_combine: weighted. Network N becomes the members' average (one
                # flat graph) when the pilot found it better than the kept member by more than
                # member_combine_margin; its history and metrics stay the kept member's, from
                # which the next training starts (warm_source). With member_combine_sampled: kept
                # the average is saved only, and the loop goes on sampling the kept member
                # (`model` stays it; a continued run loads it by sampled_source).
                from training.members import averaged, ensemble_model, sampled_member

                weights = averaged(pilot_record)
                if weights is not None:
                    paths = {r["member"]: r["model_path"] for r in member_results}
                    average = ensemble_model(paths, weights)
                    save_model(average, model_path)
                    if sampled_member(pilot_record) is None:
                        model = average
            elif master:
                if get_size() > 1:
                    dispatch_pilot(_get_communicator(), {}, evaluate=False)
            elif get_size() > 1:
                serve_pilot(_get_communicator(), evaluate=lambda: evaluate_true(likelihood, None))

        # The acquisition chain of this iteration's network, as a function: the sampling step
        # runs it, and before that the audit's chain search does (acquisition.audit.chain).
        audit_chain = {}
        audit_cooled = None  # the audit's cooled walkers, when its chain is the sampling step's

        def run_chain(target):
            def tempered_logpost_fn(positions):
                return target.logpost(positions) * inverse_sampling_temperature

            sampler = build_sampler(
                name=cfg.sampling.sampler,
                n_walkers=cfg.sampling.n_walkers,
                ndim=ndim,
                log_prob_fn=tempered_logpost_fn,
            )
            if region is None:
                initial_positions = np.random.uniform(
                    low=prior_lower,
                    high=prior_upper,
                    size=(cfg.sampling.n_walkers, ndim),
                )
            else:
                # Uniform over the box would start every walker on the region's wall.
                initial_positions = region.start(cfg.sampling.n_walkers, np.random.default_rng(
                    None if cfg.seed is None else cfg.seed + 15485863 * (iteration + 1)))
            sampling_start_time = time.monotonic()
            sampler.run(
                n_steps=cfg.sampling.n_steps,
                initial_positions=initial_positions,
                burn_in=cfg.sampling.burn_in,
                chunk_size=cfg.sampling.chunk_size,
                thin=cfg.sampling.thin,
            )
            return sampler, time.monotonic() - sampling_start_time

        # ---- Audit of the network's optima ----
        # Opt-in. Before the chain, which starts its walkers uniformly over the box and
        # would otherwise be the one to find a false optimum, at the price of a batch.
        if cfg.acquisition.audit is not None:
            likelihood._client_calls.stage = f"audit/it{iteration}"
            run_audit = bool(
                master and should_train
                and iteration >= cfg.acquisition.audit.start_iteration
            )
            # Opt-in (acquisition.audit.chain), in a boost iteration: a round of the audit whose
            # own climbs flag nothing runs this network's chain, cools its walkers and looks
            # where they climb to, as the boost's mode search will. A maximum that only the
            # chain reaches is then evaluated here, at a few points, and not by a third of
            # the boost (docs/audit_optima.md, "The chain search").
            chain_search = {}
            if (run_audit and cfg.acquisition.audit.chain and cfg.acquisition.boost is not None
                    and boost_start is not None and iteration >= boost_start):
                def chain_summits(audited):
                    from sampling.modes import cooled_peaks
                    from training.audit import weights_digest

                    if audit_chain:
                        audit_chain.pop("sampler").reset()
                        audit_chain.clear()
                    target = SurrogateLikelihood(
                        model=audited, metadata=surrogate_metadata,
                        **({} if region is None else {"region": region}))
                    chain_sampler, seconds = run_chain(target)
                    audit_chain.update(sampler=chain_sampler, seconds=seconds, weights=weights_digest(audited))
                    walkers = chain_sampler.chain()
                    # With the boost's own arguments and seed (draw_boost_points): when the chain is
                    # the sampling step's, these cooled walkers are the boost's too.
                    audit_chain["cooled"] = cooled_peaks(
                        target.loglkl, prior_lower, prior_upper, walkers[-max(1, len(walkers) // 10):],
                        cfg.sampling.temperature, walkers=cfg.acquisition.boost.walkers,
                        cool_steps=cfg.acquisition.boost.cool_steps,
                        seed=None if cfg.seed is None else cfg.seed + 104729 * (iteration + 1),
                        whiten_climb=cfg.acquisition.boost.climb == "whitened")
                    return audit_chain["cooled"]

                chain_search = dict(peaks=chain_summits, cloud=True)
            # Opt-in (acquisition.audit.search_ranks): the climbs of the audit's searches shared
            # among the ranks, which wait in the audit's collective (training/audit_search.py).
            rank_search = None
            if master and run_audit and cfg.acquisition.audit.search_ranks and get_size() > 1:
                from training.audit_search import RankSearch
                from training.members import member_ranks
                from utils.mpi_utils import _get_communicator

                # A rank that trains members keeps the TensorFlow set-up of its trainings (its
                # device and threads cannot change once TensorFlow runs); every other rank
                # climbs on the CPU at one thread.
                member_set_up = dict(
                    device=cfg.training.member_device,
                    threads=cfg.training.member_threads or int(os.environ.get("TF_NUM_INTRAOP_THREADS") or 4))
                of_members = (set(member_ranks(get_size(), cfg.training.members))
                              if cfg.training.members > 1 and cfg.acquisition.boost is not None else set())
                rank_search = RankSearch(
                    _get_communicator(), run.run_dir / "audit" / f"search_model_it_{iteration}.keras",
                    announce=lambda: bcast_idle({"audit_search": True}),
                    limit=cfg.acquisition.audit.search_ranks,
                    region_path=None if region is None else region_path,
                    worker=lambda rank: member_set_up if rank in of_members else dict(device="cpu", threads=1),
                    log=print_master)
            # The audited network's weights before the audit: with member_combine_sampled: kept an
            # audit that only adds points leaves the members' average as network N (below).
            audit_digest = None
            if run_audit:
                from training.audit import weights_digest

                audit_digest = weights_digest(model)
            try:
                audited = audit_network(
                    cfg, likelihood, master, run_audit=run_audit,
                    evaluation_journal=run.run_dir / "audit" / f"audit_evaluations_it_{iteration}.jsonl",
                    **(dict(
                        model=model, inputs=inputs, targets=targets,
                        penalty_source=(run.run_dir / "audit", iteration, likelihood.param_names),
                        validation_split=cfg.training.validation_split,
                        lower=prior_lower, upper=prior_upper,
                        build_loss=loss_for,
                        batch_size=cfg.training.batch_size,
                        n_append=cfg.acquisition.n_append,
                        seed=None if cfg.seed is None else cfg.seed + 7919 * (iteration + 1),
                        **({} if region is None else {"project": region.project_unit}),
                        **chain_search,
                        **({} if rank_search is None else {"ascend": rank_search}),
                    ) if run_audit else {}),
                )
            finally:
                if rank_search is not None:
                    rank_search.close()
            if audited is not None:
                audit_inputs, audit_targets, audit_derived, audit_report = audited
                if rank_search is not None:
                    audit_report["search_ranks"] = rank_search.most()
                audit_dir = run.run_dir / "audit"
                audit_dir.mkdir(exist_ok=True)
                if len(audit_targets):
                    dataset.add_data(inputs=audit_inputs, targets=audit_targets,
                                     derived=audit_derived)
                    print_master(
                        f"   {len(audit_targets)} audit points added: "
                        f"{len(dataset.inputs)} training samples"
                    )
                if len(audit_targets) or audit_report["penalized"] or audit_report["penalties_reapplied"]:
                    # training.member_combine with member_combine_sampled: kept. The audit worked on
                    # the kept member (the network the loop samples), and network N is the members'
                    # average. Only an audit that changed the member's weights (a fine-tune, or a
                    # penalty trained in) makes that member network N, saved over the average, with
                    # a record that says so. The points of an audit that changed nothing (its
                    # posterior pilot adds some at every network) go to the next training, and the
                    # average stays network N.
                    from training.audit import weights_digest
                    from training.members import audit_replaced, network_is_average

                    if (network_is_average(run.trained_models_dir, iteration)
                            and weights_digest(model) == audit_digest):
                        print_master(f"   the audit added points but did not change network {iteration}'s kept "
                                     f"member: network {iteration} stays the members' average")
                    else:
                        save_model(model, model_path)
                        if audit_replaced(run.trained_models_dir, iteration):
                            print_master(f"   the audit fine-tuned network {iteration}'s kept member: network "
                                         f"{iteration} is that member, not the members' average")
                from training.audit import save_audit

                save_audit(audit_dir, iteration, likelihood.param_names,
                           audit_inputs, audit_targets, audit_report,
                           derived_names=likelihood.derived_names, derived=audit_derived)

        # ---- Derived-parameter emulator ----
        # Right after the log-likelihood network, so that a likelihood on derived
        # parameters can use it in this iteration's sampling. Its split draws from its
        # own generator, so the acquisition draws match a run without it.
        if master and derived_metadata is not None and cfg.derived is not None:
            from derived.emulator import model_path as derived_model_path
            from derived.emulator import train_and_save as train_derived

            if should_train or not derived_model_path(run.derived_data_dir, iteration).exists():
                if np.isfinite(dataset.derived).any():
                    train_derived(
                        dataset.inputs, dataset.derived, dataset.targets,
                        likelihood.param_names, derived_metadata, cfg.derived,
                        run.derived_data_dir, iteration,
                        rng=np.random.default_rng(
                            None if cfg.seed is None else cfg.seed + iteration
                        ),
                        log=print_master,
                    )
                else:
                    print_master(
                        "No training point has derived values yet; "
                        "derived-parameter emulator not trained"
                    )

        if master and should_train:
            artifacts = [model_path, run.training_history_dir / f"history_it_{iteration}.csv",
                         run.run_dir / "boost" / f"region_it_{iteration}.npz",
                         run.run_dir / "boost" / f"train_domain_it_{iteration}.npz"]
            artifacts += list((run.run_dir / "audit").glob(f"*_it_{iteration}.csv"))
            artifacts += list((run.run_dir / "audit").glob(f"audit_it_{iteration}.json"))
            artifacts += sorted((run.trained_models_dir / "members").glob(f"model_it_{iteration}_member*.keras"))
            artifacts += sorted((run.trained_models_dir / "members").glob(f"members_it_{iteration}.json"))
            artifacts += sorted((run.trained_models_dir / "members").glob(f"pilot_it_{iteration}.csv"))
            artifacts += sorted(run.training_history_dir.glob(f"history_it_{iteration}_member*.csv"))
            phases.complete(f"training_it_{iteration}", artifacts)

        # ---- Surrogate ----
        if master:
            # Reuse the freshly trained model in memory; only load from disk for already-trained iterations.
            # The network sampled is network N, or its kept member where network N is an average
            # saved only (training.member_combine_sampled: kept).
            from training.members import sampled_source

            sampled_path = sampled_source(run.trained_models_dir, iteration)
            if not should_train:
                tf.keras.backend.clear_session()
                model = load_model(sampled_path)
            if sampled_path != model_path:
                print_master(f"The loop samples {sampled_path.name}, network {iteration}'s kept member "
                             f"(training.member_combine_sampled: kept); network {iteration} itself, "
                             f"{model_path.name}, is the members' average")
            surrogate = SurrogateLikelihood(
                model=model,
                metadata=surrogate_metadata,
                **({} if region is None else {"region": region}),
            )

            # ---- Sampling ----
            if audit_chain:
                from training.audit import weights_digest

                if audit_chain["weights"] == weights_digest(model):
                    # acquisition.audit.chain: the audit's last look ran the chain of this very
                    # network (nothing was flagged, or what was changed nothing after it)
                    sampler, sampling_elapsed_time = audit_chain["sampler"], audit_chain["seconds"]
                    audit_cooled = audit_chain.get("cooled")
                    print_master("Sampling: the chain of the audit's last look is this network's; it is not run again")
                else:
                    audit_chain["sampler"].reset()
                    sampler, sampling_elapsed_time = run_chain(surrogate)
                audit_chain = {}
            else:
                sampler, sampling_elapsed_time = run_chain(surrogate)

            # chain() and log_prob() are numpy views of the sampler's own buffer, so
            # they cost nothing here; the sampler must therefore not be reset until
            # acquisition has finished with them.
            chain = sampler.chain()
            logposts = sampler.log_prob()

            acceptance = sampler.acceptance_fraction().numpy()
            steps_run = sampler.n_steps_run
            max_tau = sampler.max_tau

            mean_acceptance = float(np.mean(acceptance))
            tau_note = f", max(tau): {max_tau:.1f}"
            print_master(
                f"Finished sampling in {sampling_elapsed_time:.2f}s "
                f"({steps_run} steps, acceptance rate: {mean_acceptance:.2g}{tau_note})"
            )

            metrics_tracker.add_sampling_metrics(
                iteration=iteration,
                steps_per_walker=steps_run,
                acceptance_rate=mean_acceptance,
                sampling_time=sampling_elapsed_time,
            )
            metrics_tracker.save_all_metrics()

        # ---- Convergence check ----
        converged = False
        handover = False  # tempered_batch_scatter: the ordinary loop has converged, the boosts begin
        if master:
            chain_summary = metric.summarize(chain)
            metric.save_chain_summary(
                convergence_stats_dir=run.convergence_stats_dir,
                iteration=iteration,
                chain_summary=chain_summary,
            )
            if previous_chain_summary is None:
                print_master(
                    "No previous chain summary available, skipping convergence check"
                )
            else:
                metric_value = metric.compute_from_summaries(
                    current_chain_summary=chain_summary,
                    previous_chain_summary=previous_chain_summary,
                )
                if batch_criterion:
                    print_master(f"{metric.name}: {metric_value:.3g} (not this run's criterion)")
                else:
                    # As for the batch criterion below: once the boosts have begun nothing stops
                    # the run but the number of iterations asked for. The drift is still recorded.
                    in_boosts = boost_start is not None and iteration >= boost_start
                    print_master(
                        f"{metric.name}: {metric_value:.3g} "
                        + ("(the boosts have begun: not a criterion)" if in_boosts
                           else f"(threshold: {cfg.convergence.threshold:.3g})")
                    )
                    converged = metric_value < cfg.convergence.threshold and not in_boosts
                    metrics_tracker.add_convergence_metrics(
                        iteration=iteration,
                        metric_value=metric_value,
                        converged=converged,
                        metric_name=metric.name,
                    )
                    metrics_tracker.save_all_metrics()
                    if use_convergence and converged:
                        print_master("Convergence criterion met, stopping...")
            previous_chain_summary = chain_summary
            # The criterion on true evaluations belongs to the ordinary loop alone: once the
            # boosts have begun, every boost reports its own error and the user decides.
            if batch_criterion and not (boost_start is not None and iteration >= boost_start):
                converged, handover, verdict = tempered_convergence(
                    cfg, metrics_tracker, iteration, use_convergence,
                    boosts_follow=boost_start is not None,
                )

        # Broadcast the stopping decision so all ranks leave the loop together.
        # The workers have been idle through training, sampling and the convergence
        # check, so this is one of the two long waits per iteration: bcast_idle
        # parks them on a sleep-poll instead of spinning against rank 0's training.
        if use_convergence:
            if batch_criterion:
                converged, handover = bcast_idle((converged, handover))
            else:
                converged = bcast_idle(converged)
            if handover:
                # The boosts begin with this network, on every rank; with
                # acquisition.boost.boosts the run ends after that many.
                boost_start = iteration
                if cfg.acquisition.boost.boosts is not None:
                    final_iteration = min(final_iteration, iteration + cfg.acquisition.boost.boosts)
                if master:
                    from dataset.boost import record_start

                    record_start(run.run_dir / "boost", iteration, cfg.acquisition.boost.start_iteration,
                                 verdict, cfg.sampling.temperature, cfg.convergence.threshold)
                    print_master(
                        f"The ordinary loop has converged: the boosts begin with this network "
                        f"(acquisition.boost.start_iteration: {cfg.acquisition.boost.start_iteration}); "
                        + (f"the run ends after {cfg.acquisition.boost.boosts} boosts, with network {final_iteration}"
                           if cfg.acquisition.boost.boosts is not None else f"the run goes on to network {final_iteration}")
                    )
            if converged:
                if master:
                    iteration_elapsed_time = time.monotonic() - iteration_start_time
                    metrics_tracker.add_iteration_metrics(
                        iteration=iteration,
                        iteration_time=iteration_elapsed_time,
                    )
                    metrics_tracker.save_all_metrics()
                break

        # ---- Acquisition ----
        if iteration < final_iteration:
            # Opt-in (acquisition.boost): from its start_iteration on, the new points are
            # posterior samples of the network, the same number from every mode, in place
            # of the tempered batch (dataset/boost.py). A network without a mode to draw
            # them from gets an ordinary iteration instead (draw_boost_points).
            boost_config = cfg.acquisition.boost
            boosting = boost_config is not None and iteration >= boost_start
            # acquisition.idle_points (docs/idle_points.md), every rank: collect the extras evaluated since the last
            # batch, before this one is drawn. Those of this acquisition's kind, in whole clusters, up to `share` of
            # it, join the training set now and take the place of as many of its own points, so that its density
            # filter places the fresh ones around them. Those of the boost before complete its report.
            idle_counted = 0              # points of this batch that extras take the place of
            idle_record = None            # the master's record of the collection (record_idle_points)
            idle_added = 0
            idle_inputs, idle_targets = np.empty((0, likelihood.ndim), np.float32), np.empty(0)
            if idle_ranks:
                collected = idle_points.collect()
                if master:
                    if idle_pending is not None and collected[2]["boost"]:
                        report = complete_boost_report(idle_pending, collected, likelihood, run.run_dir / "boost",
                                                       getattr(likelihood, "refused_value", None))
                        if report is not None:
                            store_held_out(metrics_tracker, idle_pending["iteration"], report.get("error"))
                    idle_pending = None
                    group_now = boost_group if boosting else 1 if fast_slow is None else fast_slow.group
                    size_now = boost_config.n if boosting else cfg.acquisition.batch(iteration) * group_now
                    idle_inputs, idle_targets, idle_derived, idle_record = count_idle_points(
                        collected, likelihood, boosting, int(cfg.acquisition.idle_points.share * size_now))
                    idle_counted = idle_record["counted"]
                    finite = np.isfinite(idle_targets)
                    before = len(dataset.inputs)
                    dataset.add_data(inputs=idle_inputs[finite], targets=idle_targets[finite],
                                     derived=idle_derived[finite])
                    idle_added = len(dataset.inputs) - before
                    r = idle_record
                    if r["handed"]:
                        print_master(
                            f"   idle ranks: {r['evaluated']} of the {r['handed']} extras of network {iteration - 1} "
                            f"evaluated on {r['ranks_evaluating']} ranks while rank 0 worked alone"
                            + (f"; {r['counted']} take the place of as many of this "
                               f"{'boost' if boosting else 'batch'}'s {size_now} points ({idle_added} added)"
                               if r["counted"] else "")
                            + (f"; drawn beside a {'boost' if r['boost'] else 'tempered batch'}, they count for nothing "
                               "here and are not added" if r["other_kind"] else "")
                            + (f"; {r['cut_off']} in clusters the collection cut off count for nothing"
                               if r["cut_off"] else "")
                            + (f", {r['failed']} failed" if r["failed"] else "")
                            + (f"; {r['waits']} calls to the ranks waited for a point in hand, at most "
                               f"{r['longest_wait']:.1f} s and {r['waited']:.1f} s in all" if r["waits"] else ""))
                        for failure in r["failures"]:
                            print_master(f"      {failure}")
            # The extras drawn beside this boost: as many as `share` of the next where a later boost collects them;
            # beside the last boost, as many as it lacks fresh points, for its report only (collected after the loop).
            # In the boosts only (Steen, 19 December 2026): none beside a tempered batch, and none beside the first
            # `after` boosts.
            idle_extra = 0
            if (idle_ranks and master and boosting
                    and iteration - boost_start >= cfg.acquisition.idle_points.after):
                share = cfg.acquisition.idle_points.share
                if iteration + 1 < final_iteration:
                    idle_extra = int(np.ceil(share * boost_config.n))
                else:
                    idle_extra = idle_counted
            if boosting:
                print_master(
                    f"Boost: {boost_config.n} posterior samples of the network (T = 1) "
                    f"in place of the tempered batch"
                    + (f", {idle_counted} of them the extras of network {iteration - 1} above: "
                       f"{boost_config.n - idle_counted} drawn now" if idle_counted else "")
                )
                if master:
                    acquisition_start_time = time.monotonic()
                new_samples, boost_draw, boosting = draw_boost_points(
                    cfg,
                    surrogate.loglkl if master else None,
                    prior_lower if master else None,
                    prior_upper if master else None,
                    chain[-max(1, len(chain) // 10):] if master else None,
                    iteration,
                    dataset if master else None,
                    run.run_dir / "boost" if master else None,
                    master,
                    clusters=(dict(k=fast_slow.boost_k, slow=slow_index, steps=fast_slow.steps,
                                   **({} if boost_group == fast_slow.boost_k else
                                      {"outer": dict(k=fast_slow.outer.boost_k, slow=outer_index)}))
                              if master and boost_group > 1 else None),
                    cooled=audit_cooled if master else None,
                    extra=idle_extra,
                    n=boost_config.n - idle_counted if idle_counted else None,
                )
                if master and not boosting:
                    # The boost found no mode and this iteration acquires a tempered batch: no extras beside it,
                    # and the boost extras counted above (already in the training set, where they stay) take the
                    # place of none of its points, nor enter its held-out error.
                    idle_extra = 0
                    if idle_counted:
                        print_master(f"   the {idle_counted} extras of network {iteration - 1} stay in the training "
                                     "set beside this tempered batch, which draws all its points")
                        idle_record.update(fallback=True, counted=0)
                        idle_counted = 0
                        idle_inputs = np.empty((0, likelihood.ndim), np.float32)
                        idle_targets = np.empty(0)
                if master and boosting and idle_ranks:
                    boost_extra = boost_draw.pop("extra", None)
                    boost_draw["idle"] = dict(n=int(boost_config.n), older=int(idle_counted),
                                              fresh=int(len(boost_draw["points"])), own_extras=0)
                    if boost_extra is not None:
                        idle_extras = (boost_extra["points"], boost_group, boost_extra["seconds"], True)
                if master and boosting:
                    chain = None
                    logposts = None
                    sampler.reset()
                    sampler = None
            # acquisition.n_append_step: the tempered batch grows by a fixed number of points per network.
            n_batch = cfg.acquisition.batch(iteration)
            # acquisition.idle_points: the extras above take the place of as many of the batch's points (clusters)
            n_fresh = n_batch - idle_counted // (1 if fast_slow is None else fast_slow.group) if master else n_batch
            if not boosting:
                print_master(
                    f"Selecting {n_batch} new samples from surrogate chain"
                    + (f" (acquisition.n_append {cfg.acquisition.n_append} + {iteration} x n_append_step "
                       f"{cfg.acquisition.n_append_step})" if cfg.acquisition.n_append_step else "")
                    + (f", {n_batch - n_fresh} of them the extras of network {iteration - 1} above: {n_fresh} drawn now"
                       if master and n_fresh < n_batch else "")
                )

            if master and not boosting:
                acquisition_start_time = time.monotonic()
                n_samples = logposts.size
                new_samples, acq_metrics = select_points(
                    dataset=dataset,
                    chain=chain,
                    logposts=logposts,
                    n_append=max(0, n_fresh),
                    mcmc_temperature=cfg.sampling.temperature,
                    pool_factor=cfg.acquisition.pool_factor,
                    **({} if not idle_extra else dict(
                        extra=idle_extra,
                        extra_rng=np.random.default_rng(
                            None if cfg.seed is None else cfg.seed + 179424691 * (iteration + 1)))),
                    **({} if n_fresh >= n_batch else dict(pool_append=n_batch)),
                )
                cluster_report = outer_report = None
                extra_points = acq_metrics.pop("extra", None)
                extra_seconds = 0.0
                if fast_slow is not None and (len(new_samples) or (extra_points is not None and len(extra_points))):
                    # Each selected point becomes the first member of a cluster with its slow
                    # coordinates; the others come from the network's tempered distribution there.
                    from dataset.fast_slow import describe as describe_clusters
                    from dataset.fast_slow import draw_clusters, reference_from_chain

                    def tempered_density(points):
                        return (surrogate.logpost(tf.constant(points, dtype=tf.float32)).numpy()
                                * inverse_sampling_temperature)

                    states = chain[-max(1, len(chain) // 2):]

                    def clustered(points, rng):
                        """The clusters of `points`: with acquisition.fast_slow.outer first the cosmologies at each
                        point's outer coordinates, then every cosmology a cluster of k. Returns (points, the
                        clusters' report, the outer block's report or None)."""
                        outer = None
                        if outer_index is not None:
                            points, outer = draw_clusters(
                                tempered_density, points, reference_from_chain(states, outer_index, rng),
                                prior_lower, prior_upper, fast_slow.outer.k, fast_slow.steps, rng)
                        points, inner = draw_clusters(
                            tempered_density, points, reference_from_chain(states, slow_index, rng),
                            prior_lower, prior_upper, fast_slow.k, fast_slow.steps, rng)
                        return points, inner, outer

                    if len(new_samples):
                        new_samples, cluster_report, outer_report = clustered(new_samples, np.random.default_rng(
                            None if cfg.seed is None else cfg.seed + 32452843 * (iteration + 1)))
                        if outer_report is not None:
                            print_master("   outer block: "
                                         + describe_clusters(outer_report, fast_slow.outer.cost_ratio))
                        print_master("   " + describe_clusters(cluster_report, fast_slow.cost_ratio))
                    if extra_points is not None and len(extra_points):
                        # acquisition.idle_points: the extras as clusters too, with a generator of their own
                        extra_started = time.monotonic()
                        extra_points, _, _ = clustered(extra_points, np.random.default_rng(
                            None if cfg.seed is None else cfg.seed + 49979687 * (iteration + 1)))
                        extra_seconds = time.monotonic() - extra_started
                if extra_points is not None:
                    idle_extras = (extra_points, 1 if fast_slow is None else fast_slow.group, extra_seconds, False)

                # The sampler output is no longer needed after acquisition; release it
                # before likelihood evaluations. chain/logposts are views into the
                # sampler's buffer, so the sampler has to go too or nothing is freed.
                chain = None
                logposts = None
                sampler.reset()
                sampler = None

                n_unique = acq_metrics["n_unique"]
                n_duplicates = n_samples - n_unique
                unique_fraction = n_unique / n_samples
                print_master(
                    f"Identified {n_unique} unique samples from {n_samples} total samples "
                    f"({n_duplicates} duplicates, unique fraction: {unique_fraction:.3g}, "
                    f"max multiplicity: {acq_metrics['max_multiplicity']})"
                )
                print_master(
                    f"Estimated the target density from a "
                    f"{acq_metrics['n_reference']}-point reference sample "
                    f"({len(dataset.inputs)} training points)"
                )
                if "pool_size_requested" in acq_metrics:
                    print_master(
                        f"   the chain holds {n_unique} distinct states, too few for a pool of "
                        f"{acq_metrics['pool_size_requested']} and a reference sample: the pool "
                        f"was made {acq_metrics['pool_size']}"
                    )
                if len(new_samples) < n_fresh:
                    print_master(
                        f"Warning: selected only {len(new_samples)}/"
                        f"{n_fresh} requested acquisition samples"
                    )
            elif not boosting:
                new_samples = None

            likelihood._client_calls.stage = f"{'boost' if boosting else 'acquisition'}/it{iteration}"
            if master:
                phases.begin(f"acquisition_it_{iteration}")
            # acquisition.fast_slow: every rank keeps a cluster's members together (a boost's only with boost_k)
            new_inputs, new_targets, new_derived = evaluate_true(
                likelihood, new_samples, group=boost_group if boosting else 1 if fast_slow is None else fast_slow.group)
            # acquisition.idle_points, every rank: hand out this batch's extras for the next gap, their whole clusters
            # shuffled (idle_points.shuffled)
            idle_handed = None
            drawn = None
            if idle_ranks:
                drawn = idle_extras if master else None
                idle_handed = idle_points.hand_out(
                    None if drawn is None else idle_points.shuffled(drawn[0], drawn[1], np.random.default_rng(
                        None if cfg.seed is None else cfg.seed + 86028121 * (iteration + 1))),
                    1 if drawn is None else drawn[1], f"idle/it{iteration}",
                    _evaluator(likelihood), getattr(likelihood, "_client_calls", None),
                    boost=drawn is not None and drawn[3])
                idle_extras = None

            # The network chose these points and had not seen them: its error there is a
            # test of this iteration's network that the loop gets for nothing.
            held_out = None
            # A launcher may give points the likelihood cannot evaluate a fixed value (hpc/refused.py).
            not_evaluated = getattr(likelihood, "refused_value", None)
            if master and boosting:
                from dataset.boost import finish_boost

                # acquisition.idle_points: the report on the fresh points now, and once more with the boost's own
                # extras when they come back from the next gap (complete_boost_report)
                if len(new_targets):
                    held_out = finish_boost(run.run_dir / "boost", iteration, likelihood.param_names, boost_draw,
                                            new_inputs, new_targets, log=print_master,
                                            ignore=not_evaluated).get("error")
                else:
                    print_master(f"   the extras of network {iteration - 1} took the place of every point of this "
                                 "boost: its report follows with its own extras, at the next batch")
                if idle_ranks and idle_handed and drawn is not None and drawn[3]:
                    idle_pending = dict(iteration=iteration, draw=boost_draw, inputs=new_inputs, targets=new_targets,
                                        extra=boost_extra)
                if boost_draw.get("clusters") is not None:
                    from dataset.fast_slow import cost as cluster_cost

                    outer_k = boost_group // fast_slow.boost_k
                    record = dict(iteration=int(iteration), boost=True, k=fast_slow.boost_k, points=int(len(new_targets)),
                                  clusters=int(len(new_targets) // boost_group), modes=boost_draw["clusters"]["modes"],
                                  cost_ratio=fast_slow.cost_ratio,
                                  cost=cluster_cost(len(new_targets), fast_slow.boost_k, fast_slow.cost_ratio,
                                                    outer_k, None if outer_k == 1 else fast_slow.outer.cost_ratio),
                                  **({} if outer_k == 1 else
                                     dict(outer_k=outer_k, outer_cost_ratio=fast_slow.outer.cost_ratio,
                                          outer_modes=boost_draw["clusters"]["outer"]["modes"])))
                    (run.run_dir / "fast_slow").mkdir(exist_ok=True)
                    (run.run_dir / "fast_slow" / f"boost_it_{iteration}.json").write_text(json.dumps(record, indent=1))
                    print_master(
                        f"   boost of {record['clusters']} clusters of {boost_group}: {record['points']} true evaluations"
                        + ("" if record["cost"] is None else
                           f", the cost of {record['cost']:.0f} full ones at a cost ratio of {fast_slow.cost_ratio:g}"
                           + ("" if outer_k == 1 else f" (outer {fast_slow.outer.cost_ratio:g})")))
            elif master and (len(new_targets) or idle_counted):
                from utils.held_out import describe, held_out_error

                # acquisition.idle_points: the counted extras of network iteration - 1 are points this network had not
                # seen either; the hand-over is decided on its error at both (docs/idle_points.md)
                group = 1 if fast_slow is None else fast_slow.group
                n_new = len(new_targets)
                test_inputs = np.concatenate([np.asarray(new_inputs, np.float32).reshape(-1, likelihood.ndim),
                                              idle_inputs])
                test_targets = np.concatenate([np.asarray(new_targets, float).ravel(), idle_targets])
                predicted = np.asarray(surrogate.network(test_inputs))
                if (tail is None and cfg.training.target_tail is not None
                        and not (boost_start is not None and iteration > boost_start)):
                    # a network loaded, not trained, in this start: its training's best was the training set's
                    from training.target_tail import tail_scale

                    tail = (float(np.max(dataset.targets)),
                            tail_scale(cfg.training.target_tail, cfg.acquisition.target_temperature, ndim))
                if tail is not None:          # training.target_tail: the network's far values are compressed ones
                    from training.target_tail import expand

                    predicted = expand(predicted, *tail)
                # convergence.refused_floor: a finite value at or below the refused value is left out like a refused one
                floor = not_evaluated if cfg.convergence.refused_floor else None
                # With acquisition.fast_slow the error that the convergence reads is the one at the clusters' first
                # points, which the density filter chose, the population it has always been taken over; the other
                # members are reported beside it. With acquisition.fast_slow.outer the first points are those of the
                # clusters of clusters; the first points of their other cosmologies are reported on a line of their
                # own. The counted extras are whole clusters of as many points, drawn as the batch's are.
                first = np.concatenate([np.arange(n_new) % group == 0,
                                        np.arange(len(test_targets) - n_new) % group == 0])
                fresh = np.arange(len(test_targets)) < n_new

                def error_at(rows):
                    return held_out_error(predicted[rows], test_targets[rows], ignore=not_evaluated, floor=floor)

                held_out = error_at(first)
                where = " (the clusters' first points)" if group > 1 else ""
                if n_new:
                    own = error_at(first & fresh) if idle_counted else held_out
                    print_master(f"   network {iteration} at its tempered batch, which it had not seen: network minus "
                                 "truth " + describe(own) + where)
                if idle_counted:
                    print_master(f"   at the extras of network {iteration - 1}, which it had not seen either: "
                                 + describe(error_at(first & ~fresh)) + where)
                    if n_new:
                        print_master("   at both, the error the hand-over is decided on: " + describe(held_out))
                if fast_slow is not None and cluster_report is not None:
                    index = np.arange(len(test_targets))
                    cosmologies = fresh & (index % fast_slow.k == 0) & ~first
                    at_cosmologies = None
                    if outer_report is not None:
                        at_cosmologies = error_at(cosmologies)
                        print_master("      at the other cosmologies' first points (outer block): "
                                     + describe(at_cosmologies))
                    at_others = error_at(fresh & ~first & ~cosmologies)
                    print_master("      at the clusters' other members: " + describe(at_others))
                    from dataset.fast_slow import cost as cluster_cost

                    outer_k = fast_slow.group // fast_slow.k
                    record = dict(iteration=iteration, slow=[likelihood.param_names[i] for i in slow_index],
                                  **cluster_report, held_out_first=own, held_out_others=at_others,
                                  **({} if not idle_counted else {"held_out_with_extras": held_out}),
                                  cost_ratio=fast_slow.cost_ratio,
                                  cost=cluster_cost(n_new, fast_slow.k, fast_slow.cost_ratio, outer_k,
                                                    None if outer_k == 1 else fast_slow.outer.cost_ratio),
                                  **({} if outer_report is None else
                                     dict(outer=dict(slow=[likelihood.param_names[i] for i in outer_index],
                                                     **outer_report, cost_ratio=fast_slow.outer.cost_ratio),
                                          held_out_cosmologies=at_cosmologies)))
                    (run.run_dir / "fast_slow").mkdir(exist_ok=True)
                    (run.run_dir / "fast_slow" / f"batch_it_{iteration}.json").write_text(json.dumps(record, indent=1))

            if master:
                n_attempted = len(new_targets)
                valid = np.isfinite(new_targets)
                if not valid.all():
                    new_inputs, new_targets = new_inputs[valid], new_targets[valid]
                    new_derived = new_derived[valid]
                    print_master(
                        f"Warning: filtered {valid.size - np.count_nonzero(valid)} targets with non-finite loglkl values"
                    )

                n_current_inputs = len(dataset.inputs)
                dataset.add_data(inputs=new_inputs, targets=new_targets, derived=new_derived)
                n_new_inputs = len(dataset.inputs) - n_current_inputs
                acquisition_elapsed_time = time.monotonic() - acquisition_start_time
                print_master(
                    f"Added {n_new_inputs} new training samples in {acquisition_elapsed_time:.2f}s for a total of {len(dataset.inputs)} samples"
                )
                if idle_record is not None:
                    record_idle_points(idle_record, run.run_dir / "idle_points", iteration, idle_added,
                                       handed_out=idle_handed, drawing_seconds=None if drawn is None else drawn[2])
                metrics_tracker.add_acquisition_metrics(
                    iteration=iteration,
                    n_evaluated=n_attempted,
                    n_added=n_new_inputs,
                    acquisition_time=acquisition_elapsed_time,
                    dataset_size=len(dataset.inputs),
                    held_out=held_out,
                    idle_evaluated=None if idle_record is None else int(idle_record["evaluated"]),
                    idle_added=None if idle_record is None else int(idle_added),
                )
                metrics_tracker.save_all_metrics()

            # Re-fit the quadratic on EVERYTHING gathered so far and draw a fresh sample
            # from it. prior.n_inject fits the initial design once; this tracks the fit as
            # the training set improves, at n_inject evaluations per iteration.
            # (Not in a boost iteration: its points are the n it was asked for.)
            if cfg.acquisition.n_inject > 0 and not boosting:
                inj_seed = None if cfg.seed is None else cfg.seed + 1000 + iteration
                inj_inputs, inj_targets, inj_derived = draw_peak_samples(
                    cfg, likelihood,
                    dataset.inputs if master else None,
                    dataset.targets if master else None,
                    master,
                    n_draw=cfg.acquisition.n_inject,
                    seed=inj_seed,
                    context=f"it {iteration + 1}: ",
                )
                if master:
                    dataset.add_data(inputs=inj_inputs, targets=inj_targets,
                                     derived=inj_derived)
                    print_master(
                        f"   training set now {len(dataset.inputs)} points"
                    )

            if master:
                # This size includes injections; n_evaluated remains the acquisition batch.
                metrics_tracker.acquisition_metrics[iteration].dataset_size = len(dataset.inputs)
                written = dataset.save_set(run.run_dir, iteration + 1,
                                           increments=cfg.storage.training_sets == "increments")
                phases.complete(f"acquisition_it_{iteration}", written)
                from run.objective_calls import summarize
                summarize(run.run_dir)
                write_run_index(run.run_dir)

        if master:
            iteration_elapsed_time = time.monotonic() - iteration_start_time
            metrics_tracker.add_iteration_metrics(
                iteration=iteration,
                iteration_time=iteration_elapsed_time,
            )
            metrics_tracker.save_all_metrics()

            # Release remaining per-iteration objects.
            chain = None
            logposts = None
            surrogate = None
            model = None

    # ---- Finalization ----
    if master:
        metrics_tracker.save_all_metrics()
        print_master(f"\nRun completed: {run.run_id}")
        print_master(f"Results saved in: {run.run_dir}")

    # The workers skip training, sampling and the convergence check, so on the LAST
    # iteration they leave the loop while rank 0 still has all three to do -- there is
    # no acquisition left to park them in. Without this they drop straight into
    # MPI_Finalize, whose barrier spins, and seven ranks then contend with the final
    # iteration's training exactly as they did before bcast_idle existed. Measured on
    # a 150-epoch smoke run, one epoch stalled for 954 s.
    #
    # Park them on a sleeping wait instead; the master arrives here only once it is
    # genuinely finished.
    bcast_idle(True)
    if idle_ranks:
        # acquisition.idle_points: the extras still out when the loop ended join no training set; their calls are in
        # the journal. Those of the last boost, evaluated while the final network trained, complete its report.
        left = idle_points.collect()
        if master and idle_pending is not None and left[2]["boost"]:
            report = complete_boost_report(idle_pending, left, likelihood, run.run_dir / "boost",
                                           getattr(likelihood, "refused_value", None))
            if report is not None:
                store_held_out(metrics_tracker, idle_pending["iteration"], report.get("error"))
                metrics_tracker.save_all_metrics()
        if master and left[2]["evaluated"]:
            print_master(f"acquisition.idle_points: {left[2]['evaluated']} extras evaluated after the last batch are "
                         "not added to the training set (their calls are in the journal)")
    if master:
        from run.objective_calls import summarize
        summarize(run.run_dir)
        run_lock.close()


if __name__ == "__main__":
    import importlib
    import sys

    # `python client.py COMMAND ...`: the module whose main(argv) runs it.
    commands = {
        "profiles": "profiles.__main__",
        "derived": "derived.__main__",
        "evidence": "evidence.__main__",
        "augment": "dataset.augment",
        "derived-view": "derived.view_cli",
        "modes": "sampling.detect",
        "combine": "run.combine",
        "export": "run.export",
        "index": "run.layout",
    }
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        importlib.import_module(commands[sys.argv[1]]).main(sys.argv[2:])
    else:
        main()
