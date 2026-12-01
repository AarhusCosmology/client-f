"""Several trainings of one network, the best kept (training.members; docs/members.md).

A network trained once can end in one of two states: it resolves the fine structure of the
likelihood, or it stays on a plateau where that structure is smoothed out. Which one depends on
the random start (docs/members.md: on the same training set one start in three or two in three
resolved it, a longer schedule did not help), and a warm start keeps
whatever state the previous network was in. So with training.members: K > 1 the network of an
iteration is trained K times on the same training set with the same settings: by rank 0 as
before (warm-started when training.warm_start is on), and K - 1 times from random weights,
each with its own seed, on ranks that would otherwise wait for the next evaluation. They are
compared on a selection set: a share of the points acquired since the previous training, held
out from every member's training this time (all of them see it from the next network on), so
unseen by all, the warm one included, whose own validation loss is partly in-sample. The warm
network is kept unless a member from random weights is better by more than
training.member_margin; without a warm one the best is kept.

members: 1 (the default) changes nothing: no point is held out and no rank is asked.
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

MEMBER_TAG = 7311          # rank 0 -> a member rank: its task, or None
MEMBER_RESULT_TAG = 7312   # a member rank -> rank 0: its result


def trains_members(members, boost_start, iteration):
    """Whether network `iteration` is trained by the members: only in the boost phase, from the
    first training on boost points (the network after the boosts' start, acquisition.boost) on.
    Every network of the tempered phase is trained once, as without the key (Steen, 4 November
    2026: a feature of the boosts). Every rank asks it, with the same boost start."""
    return members > 1 and boost_start is not None and iteration > boost_start


def member_ranks(size, members):
    """The ranks that train members 1 .. members-1, spread evenly over the ranks (and so over
    the nodes), at most one per rank and never rank 0; fewer than members-1 when the run has
    fewer ranks. The members left over are trained on rank 0, one after another."""
    wanted = members - 1
    if size <= 1 or wanted <= 0:
        return []
    count = min(wanted, size - 1)
    step = size / (count + 1)
    ranks = sorted({min(size - 1, max(1, int(round(step * (k + 1))))) for k in range(count)})
    k = 1
    while len(ranks) < count:                   # rounding put two on one rank
        if k not in ranks:
            ranks.append(k)
        k += 1
    return sorted(ranks)


def oversubscription(size, members, threads, rank0_threads, cores):
    """The log's warning (None when there is nothing to warn of) when the members of one training
    cannot all train at once: members left over for rank 0, which trains them one after another,
    or more TensorFlow threads than the run has cores, taken as its ranks (one core per rank, as a
    cluster job usually starts them) or the cores of rank 0's node if those are more. Either makes the
    training, which lasts as long as its slowest member, take several times as long."""
    placed = len(member_ranks(size, members))
    left = members - 1 - placed
    demand = rank0_threads + placed * threads
    capacity = max(size, cores)
    notes = []
    if left > 0:
        notes.append(f"{left} member(s) are trained on rank 0 after its own network, one after another: "
                     f"the training takes about {left + 1} times as long")
    if demand > capacity:
        notes.append(f"the trainings ask for {demand} TensorFlow threads (rank 0's {rank0_threads} and {placed} "
                     f"members at {threads}) and the run has {capacity} cores (its {size} ranks, or the cores of "
                     f"rank 0's node if more): sharing them, the training takes about {demand / capacity:.1f} "
                     f"times as long")
    if not notes:
        return None
    fit = max(1, min(size, 1 + max(0, capacity - rank0_threads) // threads))
    return (f"   warning: {'; '.join(notes)}. At most {fit} {'member trains' if fit == 1 else 'members train'} "
            f"at once at {threads} threads here: set fewer members or a smaller training.member_threads")


def member_seed(base, iteration, member):
    """The seed of a member: fixed by the run's seed, the iteration and the member."""
    return int((0 if base is None else int(base)) + 104729 * member + 1299709 * (iteration + 1)) % (2 ** 31 - 1)


def member_settings_for(settings, member):
    """The settings of member `member` (1 .. K - 1) under training.member_settings: entry
    (member - 1) mod its length, a dict ({} is the run's own settings, as is no list at all)."""
    if not settings or member < 1:
        return {}
    return dict(settings[(member - 1) % len(settings)])


def scale_rows(kind, all_inputs, lower, upper):
    """Two rows whose mean and (population) variance are those of the rows a member's input
    normalisation is adapted to (input_scale; model.network.build_model scale_inputs): every row of
    the training set for `all`, the uniform prior box [lower, upper] for `prior` (centre -+ width /
    sqrt(12)); None for `rows` (the rows trained on, as always). Two rows carry the moments exactly
    and keep a member's message small."""
    if kind in (None, "rows"):
        return None
    if kind == "all":
        x = np.asarray(all_inputs, np.float64)
        centre, spread = x.mean(axis=0), x.std(axis=0)
    elif kind == "prior":
        lower, upper = np.asarray(lower, np.float64), np.asarray(upper, np.float64)
        centre, spread = (lower + upper) / 2.0, (upper - lower) / math.sqrt(12.0)
    else:
        raise ValueError(f"input_scale {kind!r}: rows, all or prior")
    return np.stack([centre - spread, centre + spread]).astype(np.float32)


def member_weight_decay(settings, run_decay, warm):
    """The weight decay a member trains with: training.weight_decay acts on warm-started trainings only.
    A member warm-started this network (start: warm, warm) has its own weight_decay or the run's; a start: warm
    member trained from random weights (no warm start this network) has none; a member from random weights has
    its own weight_decay if it gives one, else none."""
    if settings.get("start") == "warm":
        return float(settings.get("weight_decay", run_decay)) if warm else 0.0
    return float(settings.get("weight_decay", 0.0))


def member_schedule(schedule, settings, weight_decay, epochs_limit=None, schedule_factor=1.0):
    """A member's schedule (the keyword arguments of training.train_model): the run's, with the
    member's lr_hold, lr_patience and lr_factor (times training.augment_schedule_factor as the
    run's own are), its weight_decay or the run's, and n_epochs at most epochs_limit times the
    run's staircase (training.schedule_epochs) when training.member_epochs_limit is set."""
    from training.training import schedule_epochs

    out = dict(schedule)
    if "lr_patience" in settings:
        out["lr_patience"] = int(round(settings["lr_patience"] * schedule_factor))
    if "lr_factor" in settings:
        out["lr_factor"] = float(settings["lr_factor"])
    if settings.get("lr_hold"):
        out["lr_hold"] = int(round(settings["lr_hold"] * schedule_factor))
    out["weight_decay"] = float(settings.get("weight_decay", weight_decay))
    if epochs_limit is not None and schedule.get("lr_schedule") == "plateau":
        staircase = schedule_epochs(schedule["learning_rate"], schedule["lr_factor"], schedule["lr_patience"],
                                    schedule["lr_min"], schedule["lr_grace"])
        out["n_epochs"] = min(int(out["n_epochs"]), int(math.ceil(epochs_limit * staircase)))
    return out


def settings_label(settings):
    """A member's settings for the log: 'the run's' for {}, else key=value pairs."""
    if not settings:
        return "the run's settings"
    return ", ".join(f"{k} {v}" for k, v in settings.items())


def previous_rows(run_dir, iteration):
    """How many rows of network `iteration`'s training set network `iteration - 1` trained on,
    including its pilot's and its audit's points (added to the training set after it was
    trained, so seen by the warm start): the training set of the previous network plus those."""
    if iteration <= 0:
        return 0
    run_dir = Path(run_dir)

    def rows(path):
        if not path.exists():
            return 0
        with path.open() as stream:
            return max(0, sum(1 for _ in stream) - 1)

    def pilot_rows(path):                    # those with a finite true value were added (load_pilot)
        if not path.exists():
            return 0
        import pandas as pd

        return int(np.isfinite(pd.read_csv(path, usecols=["loglkl"])["loglkl"].to_numpy(float)).sum())

    from run.layout import set_rows

    return (set_rows(run_dir, iteration - 1)
            + pilot_rows(run_dir / "trained_models" / "members" / f"pilot_it_{iteration - 1}.csv")
            + rows(run_dir / "audit" / f"audit_it_{iteration - 1}.csv"))


def newest_rows(n_rows, n_previous):
    """Rows of a training set acquired since the previous training: those after its first
    n_previous (the training set of the previous network)."""
    newest = np.zeros(n_rows, bool)
    newest[max(0, min(int(n_previous), n_rows)):] = True
    return newest


def selection_rows(newest, share, rng):
    """The held-out selection set: a share of the newest rows (at least one when there are
    any), drawn with its own generator so that the run's other draws are unchanged."""
    candidates = np.flatnonzero(newest)
    held = np.zeros(len(newest), bool)
    if not len(candidates):
        return held
    count = max(1, int(round(share * len(candidates))))
    held[rng.choice(candidates, size=min(count, len(candidates)), replace=False)] = True
    return held


def selection_loss(model, loss, inputs, targets, batch=8192):
    """The training loss (msre) of a network on the selection set: the mean over its points."""
    import tensorflow as tf

    x = np.asarray(inputs, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    if not len(x):
        return float("nan")
    total = 0.0
    for start in range(0, len(x), batch):
        stop = min(len(x), start + batch)
        prediction = model(tf.constant(x[start:stop]), training=False)
        total += float(loss(tf.constant(y[start:stop]), prediction)) * (stop - start)
    return total / len(x)


def choose(results, warm, margin):
    """Which member to keep: (index, reason). results[0] is rank 0's network; a result
    without a finite selection loss is never kept. With a warm network (warm=True) it is
    kept unless the best of the others is lower by more than `margin` (a fraction)."""
    usable = [r for r in results if r.get("error") is None and np.isfinite(r.get("selection_loss", np.nan))]
    if not usable:
        raise RuntimeError("no member of this training has a finite selection loss")
    first = results[0]
    first_ok = first.get("error") is None and np.isfinite(first.get("selection_loss", np.nan))
    best = min(usable, key=lambda r: r["selection_loss"])
    if warm and first_ok:
        others = [r for r in usable if r["member"] != first["member"]]
        if not others:
            return first["member"], "the warm network (no other member finished)"
        challenger = min(others, key=lambda r: r["selection_loss"])
        if challenger["selection_loss"] < (1.0 - margin) * first["selection_loss"]:
            return challenger["member"], (
                f"member {challenger['member']} (random weights), {challenger['selection_loss']:.3g} against the "
                f"warm network's {first['selection_loss']:.3g}: lower by more than {100 * margin:g}%")
        return first["member"], (
            f"the warm network, {first['selection_loss']:.3g}; the best from random weights "
            f"{challenger['selection_loss']:.3g} is not lower by more than {100 * margin:g}%")
    return best["member"], f"member {best['member']}, the lowest selection loss {best['selection_loss']:.3g}"


def train_member(task):
    """Train one member from random weights (on any rank) and save it: its result."""
    started = time.monotonic()
    result = dict(member=task["member"], seed=task["seed"], start="random weights", rank=task.get("rank", 0),
                  settings=dict(task.get("settings") or {}))
    try:
        from utils.devices import set_up_tensorflow

        # One GPU of the node with memory growth, or the CPU at the member's threads; on rank 0, and
        # on a member rank after its first member, what TensorFlow already runs on.
        result["device"] = set_up_tensorflow(task.get("device", "auto"), task.get("threads"))
        import tensorflow as tf

        from model.network import build_model, load_model, transfer_warm_start
        from run.storage import save_model
        from training.losses import build_loss
        from training.training import save_history, train_model

        if task.get("clear", True):
            tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(task["seed"])
        inputs, targets = task["inputs"], task["targets"]
        m, s = task["model"], task["schedule"]
        model = build_model(inputs=inputs, targets=targets, n_layers=m["n_layers"], n_neurons=m["n_neurons"],
                            activation=m["activation"], scale_inputs=task.get("scale_rows"),
                            **({} if task["background"] is None else {"background": task["background"]}))
        if task.get("warm_path"):                 # member_settings start: warm, from network N - 1 as rank 0
            transfer_warm_start(load_model(task["warm_path"]), model)
            result["start"] = "warm (network N - 1)"
        loss = build_loss(**task["loss"], max_loglkl=float(np.max(targets)), targets=targets)
        history, metrics = train_model(model=model, inputs=inputs, targets=targets, loss=loss,
                                       restore_best=task.get("restore_best", True), **s)
        result.update(epoch=int(metrics["epoch"]), loss=float(metrics["loss"]), val_loss=float(metrics["val_loss"]),
                      epochs=len(history.history["loss"]),
                      selection_loss=(float("nan") if task.get("selection_inputs") is None else
                                      selection_loss(model, loss, task["selection_inputs"], task["selection_targets"])))
        save_model(model, Path(task["model_path"]))
        save_history(history.history, Path(task["history_path"]))
        result.update(model_path=str(task["model_path"]), history_path=str(task["history_path"]))
        del model
        if task.get("clear", True):
            tf.keras.backend.clear_session()
    except Exception as error:                    # reported to rank 0, which keeps another member
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = time.monotonic() - started
    return result


def train_on_master(task):
    """A member trained on rank 0 after its own network: the run's random streams as before."""
    state, python_state = np.random.get_state(), random.getstate()
    try:
        return train_member(dict(task, clear=False))   # rank 0's own network stays usable
    finally:
        np.random.set_state(state)
        random.setstate(python_state)


def serve(comm):
    """A worker rank's part of one training: wait (asleep) for rank 0's message; train the
    member it holds, if any, and send the result back."""
    task = receive(comm, 0, MEMBER_TAG)
    if task is None:
        return None
    task["rank"] = comm.Get_rank()
    if task.get("threads"):
        os.environ["TF_NUM_INTRAOP_THREADS"] = str(task["threads"])
    result = train_member(task)
    comm.send(result, dest=0, tag=MEMBER_RESULT_TAG)
    return result


def dispatch(comm, tasks):
    """Rank 0: send every worker its task ({rank: task}) or None."""
    for rank in range(1, comm.Get_size()):
        comm.send(tasks.get(rank), dest=rank, tag=MEMBER_TAG)


def receive(comm, source, tag, poll=0.05, poll_max=0.5):
    """A message of any size, waited for without spinning: probe, sleep, then receive. (A
    non-blocking receive of a pickled message has a fixed buffer of 32 kB in mpi4py, and a
    member's task, its training set, is megabytes: MPI_ERR_TRUNCATE.)"""
    interval = poll
    while not comm.Iprobe(source=source, tag=tag):
        time.sleep(interval)
        interval = min(interval * 2.0, poll_max)
    return comm.recv(source=source, tag=tag)


def collect(comm, ranks, poll=0.5):
    """Rank 0: the result of each member rank, waiting without spinning."""
    return [receive(comm, rank, MEMBER_RESULT_TAG, poll=poll, poll_max=poll) for rank in ranks]


def write_summary(path, iteration, results, kept, reason, selection_points, share, margin, warm):
    from run.storage import atomic_path

    record = dict(iteration=iteration, kept=kept, reason=reason, warm=warm, selection_points=int(selection_points),
                  selection_share=share, margin=margin,
                  members=[{k: v for k, v in r.items() if k not in ("inputs", "targets")} for r in results])
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        Path(temporary).write_text(json.dumps(record, indent=1) + "\n")
    return record


def summary_line(record):
    """One line per training for the run's log."""
    parts = []
    for r in record["members"]:
        if r.get("error"):
            parts.append(f"{r['member']} failed ({r['error']})")
        else:
            parts.append(f"{r['member']}{' (warm)' if r.get('start') == 'warm start' else ''} "
                         f"{r['selection_loss']:.3g}, epoch {r['epoch']} of {r['epochs']}")
    return (f"Members ({record['selection_points']} held-out selection points): " + "; ".join(parts)
            + f". Kept: {record['reason']}")


def _numbers(members):
    """Member numbers for the log: runs of consecutive ones as ranges ("1-4, 7")."""
    runs, out = [], []
    for m in sorted(members):
        if runs and m == runs[-1][1] + 1:
            runs[-1][1] = m
        else:
            runs.append([m, m])
    for a, b in runs:
        out.append(str(a) if a == b else f"{a}-{b}")
    return ", ".join(out)


def devices_line(results):
    """Where the members trained, for the run's log: those on one device together."""
    groups = {}
    for r in results:
        groups.setdefault(r.get("device") or "device not recorded", []).append(r["member"])
    return "   members trained on: " + "; ".join(f"{_numbers(ms)} {d}" for d, ms in groups.items())


def gather(cfg, run, iteration, model, history, metrics, loss, selection, tasks, warm):
    """Rank 0 after its own training: its own network saved as member 0, the members left for
    rank 0 trained here, the others' results collected. Returns every member's result."""
    from run.storage import save_model
    from training.training import save_history
    from utils import devices
    from utils.mpi_utils import _get_communicator, get_size, print_master

    members_dir = run.trained_models_dir / "members"
    own_model = members_dir / f"model_it_{iteration}_member0.keras"
    own_history = run.training_history_dir / f"history_it_{iteration}_member0.csv"
    own = dict(member=0, seed=None, start="warm start" if warm else "random weights", rank=0, settings={},
               epoch=int(metrics["epoch"]), loss=float(metrics["loss"]), val_loss=float(metrics["val_loss"]),
               epochs=len(history.history["loss"]),
               selection_loss=(float("nan") if selection is None else
                               selection_loss(model, loss, selection[0], selection[1])),
               model_path=str(own_model), history_path=str(own_history), device=devices.DEVICE)
    save_model(model, own_model)
    save_history(history.history, own_history)
    results = [own]
    for task in tasks:
        if not task["rank"]:
            results.append(train_on_master(task))
    remote = [t["rank"] for t in tasks if t["rank"]]
    if remote and get_size() > 1:
        results += collect(_get_communicator(), remote)
    results.sort(key=lambda r: r["member"])
    print_master(devices_line(results))
    return results


def kept_network(results, kept, model, history, metrics):
    """The kept member's network, history and metrics; rank 0's own when it is kept."""
    if kept == 0:
        return model, history, metrics
    from types import SimpleNamespace

    import pandas as pd
    import tensorflow as tf

    from model.network import load_model

    chosen = next(r for r in results if r["member"] == kept)
    tf.keras.backend.clear_session()
    return (load_model(chosen["model_path"]),
            SimpleNamespace(history=pd.read_csv(chosen["history_path"]).to_dict(orient="list")),
            dict(epoch=chosen["epoch"], loss=chosen["loss"], val_loss=chosen["val_loss"]))


def keep_member(cfg, run, iteration, model, history, metrics, loss, selection, tasks, warm):
    """The choice by the held-out selection set (training.member_pilot: 0): the members, the
    choice, their files and summary. Returns the kept network, its history and its metrics,
    which the loop then saves as network `iteration` as before."""
    from utils.mpi_utils import print_master

    results = gather(cfg, run, iteration, model, history, metrics, loss, selection, tasks, warm)
    kept, reason = choose(results, warm, cfg.training.member_margin)
    record = write_summary(run.trained_models_dir / "members" / f"members_it_{iteration}.json", iteration, results,
                           kept, reason, len(selection[0]), cfg.training.selection_share, cfg.training.member_margin,
                           warm)
    print_master(summary_line(record))
    return kept_network(results, kept, model, history, metrics)


# ---------------------------------------------------------------- the pilot (training.member_pilot)
#
# The held-out loss judges the members where the previous network put its posterior, and a loss
# averaged over points cannot see where a member will put its own: a network with a false
# plateau some 10-35 log-units above the truth had the lowest or a middling selection loss
# (network 8 of two axion monodromy runs with members: 12; docs/members.md).
# With member_pilot: n > 0 every member draws n points of its own posterior (T = 1, inside the
# network's region), the pool is evaluated with the true likelihood once, and the member with the
# smallest error over the pool's relevant points is kept. The points join the training set.

PILOT_TAG = 7313           # rank 0 -> a worker: {"task": a member to sample or None, "evaluate": True}, or None
PILOT_RESULT_TAG = 7314    # a member rank -> rank 0: its points


def msre_scale(sigma_level, ndim):
    """0.5 chi^2(sigma_level, ndim) by Wilson-Hilferty: the msre loss's distance below the best (training/losses.py)."""
    k = float(ndim)
    return 0.5 * k * (1.0 - 2.0 / (9.0 * k) + sigma_level * math.sqrt(2.0 / (9.0 * k))) ** 3


def pilot_starts(region, inputs, targets, walkers, rng):
    """Where a member's chain starts: inside the network's region, or, without one, at the best
    distinct training points."""
    if region is not None:
        return region.start(walkers, rng).astype(np.float32)
    order = np.argsort(-np.asarray(targets, float).ravel())
    _, first = np.unique(np.asarray(inputs, np.float32)[order], axis=0, return_index=True)
    rows = order[np.sort(first)[:walkers]]
    return np.asarray(inputs, np.float32)[rows]


def sample_member(task):
    """n points of one member's posterior at T = 1 (on any rank): its result."""
    started = time.monotonic()
    out = dict(member=task["member"], rank=task.get("rank", 0))
    try:
        from types import SimpleNamespace

        from likelihood.surrogate import SurrogateLikelihood, SurrogateMetadata
        from model.network import load_model
        from sampling.base import build_sampler
        from sampling.region import Region

        rng = np.random.default_rng(task["seed"])
        metadata = SurrogateMetadata.load(Path(task["metadata_path"]))
        region = None if task.get("region_path") is None else Region.load(Path(task["region_path"]))
        surrogate = SurrogateLikelihood(model=load_model(task["model_path"]), metadata=metadata,
                                        **({} if region is None else {"region": region}))
        names = metadata.param_names
        lower = np.array([metadata.bounds[n][0] for n in names], float)
        upper = np.array([metadata.bounds[n][1] for n in names], float)
        steps, walkers = task["steps"], max(int(task["walkers"]), 2 * len(names))   # AIES needs 2 ndim
        burn = steps // 4
        thin = max(1, (steps - burn) // 250)
        if region is not None and len(region) > 1:
            from sampling.mixture import sample_region_mixture

            chain, _ = sample_region_mixture(
                surrogate, np.column_stack([lower, upper]),
                SimpleNamespace(n_walkers=walkers, burn_in=burn, chunk_size=5000, progress=False),
                steps, thin, seed=int(rng.integers(2 ** 31)), diagnostics={})
            chain = np.asarray(chain, float).reshape(-1, len(names))
        else:
            sampler = build_sampler("aies", walkers, len(names), surrogate.logpost)
            starts = np.asarray(task["starts"], np.float32)
            if len(starts) < walkers:                 # more walkers than starts: repeat them
                starts = starts[np.arange(walkers) % len(starts)]
            sampler.run(n_steps=steps, initial_positions=starts[:walkers], burn_in=burn,
                        chunk_size=5000, thin=thin, progress=False)
            chain = np.asarray(sampler.chain(), float).reshape(-1, len(names))
            sampler.reset()
        rows = rng.choice(len(chain), size=min(task["n"], len(chain)), replace=False)
        out["points"] = chain[rows].astype(np.float32)
    except Exception as error:                    # this member is then not scored and not kept
        out["error"] = f"{type(error).__name__}: {error}"
    out["seconds"] = time.monotonic() - started
    return out


def sample_on_master(task):
    state, python_state = np.random.get_state(), random.getstate()
    try:
        return sample_member(task)
    finally:
        np.random.set_state(state)
        random.setstate(python_state)


def dispatch_pilot(comm, tasks, evaluate):
    """Rank 0: every worker gets {"task": its member to sample or None, "evaluate": True} when a
    pilot runs this iteration (all of them then join its true evaluation), or None."""
    for rank in range(1, comm.Get_size()):
        comm.send(dict(task=tasks.get(rank), evaluate=True) if evaluate else None, dest=rank, tag=PILOT_TAG)


def serve_pilot(comm, evaluate):
    """A worker's part of the pilot: sample its member if it has one, then join the true
    evaluation of the pool (`evaluate`, the loop's collective)."""
    message = receive(comm, 0, PILOT_TAG)
    if message is None:
        return
    if message.get("task") is not None:
        task = dict(message["task"], rank=comm.Get_rank())
        comm.send(sample_member(task), dest=0, tag=PILOT_RESULT_TAG)
    evaluate()


PILOT_SCORES = ("corrected", "rms")


def pilot_errors(predictions, truth, best, depth, ignore=None):
    """Each member's errors (prediction minus truth) at the pool's points: {member: {rms, offset,
    offset_error, corrected}}.

    rms: over the points that the truth or that member puts within `depth` of `best`, so that a
    false plateau and a missed peak both count. offset: the member's constant offset, the median
    of its error over the points that the truth puts within `depth` (the same points for every
    member; 0 when there are none, so that a false plateau is never taken for an offset), and
    offset_error its standard error (1.2533 sd / sqrt(n)). corrected: the rms of the error minus
    the offset over the same points as rms. A constant does not change a posterior or a profile, but it shifts the evidence by its
    full value: on network 21 of a 58-parameter Gaussian the warm network had the smallest scatter
    of six members (0.081) and the largest rms but one (0.21, an offset of -0.19), so that the rms
    kept a member with the largest scatter (docs/members.md). The median keeps a minority of
    missed peaks out of the offset. Points whose truth is not finite or is `ignore` (the fixed
    value a launcher may give a point the likelihood cannot evaluate) count for none."""
    truth = np.asarray(truth, float)
    ok = np.isfinite(truth)
    if ignore is not None:
        ok &= truth != ignore
    near = ok & (truth > best - depth)
    errors = {}
    for k, pred in predictions.items():
        pred = np.asarray(pred, float)
        relevant = ok & ((truth > best - depth) | (pred > best - depth))
        if not relevant.any():
            errors[k] = dict(rms=float("inf"), offset=float("nan"), offset_error=float("nan"),
                             corrected=float("inf"))
            continue
        error = pred[relevant] - truth[relevant]
        if near.any():
            reference = pred[near] - truth[near]
            offset = float(np.median(reference))
            offset_error = 1.2533 * float(np.std(reference)) / np.sqrt(len(reference)) if len(reference) > 1 \
                else float("nan")
        else:
            offset, offset_error = 0.0, float("nan")
        errors[k] = dict(rms=float(np.sqrt(np.mean(error ** 2))), offset=offset, offset_error=offset_error,
                         corrected=float(np.sqrt(np.mean((error - offset) ** 2))))
    return errors


def pilot_scores(predictions, truth, best, depth, ignore=None, score="rms"):
    """Each member's pilot error: `score` of pilot_errors ("rms" or "corrected")."""
    if score not in PILOT_SCORES:
        raise ValueError(f"unknown pilot score {score!r}: one of {', '.join(PILOT_SCORES)}")
    return {k: v[score] for k, v in pilot_errors(predictions, truth, best, depth, ignore=ignore).items()}


def choose_by_pilot(scores, warm, margin, warm_members=()):
    """(kept, reason): the warm network (member 0) unless another member's pilot error is lower
    by more than `margin`; without a warm one, the lowest. warm_members: the other members that
    were warm-started too (training.member_settings start: warm), named so in the reason; they are
    judged as every member other than 0 is."""
    finite = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not finite:
        raise RuntimeError("no member of this training has a pilot error")
    best = min(finite, key=finite.get)
    if warm and 0 in finite:
        others = {k: v for k, v in finite.items() if k != 0}
        if not others:
            return 0, "the warm network (no other member was scored)"
        challenger = min(others, key=others.get)
        start = "warm-started" if challenger in set(warm_members) else "random weights"
        if others[challenger] < (1.0 - margin) * finite[0]:
            return challenger, (f"member {challenger} ({start}), pilot error {others[challenger]:.3g} against "
                                f"the warm network's {finite[0]:.3g}: lower by more than {100 * margin:g}%")
        best_other = "the best from random weights" if not set(warm_members) else f"the best other, member {challenger},"
        return 0, (f"the warm network, pilot error {finite[0]:.3g}; {best_other} "
                   f"{others[challenger]:.3g} is not lower by more than {100 * margin:g}%")
    return best, f"member {best}, the lowest pilot error {finite[best]:.3g}"


def run_pilot(cfg, run, iteration, results, region_path, dataset_inputs, dataset_targets, names, evaluate, warm,
              derived_names=(), ignore=None):
    """Rank 0's pilot: the members sample their posteriors (on their ranks, and rank 0 for its
    own and any left over), the pool is evaluated once with the true likelihood (`evaluate`, all
    ranks), the members are scored and one is kept. Returns (kept, record, inputs, targets,
    derived) of the pool's evaluation, whose points the loop adds to the training set."""
    import pandas as pd

    from model.network import load_model
    from run.storage import atomic_path
    from training.audit import _predict
    from utils.mpi_utils import _get_communicator, get_size, print_master

    usable = [r for r in results if r.get("error") is None]
    rng = np.random.default_rng(member_seed(cfg.seed, iteration, 7))
    region = None
    if region_path is not None and Path(region_path).exists():
        from sampling.region import Region

        region = Region.load(Path(region_path))
    starts = pilot_starts(region, dataset_inputs, dataset_targets,
                          max(cfg.training.member_pilot_walkers, 2 * len(names)), rng)
    tasks = [dict(member=r["member"], rank=r["rank"], model_path=r["model_path"], n=cfg.training.member_pilot,
                  steps=cfg.training.member_pilot_steps, walkers=cfg.training.member_pilot_walkers,
                  seed=member_seed(cfg.seed, iteration, 1000 + r["member"]), starts=starts,
                  metadata_path=str(run.run_dir / "metadata.json"),
                  region_path=None if region is None else str(region_path)) for r in usable]
    remote = {t["rank"]: t for t in tasks if t["rank"]}
    comm = _get_communicator() if get_size() > 1 else None
    if comm is not None:
        dispatch_pilot(comm, remote, evaluate=True)
    drawn = [sample_on_master(t) for t in tasks if not t["rank"]]
    if comm is not None and remote:
        drawn += [receive(comm, rank, PILOT_RESULT_TAG) for rank in remote]
    failed = [d for d in drawn if d.get("error") is not None or not len(d.get("points", []))]
    drawn = sorted((d for d in drawn if d.get("error") is None and len(d.get("points", []))), key=lambda d: d["member"])
    for d in failed:
        print_master(f"   member {d['member']} could not be sampled for the pilot: {d.get('error') or 'no points'}")
    if not drawn:
        raise RuntimeError("no member of this training could be sampled for the pilot: "
                           + "; ".join(f"{d['member']}: {d.get('error') or 'no points'}" for d in failed))
    points = np.concatenate([d["points"] for d in drawn]).astype(np.float32)
    member_of = np.concatenate([np.full(len(d["points"]), d["member"]) for d in drawn])
    print_master(f"Members' pilot: {len(points)} points of {len(drawn)} members' posteriors "
                 f"({cfg.training.member_pilot} each) evaluated with the true likelihood")
    inputs, targets, derived = evaluate(points)
    truth = np.asarray(targets, float).ravel()
    models = {r["member"]: load_model(r["model_path"]) for r in usable if r["member"] in set(member_of.tolist())}
    predictions = {k: _predict(m, inputs) for k, m in models.items()}
    known = np.isfinite(truth) & (True if ignore is None else truth != ignore)
    best = max(float(np.max(dataset_targets)), float(truth[known].max()) if known.any() else -np.inf)
    depth = cfg.training.member_pilot_depth or msre_scale(cfg.training.sigma_level, len(names))
    score = cfg.training.member_pilot_score
    errors = pilot_errors(predictions, truth, best, depth, ignore=ignore)
    scores = {k: v[score] for k, v in errors.items()}
    kept, reason = choose_by_pilot(scores, warm, cfg.training.member_margin,
                                   warm_members=[r["member"] for r in results
                                                 if str(r.get("start", "")).startswith("warm (")])
    own = {k: (float(np.mean(predictions[k][(member_of == k) & known] - truth[(member_of == k) & known]))
               if np.any((member_of == k) & known) else None) for k in predictions}
    for r in results:
        e = errors.get(r["member"], {})
        r["pilot_error"] = scores.get(r["member"])
        r["pilot_rms"] = e.get("rms")
        r["pilot_offset"] = e.get("offset")
        r["pilot_offset_error"] = e.get("offset_error")
        r["pilot_own_bias"] = own.get(r["member"])
    record = dict(iteration=iteration, kept=kept, reason=reason, warm=warm, choice="pilot", pilot_score=score,
                  kept_offset=errors[kept]["offset"], kept_offset_error=errors[kept]["offset_error"],
                  pilot_points=int(len(points)), pilot_per_member=cfg.training.member_pilot, pilot_depth=depth,
                  best=best, margin=cfg.training.member_margin, failed=[d["member"] for d in failed],
                  members=[{k: v for k, v in r.items() if k not in ("inputs", "targets")} for r in results])
    average = None
    method = getattr(cfg.training, "member_combine_method", getattr(cfg.training, "member_combine", "keep"))
    if method in ("weighted", "auto"):                    # auto: weighted, since the pilot runs
        record["combine"], average = combine_candidate(
            predictions, truth, best, depth, scores, kept, cfg.training.member_combine_within,
            cfg.training.member_combine_margin, score=score, ignore=ignore)
        record["combine"]["sampled"] = getattr(cfg.training, "member_combine_sampled", "kept")
    members_dir = run.trained_models_dir / "members"
    with atomic_path(members_dir / f"members_it_{iteration}.json") as temporary:
        Path(temporary).write_text(json.dumps(record, indent=1) + "\n")
    frame = pd.DataFrame(np.asarray(inputs, float), columns=names)
    frame["member"] = member_of
    frame["loglkl"] = truth
    derived = np.asarray(derived, float).reshape(len(frame), -1)
    for j, name in enumerate(derived_names):
        frame[f"derived:{name}"] = derived[:, j]
    for k, pred in predictions.items():
        frame[f"pred_member{k}"] = pred
    if average is not None:
        frame["pred_average"] = average
    with atomic_path(members_dir / f"pilot_it_{iteration}.csv") as temporary:
        frame.to_csv(temporary, index=False)
    print_master(pilot_line(scores, errors, own, warm, score, reason))
    print_master(f"   the kept network's offset at the pilot's points: {errors[kept]['offset']:+.3g} "
                 f"+- {errors[kept]['offset_error']:.2g} (a constant: it shifts the evidence, not the posterior)")
    if "combine" in record:
        print_master(combine_line(record["combine"], kept))
    return kept, record, inputs, targets, derived


# ---- Averaging the members (training.member_combine: weighted; docs/members.md) ----
# The members' average, weighted by 1 / pilot error^2 over the members whose pilot error is
# within `within` times the lowest, is one more candidate of the pilot: it is scored at the pool's
# points as the members are, and network N is the average only if its pilot error is lower than
# the kept member's by more than `margin`. The cut alone does not protect a member that has learnt
# more than the others: on 22 axion runs with 12 members the warm member was 1.5-2 times better
# than the others late in the boosts, the pilot errors understated that, and the average was worse
# than the kept member at 32 of 185 networks (docs/members.md). The kept member stays the one the
# next training starts from.

def combine_candidate(predictions, truth, best, depth, scores, kept, within, margin, score="corrected",
                      ignore=None):
    """(combine record, prediction): the members' average as one more candidate of the pilot.
    Its weights are combine_weights(scores, within); it is scored at the pool's points as the
    members are (pilot_errors, `score`), and it is used (record["used"]) only if its pilot error is
    lower than the kept member's by more than `margin` (a fraction), as a member from random
    weights replaces the warm one (choose_by_pilot). prediction is the average's ln L at the pool's
    points, or None when fewer than two members are within the cut."""
    weights = combine_weights(scores, within)
    record = dict(method="weighted", within=float(within), margin=float(margin),
                  weights={str(k): w for k, w in weights.items()}, kept_pilot_error=float(scores[kept]),
                  used=False)
    if len(weights) < 2:
        record["reason"] = f"only member {next(iter(weights))} is within {within:g} times the lowest pilot error"
        return record, None
    prediction = sum(w * np.asarray(predictions[k], float) for k, w in weights.items())
    error = pilot_errors({"average": prediction}, truth, best, depth, ignore=ignore)["average"]
    record.update(pilot_error=float(error[score]), offset=error["offset"], offset_error=error["offset_error"])
    record["used"] = bool(error[score] < (1.0 - margin) * scores[kept])
    record["reason"] = (f"its pilot error {error[score]:.3g} is {'' if record['used'] else 'not '}lower than the "
                        f"kept member's {scores[kept]:.3g} by more than {100 * margin:g}%")
    return record, prediction


def combine_weights(scores, within):
    """{member: weight}: 1 / score^2, normalised, over the members with a finite score at most
    `within` times the lowest; the others are left out. A lowest score of 0 gives that member alone."""
    finite = {int(k): float(v) for k, v in scores.items() if np.isfinite(v)}
    if not finite:
        raise RuntimeError("no member of this training has a pilot error")
    lowest = min(finite.values())
    if lowest <= 0.0:
        return {min(k for k, v in finite.items() if v == lowest): 1.0}
    chosen = {k: 1.0 / v ** 2 for k, v in finite.items() if v <= within * lowest}
    total = sum(chosen.values())
    return {k: chosen[k] / total for k in sorted(chosen)}


def combine_line(combine, kept):
    """The log line of the members' average (a combine_candidate record): its weights and whether
    network N is the average."""
    weights = combine["weights"]
    if len(weights) < 2:
        return f"   Members not averaged: {combine['reason']}; the network is the kept member {kept}"
    shares = ", ".join(f"{k} {float(w):.3f}" for k, w in sorted(weights.items(), key=lambda kv: int(kv[0])))
    head = (f"   Members' average ({len(weights)} within {combine['within']:g} times the lowest pilot error, "
            f"weights 1/pilot^2: {shares}): ")
    if combine["used"]:
        sampled = ("; the loop samples the kept member, the average is saved as the network"
                   if combine.get("sampled") == "kept" else "")
        return head + f"used, {combine['reason']}; the next training starts from the kept member {kept}" + sampled
    return head + f"not used, {combine['reason']}; the network is the kept member {kept}"


def ensemble_model(model_paths, weights):
    """One flat Keras graph whose output is sum_k weights[k] * member k's output: every member's
    layers copied under `member<k>_` with their weights (run/combine.py `rebuild`, as `client.py
    combine` builds its networks), so that the consumers of a saved network (the surrogate, the
    profile code's double-precision copy, the export) take it as they take one network.
    model_paths and weights are {member: path} and {member: weight}."""
    import tensorflow as tf

    from model.network import load_model
    from run.combine import rebuild

    members = sorted(int(k) for k in weights)
    first = load_model(model_paths[members[0]])
    x = tf.keras.Input(shape=first.inputs[0].shape[1:], name="parameters")
    scaled = []
    for k in members:
        out = rebuild(load_model(model_paths[k]), x, f"member{k}_")
        scaled.append(tf.keras.layers.Rescaling(float(weights[k]), name=f"member{k}_weight")(out))
    out = scaled[0] if len(scaled) == 1 else tf.keras.layers.Add(name="member_average")(scaled)
    return tf.keras.Model(x, out, name="member_average")


def averaged(record):
    """The averaged members' weights of a members_it_N.json record, or None when network N is one
    member (no average, one member within the cut, or an average the pilot did not find better)."""
    combine = (record or {}).get("combine")
    if not combine or not combine.get("used") or len(combine.get("weights", {})) < 2:
        return None
    return {int(k): float(w) for k, w in combine["weights"].items()}


def warm_source(trained_models_dir, iteration):
    """The network a training after network `iteration` starts from (and reads its background
    from): network `iteration` itself, or its kept member when network `iteration` is the members'
    average, which no training can start from."""
    trained_models_dir = Path(trained_models_dir)
    network = trained_models_dir / f"model_it_{iteration}.keras"
    path = trained_models_dir / "members" / f"members_it_{iteration}.json"
    if not path.exists():
        return network
    record = json.loads(path.read_text())
    if averaged(record) is None:
        return network
    return trained_models_dir / "members" / f"model_it_{iteration}_member{int(record['kept'])}.keras"


def sampled_member(record):
    """The kept member the loop samples in place of network N (member_combine_sampled: kept), or
    None when the loop samples network N itself (one member, or an average it samples)."""
    if averaged(record) is None or record["combine"].get("sampled") != "kept":
        return None
    return int(record["kept"])


def sampled_source(trained_models_dir, iteration):
    """The network the loop samples at iteration `iteration` (its tempered chain, the boost's
    search and draws, a continued run's acquisition): network `iteration`, or its kept member when
    network `iteration` is an average saved only (member_combine_sampled: kept)."""
    trained_models_dir = Path(trained_models_dir)
    path = trained_models_dir / "members" / f"members_it_{iteration}.json"
    member = sampled_member(json.loads(path.read_text())) if path.exists() else None
    if member is None:
        return trained_models_dir / f"model_it_{iteration}.keras"
    return trained_models_dir / "members" / f"model_it_{iteration}_member{member}.keras"


def network_is_average(trained_models_dir, iteration):
    """Whether network `iteration` is its members' average: its pilot record's average is used."""
    path = Path(trained_models_dir) / "members" / f"members_it_{iteration}.json"
    return path.exists() and averaged(json.loads(path.read_text())) is not None


def audit_replaced(trained_models_dir, iteration):
    """After the audit (acquisition.audit with member_combine_sampled: kept) fine-tuned network
    `iteration`'s kept member, the network the loop samples, and saved it over the average:
    network `iteration` is now that member, so its record says the average is not used (and why).
    The audit's points are trained into that member alone, and an average of it with members that
    have not seen them is not what the pilot scored. Returns True when there was an average."""
    from run.storage import atomic_path

    path = Path(trained_models_dir) / "members" / f"members_it_{iteration}.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if averaged(record) is None:
        return False
    record["combine"].update(used=False, audit=True,
                             reason=record["combine"]["reason"] + "; then the audit fine-tuned the kept member, "
                                    "which is the network")
    with atomic_path(path) as temporary:
        Path(temporary).write_text(json.dumps(record, indent=1) + "\n")
    return True


def pilot_line(scores, errors, own, warm, score, reason):
    """The log line of a pilot: every member's score, with its offset when the score removes it."""
    def member(k):
        text = f"{k}{' (warm)' if (k == 0 and warm) else ''} {scores[k]:.3g}"
        notes = []
        if score == "corrected" and np.isfinite(errors[k]["offset"]):
            notes.append(f"offset {errors[k]['offset']:+.2f}, rms {errors[k]['rms']:.3g}")
        if own.get(k) is not None:
            notes.append(f"own points {own[k]:+.2f}")
        return text + (f" ({'; '.join(notes)})" if notes else "")
    what = " (the rms without each member's offset)" if score == "corrected" else ""
    return "Members' pilot errors: " + "; ".join(member(k) for k in sorted(scores)) + f"{what}. Kept: {reason}"


def load_pilot(run_dir, iteration, names, derived_names=()):
    """(inputs, targets, derived) of pilot_it_N.csv: the pilot's points with a finite true value,
    which a continued run adds to the training set of a saved network N as the pilot did."""
    import pandas as pd

    frame = pd.read_csv(Path(run_dir) / "trained_models" / "members" / f"pilot_it_{iteration}.csv")
    if any(n not in frame for n in list(names) + ["loglkl"]):
        raise ValueError(f"pilot_it_{iteration}.csv: not the run's parameters and loglkl")
    derived = np.full((len(frame), len(derived_names)), np.nan)
    for j, name in enumerate(derived_names):
        if f"derived:{name}" in frame:
            derived[:, j] = frame[f"derived:{name}"].to_numpy(float)
    keep = np.isfinite(frame["loglkl"].to_numpy(float))       # as the acquisition adds its points
    return frame[list(names)].to_numpy(float)[keep], frame["loglkl"].to_numpy(float)[keep], derived[keep]
