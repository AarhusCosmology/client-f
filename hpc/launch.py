"""CLiENT with an explicit numerical domain, under MPI.

    mpirun -n N python launch.py runs/RUN/domain_bounds.json <client.py arguments>

    ... launch.py runs/RUN/domain_bounds.json runs/RUN/client.yaml -n RUN -o results -i 16    (new run)
    ... launch.py runs/RUN/domain_bounds.json results/<timestamp>_RUN -i 2                     (continue)

What it adds to client.py:

  * the training box is the explicit domain of the json file (domain.py), on every rank;
    Cobaya's prior densities are unchanged;
  * batch points are rounded to single precision before they are evaluated, so the
    coordinates stored in the training files are exactly the ones the likelihood saw;
  * a continued run must be given the domain it was started with (compared with the run's
    metadata.json), and the Boltzmann module Cobaya uses must be the one of the environment, or the
    patched classy a run's job.env asks for with CLASSPP_GUARD_DIR, or the CLASS++ build of another
    commit it asks for with CLASSPP_BUILD_DIR (boltzmann_build.py);
  * the run's settings must leave prior.n_sigma null: client.py would apply it after the domain,
    and the run would train in another box than the json file's (n_sigma_problem);
  * with CLIENT_LOAD_GROUP=G in the environment the ranks build their likelihood G at a time,
    in rank order, instead of all at once. For likelihoods whose data need far more memory
    while they are read than afterwards (HiLLiPoP's inverse covariance), where every rank
    loading together would exceed the node (loading.py). Unset or 0: all at once.

likelihood.loglkl is wrapped in one respect only: a logged error of Cobaya at a point (which
stop_at_error: false does not cover) gives -inf instead of stopping the run (refused.py).
Otherwise every true evaluation goes through CLiENT's own code. CLIENT_REFUSED_VALUE decides
whether a refused point gets a finite value and is trained on (refused.py): unset or `auto[:T]`,
from the first batch of the network's own points with more than T of them refused, a value read
off the design; `design` from the start; a number from the start. The value is written to the
run (refused_value.json), and a continued run must be given the same setting.
Rank 0 writes logs/backend_<tag>.json: module, version and file of the Boltzmann code, the
commits of CLiENT and CLASS++ (boltzmann_build.commits: CLASS++'s only when the job's settings
name it), the parameters, the effective bounds, the likelihoods and the derived parameters. It also appends
one line per batch of true evaluations to logs/evaluations_<tag>.jsonl: when, how many points,
how many came back not finite, the seconds the batch took and the range of the values. The
audit's batches take their own transport (client.audit_network) and are wrapped the same way,
with kind "audit" in their lines. A failure to write that journal never stops the run.
Each line has rank 0's number of memory mappings, and once that is above 0.9 of the kernel's limit
the launcher ends the job after the acquisition CLiENT has just committed, to be continued in a new
job (mappings.py; CLIENT_MAPPINGS_STOP changes the share, 0 never stops). With CLIENT_REFUSED_AUDIT=1
a network's audit with more than T of its calls refused switches an automatic refused value on as
well (refused.py).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

HERE = Path(__file__).resolve().parent
CLIENT_REPO = os.environ.get("CLIENT_REPO", str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, CLIENT_REPO)
sys.path.insert(0, str(HERE))
# runs/ and logs/ of the jobs: this folder, or the folder of a site that keeps its own beside CLiENT (README.md)
LOGS = Path(os.environ.get("CLIENT_HPC_DIR") or HERE) / "logs"
comm = MPI.COMM_WORLD
rank = comm.rank


def n_sigma_problem(target, domain_file):
    """Why the launcher does not start the run `target` with its settings, or None. The settings
    are the YAML given for a new run, or the one in the run directory of a continued run.

    client.py applies a prior.n_sigma that is not null (likelihood.restrict_prior_bounds) after
    build() below has applied the box of the domain file. The run would then train in the box of
    ref +- n_sigma * scale and not in the domain file's, while logs/backend_<job>.json, written in
    build(), records the domain file's."""
    import yaml

    target = Path(target)
    for file in [target] if target.is_file() else sorted(target.glob("*.yaml")) + sorted(target.glob("*.yml")):
        try:
            settings = yaml.safe_load(file.read_text())
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue                                          # CLiENT says what is wrong with a file it cannot read
        prior = settings.get("prior") if isinstance(settings, dict) else None
        n_sigma = prior.get("n_sigma") if isinstance(prior, dict) else None
        if n_sigma is not None:
            return (f"[launch] {file}: prior.n_sigma is {n_sigma!r}; under the launcher it must be null. client.py applies it "
                    f"after the launcher has applied the box of {domain_file}: the run would train in the box of "
                    "ref +- n_sigma * scale, not in the domain file's, and logs/backend_<job>.json would record a box the run "
                    "does not have. "
                    + ("Set it to null: the training box is the domain file's." if target.is_file() else
                       "The run was started with it, so its box is not this domain file's (compare its metadata.json)."))
    return None


if len(sys.argv) < 3:
    raise SystemExit(__doc__)
DOMAIN_FILE = Path(sys.argv.pop(1))
TARGET = Path(sys.argv[1])
# Before anything is imported or built. Every rank reads the same file and stops; rank 0 says why.
problem = n_sigma_problem(TARGET, DOMAIN_FILE)
if problem:
    raise SystemExit(problem if rank == 0 else 1)

import client  # noqa: E402
from domain import apply_domain, read_domain  # noqa: E402
from loading import build_in_turn  # noqa: E402
from refused import (PENDING_FILE, audit_decides, audit_tally, automatic_step, continued, design_value,  # noqa: E402
                     read_record, refuse_logged_errors, setting_text, switch_held, write_record)
import mappings  # noqa: E402
from boltzmann_build import commits, location_problem  # noqa: E402
from run.run import Run  # noqa: E402
from utils import mpi_utils  # noqa: E402

BOUNDS = read_domain(DOMAIN_FILE)
original_build = client.build_likelihood
original_evaluate = client.broadcast_and_evaluate
original_evaluate_checked = mpi_utils.broadcast_and_evaluate_checked
original_from_args = Run.from_args.__func__
original_write_run_index = client.write_run_index
state = {}
# One tag for every rank: the ranks find the design's refused value in a file named after it.
TAG = comm.bcast(os.environ.get("SLURM_JOB_ID", time.strftime("%Y%m%d_%H%M%S")) if rank == 0 else None, root=0)
VALUE_FILE = LOGS / f"refused_value_{TAG}.json"


def from_args(cls, args):
    """CLiENT's own run set-up (rank 0 only), noting where the run is."""
    run = original_from_args(cls, args)
    state["run_dir"] = Path(run.run_dir)
    return run


def continued_refused_value(truth):
    """A continued run keeps the refused value it was started with (its refused_value.json), and an
    automatic one that has not switched it on goes on waiting (refused_value_pending.json).
    Runs started before these files existed have neither and are taken at the given number.
    CLiENT's recovery and rewind have run before this (rank 0, client.main): when they set aside
    the training set that holds the batch that switched the value on, the run waits again, as a
    branch made before that batch does. Rank 0 moves the record to RUN/interrupted/."""
    if not TARGET.is_dir():
        return                                                 # a new run
    record = read_record(TARGET / "refused_value.json")
    if record is not None and not switch_held(record, TARGET):
        if rank == 0:
            aside = TARGET / "interrupted" / f"refused_value-{time.strftime('%Y%m%d_%H%M%S')}.json"
            aside.parent.mkdir(exist_ok=True)
            (TARGET / "refused_value.json").replace(aside)
            print(f"[launch] the batch that switched the refused value on ({record['switched']['stage']}) is no longer "
                  f"in the run (a recovery or a rewind set it aside): its record is moved to {aside.relative_to(TARGET)}, "
                  "and refused points are left out until a batch switches the value on again", flush=True)
        record = None
    try:
        value, state["pending"] = continued(truth.refused_setting, record, read_record(TARGET / PENDING_FILE))
    except RuntimeError as error:
        raise RuntimeError(f"{TARGET}: {error}") from None
    if value is not None:
        truth.set_refused_value(value)


def boltzmann(truth):
    """(name, module file, version) of the Boltzmann code the Cobaya model evaluates with."""
    found = []
    for name, theory in truth.cobaya_model.theory.items():
        root = name.split(".")[0]
        module = sys.modules.get(root)
        if root in ("classy", "camb") and module is not None:
            entry = (root, getattr(module, "__file__", "?"), getattr(module, "__version__", "?"))
            if entry not in found:
                found.append(entry)
    return found


def build(*args, **kwargs):
    truth = build_in_turn(comm, lambda: original_build(*args, **kwargs), label="[launch]")   # CLIENT_LOAD_GROUP
    apply_domain(truth, BOUNDS)
    refuse_logged_errors(truth, rank, value_file=VALUE_FILE)   # a Cobaya logged error at a point: -inf (refused.py)
    continued_refused_value(truth)
    codes = boltzmann(truth)
    for name, file, _ in codes:             # the env's build, or the CLASS++ build a run asks for
        problem = location_problem(name, file)
        if problem:
            raise RuntimeError(problem)
    if TARGET.is_dir() and (TARGET / "metadata.json").exists():
        saved = {p["name"]: (p["lower"], p["upper"]) for p in json.loads((TARGET / "metadata.json").read_text())["parameters"]}
        for name, (lo, hi) in truth.prior_bounds.items():
            if name not in saved or not np.allclose(saved[name], (lo, hi), rtol=1e-6, atol=0):
                raise RuntimeError(f"{TARGET} was started with another domain for {name}: {saved.get(name)} against {(lo, hi)}")
    state["truth"] = truth
    state["audit_decides"] = audit_decides()           # CLIENT_REFUSED_AUDIT (refused.py); read on every rank, so all stop on a bad one
    state["mappings_stop"] = mappings.stop_share()     # CLIENT_MAPPINGS_STOP (mappings.py)
    if rank == 0:
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f"backend_{TAG}.json").write_text(json.dumps(dict(
            target=str(TARGET), domain=str(DOMAIN_FILE), ranks=comm.size, host=MPI.Get_processor_name(),
            boltzmann=[dict(name=n, file=f, version=v) for n, f, v in codes], **commits(CLIENT_REPO),
            likelihoods=list(truth.cobaya_model.likelihood), parameter_names=truth.param_names,
            effective_bounds=truth.prior_bounds, derived_names=list(truth.derived_names),
            schedule=os.environ.get("CLIENT_MPI_SCHEDULE", "(default)"),
            refused_value=truth.refused_value, refused_setting=setting_text(truth.refused_setting),
            refused_audit=state["audit_decides"], mappings_limit=mappings.limit(),
            mappings_stop=state["mappings_stop"]), indent=2))
        print(f"[launch] domain {DOMAIN_FILE}: {truth.ndim} parameters; Boltzmann code: "
              + ", ".join(f"{n} {v}" for n, _, v in codes), flush=True)
        setting = truth.refused_setting
        if truth.refused_value is not None:
            print(f"[launch] a point the likelihood refuses gets the value {truth.refused_value:g} and is trained on "
                  f"(CLIENT_REFUSED_VALUE={setting_text(setting)})", flush=True)
        elif setting[0] == "design":
            VALUE_FILE.unlink(missing_ok=True)
            print(f"[launch] a point the likelihood refuses gets a value taken from the design (the {setting[1]:g} "
                  "quantile of its finite values) and is trained on (CLIENT_REFUSED_VALUE=design)", flush=True)
        elif "pending" in state and state["pending"] is None:
            print(f"[launch] {TARGET} has no {PENDING_FILE}, as runs started before CLIENT_REFUSED_VALUE=auto: "
                  "a point the likelihood refuses stays -inf and is left out of training", flush=True)
        else:
            VALUE_FILE.unlink(missing_ok=True)
            print(f"[launch] a point the likelihood refuses is left out of training until a batch of the network's own "
                  f"points has more than {setting[1]:g} of them refused; from then on it gets a value taken from the "
                  "design (the median of its finite values) and is trained on "
                  f"(CLIENT_REFUSED_VALUE={setting_text(setting)}"
                  + (f", {state['pending']['value']:g} in {PENDING_FILE})" if state.get("pending") else ")"), flush=True)
            if state["audit_decides"]:
                print(f"[launch] a network's audit with more than {setting[1]:g} of its calls refused switches that value "
                      "on as well, at the first batch after it (CLIENT_REFUSED_AUDIT=1)", flush=True)
        if state["mappings_stop"] and mappings.limit() is not None:
            print(f"[launch] the job stops after an acquisition once rank 0 holds more than {state['mappings_stop']:g} of "
                  f"the {mappings.limit()} memory mappings the kernel allows (CLIENT_MAPPINGS_STOP; mappings.py)", flush=True)
    return truth


def single_precision_in_box(samples):
    bounds = np.array(list(state["truth"].prior_bounds.values()), float)
    lo = bounds[:, 0].astype(np.float32)
    hi = bounds[:, 1].astype(np.float32)
    lo = np.where(lo.astype(float) < bounds[:, 0], np.nextafter(lo, np.float32(np.inf)), lo)
    hi = np.where(hi.astype(float) > bounds[:, 1], np.nextafter(hi, np.float32(-np.inf)), hi)
    return np.clip(np.asarray(samples, dtype=np.float32), lo, hi).astype(float)


def evaluate(samples, evaluator, **dispatch):
    if rank == 0:
        samples = single_precision_in_box(samples)
    started = time.time()
    result = original_evaluate(samples, evaluator, **dispatch)        # dispatch: group (acquisition.fast_slow)
    if rank == 0:
        result = refused_value_from_design(result)
        result = refused_value_switch(result)
        journal(started, result)
    return result


def evaluate_checked(samples, evaluator, width):
    """The audit's batches. The design has been evaluated before any of them, so the refused
    value is settled (refused_value_from_design)."""
    if rank == 0:
        samples = single_precision_in_box(samples)
    started = time.time()
    points, values, errors = original_evaluate_checked(samples, evaluator, width)
    if rank == 0:
        truth = state["truth"]
        if state.get("audit_decides") and truth.refused_value is None and state.get("pending"):
            # CLIENT_REFUSED_AUDIT=1: counted here, decided at the next batch, when this audit is complete (refused.py)
            audit_tally(state.setdefault("audits", {}), getattr(getattr(truth, "_client_calls", None), "stage", None),
                        np.asarray(values, float))
        journal(started, (points, values), kind="audit")
    return points, values, errors


def refused_value_from_design(result):
    """With CLIENT_REFUSED_VALUE=design the first evaluation of a new run, its design, sets the
    value: here, on rank 0, before CLiENT sees the result. The design's own refused points
    came back as -inf and get the value now; the other ranks read it from VALUE_FILE at their
    next refused point. Either way the value is written to the run once, for a continuation."""
    truth = state["truth"]
    record = None
    if isinstance(truth.refused_setting, tuple) and truth.refused_setting[0] == "design" and truth.refused_value is None:
        values = np.array(result[1], dtype=float)                 # a copy, in the shape CLiENT expects
        targets = values.reshape(len(values), -1)[:, 0]           # as split_evaluations reads them
        value, raw = design_value(targets, truth.refused_setting[1])
        refused = ~np.isfinite(targets)
        record = dict(value=value, setting=os.environ["CLIENT_REFUSED_VALUE"], quantile=truth.refused_setting[1],
                      quantile_value=raw, design_points=int(len(targets)), design_refused=int(refused.sum()),
                      design_best=float(targets[~refused].max()), design_worst=float(targets[~refused].min()), job=TAG)
        targets[refused] = value
        truth.set_refused_value(value)
        write_record(VALUE_FILE, record)
        print(f"[launch] refused value set from the design: {value:g} (the {record['quantile']:g} quantile of its "
              f"{len(targets) - record['design_refused']} finite values is {raw:.6g}; best {record['design_best']:.6g}, worst "
              f"{record['design_worst']:.6g}); {record['design_refused']} refused design points carry it", flush=True)
        result = (result[0], values)
    elif truth.refused_value is not None and "recorded" not in state:
        record = dict(value=truth.refused_value, setting=os.environ.get("CLIENT_REFUSED_VALUE"), job=TAG)
    run_dir = state.get("run_dir")
    if record is not None and run_dir is not None and run_dir.is_dir() and not (run_dir / "refused_value.json").exists():
        write_record(run_dir / "refused_value.json", record)
    state["recorded"] = True
    return result


def refused_value_switch(result):
    """CLIENT_REFUSED_VALUE=auto, the default (refused.py), on rank 0 before CLiENT sees the result. A
    new run's design leaves the value pending (refused_value_pending.json, read off the design as
    `design` reads it) and its own refused points -inf. The first acquisition or boost batch with
    more than the threshold refused switches it on: that batch's refused points get it here, the
    other ranks read it from VALUE_FILE at their next refused point, as with `design`, and the run
    keeps it (refused_value.json)."""
    truth = state["truth"]
    stage = getattr(getattr(truth, "_client_calls", None), "stage", None)
    values = np.array(result[1], dtype=float)                 # a copy, in the shape CLiENT expects
    what, record = automatic_step(truth.refused_setting, truth.refused_value, state.get("pending"),
                                  "pending" not in state, stage, values, audits=state.pop("audits", None))
    run_dir = state.get("run_dir")
    if what is None:
        return result
    if what == "pending":                                     # a new run's design
        state["pending"] = record
        if record is None:
            print("[launch] the design has no finite value to read a refused value off: a point the likelihood refuses "
                  "stays -inf and is left out of training", flush=True)
            return result
        record["job"] = TAG
        if run_dir is not None and run_dir.is_dir():
            write_record(run_dir / PENDING_FILE, record)
        print(f"[launch] refused value read off the design and kept back: {record['value']:g} (the median of its "
              f"{record['design_points'] - record['design_refused']} finite values is {record['quantile_value']:.6g}); "
              f"{record['design_refused']} refused design points are left out", flush=True)
        return result
    record["switched"]["job"] = TAG                           # a switch: `values` carry the value
    truth.set_refused_value(record["value"])
    write_record(VALUE_FILE, record)
    if run_dir is not None and run_dir.is_dir():
        write_record(run_dir / "refused_value.json", record)
    done = record["switched"]
    included = f"those of {done['applied_at']} included" if "applied_at" in done else "these included"
    print(f"[launch] {done['refused']} of the {done['points']} points of {done['stage']} refused ({done['share']:.1%}, more "
          f"than {record['threshold']:g}): from now on a refused point gets {record['value']:g} and is trained on, "
          f"{included} (CLIENT_REFUSED_VALUE=auto" + (", CLIENT_REFUSED_AUDIT=1)" if "applied_at" in done else ")"), flush=True)
    return (result[0], values)


def memory_regions():
    """Memory mappings of this process (rank 0, which trains and samples), or None where
    /proc is not there (mappings.py, with what they are and why a job stops near their limit)."""
    return mappings.regions()


def write_run_index(run_dir):
    """CLiENT's own index of the run, which it writes when an acquisition is committed: the one place where a
    job can end with nothing to do again. There the launcher stops a job whose mappings are near the kernel's
    limit (mappings.py), before a later training fails at it."""
    original_write_run_index(run_dir)
    reason = mappings.problem(memory_regions(), mappings.limit(), state.get("mappings_stop"))
    if reason:
        raise mappings.MappingLimit(
            f"[launch] {reason}:\n    ... launch.py {DOMAIN_FILE} {state.get('run_dir') or run_dir} <-i N>")


def journal(started, result, kind=None):
    """One line per batch of true evaluations (see the module text); never raises."""
    try:
        values = np.asarray(state["truth"].split_evaluations(result[1])[0], float)   # as the loop reads them
        finite = values[np.isfinite(values)]
        not_finite = int(len(values) - len(finite))
        floor = state["truth"].refused_value           # refused points carry this value when it is set
        refused = int(np.count_nonzero(finite == floor)) if floor is not None else 0
        finite = finite[finite != floor] if floor is not None else finite
        state["batch"] = state.get("batch", 0) + 1
        line = dict(batch=state["batch"], kind=kind,
                    stage=getattr(getattr(state["truth"], "_client_calls", None), "stage", None), started=started, seconds=time.time() - started, points=int(len(values)),
                    not_finite=not_finite, refused=refused, refused_value=floor, ranks=comm.size,
                    memory_regions=memory_regions(),
                    best=float(finite.max()) if len(finite) else None,       # best, median, worst: of the values the likelihood gave
                    median=float(np.median(finite)) if len(finite) else None,
                    worst=float(finite.min()) if len(finite) else None)
        with open(LOGS / f"evaluations_{TAG}.jsonl", "a") as handle:
            handle.write(json.dumps(line) + "\n")
    except Exception as error:                                   # diagnostics must not cost a run
        print(f"[launch] evaluation journal not written: {error!r}", flush=True)


client.build_likelihood = build
client.broadcast_and_evaluate = evaluate
mpi_utils.broadcast_and_evaluate_checked = evaluate_checked       # client.audit_network reads it when called
Run.from_args = classmethod(from_args)
client.write_run_index = write_run_index                         # rank 0 only calls it
client.main()
