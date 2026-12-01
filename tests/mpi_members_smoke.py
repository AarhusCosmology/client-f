"""training.members in the main loop (training/members.py), on the analytic Gaussian example with
boosts from network 1, so that networks 0 and 1 are the tempered phase's and 2 and 3 are trained
on boost points:

0. the messages alone: a task of 18 MB (a real training set) reaches its member rank;
1. three ranks, members: 3: networks 0 and 1 are trained once (no member file); from network 2
   on, members 1 and 2 train on ranks 1 and 2 while rank 0 trains its own, every network's three
   members are saved with their record, and the training phase lists them;
2. one process, members: 3: the two extra members train on rank 0 after its own;
3. members: 1 against no members key, one process each: the same training sets, bit for bit;
4. three ranks, members: 3 with member_pilot: each member's posterior points are evaluated
   once with the true likelihood, the choice is by them, and they join the next training set; the
   members' average is scored with them (training.member_combine: auto, the default);
5. one process, the same;
6. a pilot run stopped after its first training and continued: the pilot's points are added
   to the continued run's training set again;
7. three ranks, the pilot with member_combine: weighted (the cut opened so that all three are
   candidates): the average is scored at the pilot's points and its verdict recorded; where the
   pilot finds it better network N is the average, otherwise the kept member;
8. the same with the verdict forced to "used" (FORCE_AVERAGE) and the average sampled by the loop
   (member_combine_sampled: average): network N is one flat network
   equal to the weighted sum of the member files, and the next training starts from the kept member;
9. the forced average stopped after its first average and continued: the continued run samples
   the saved average and starts its next training from the kept member;
10. the forced average with member_combine_sampled: kept (the default): network N is the saved average, and the
   boost drawn after it is drawn from its kept member;
11. the same stopped after its first average and continued: the continued run loads the kept
   member, not the saved average, for its boost;
12. the same with acquisition.audit finding nothing: network N is the saved average;
13. with the audit fine-tuning the kept member: network N is that member, saved over the average,
   its record says so, and the boost is drawn from it;
14. with the audit's posterior pilot adding points and fine-tuning nothing: network N stays the
   saved average;
15. three ranks, members: 4 with training.member_settings (a held rate, the prior box's input scale,
   a warm-started member with its own weight decay), member_epochs_limit and weight_decay: every
   member is trained with its settings (the fourth on rank 0), its record and the log say so, the
   prior-scaled member's normalisation holds the prior box's moments, the held member's rate is
   held, no member from random weights runs past the limit, and rank 0 is decayed in its
   warm-started trainings only (one log line each).

Run by itself (it starts mpiexec): python tests/mpi_members_smoke.py
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # run.layout for the checks of the training sets
MPI = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", ""))]


def run(arguments, ranks=1, timeout=900, script=None):
    launcher = [*MPI, "-n", str(ranks), sys.executable] if ranks > 1 else [sys.executable]
    result = subprocess.run([*launcher, str(script or ROOT / "client.py"), *map(str, arguments)], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                                     TF_NUM_INTRAOP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3"))
    if result.returncode != 0:
        raise AssertionError(f"exit {result.returncode}\n{result.stdout[-6000:]}")
    return result.stdout


BOOST = dict(n=24, start_iteration=1, walkers=32, cool_steps=50, steps=200, components=1)
TEMPERED, BOOSTED = (0, 1), (2, 3)      # the networks of the tempered phase, and those trained on boost points


def config(d, name, audit=None, **training):
    cfg = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
    cfg["likelihood"]["input"] = str(ROOT / "docs/site/examples/gaussian_likelihood.yaml")
    cfg["training"].update({"n_epochs": 4, **training})
    cfg["acquisition"]["boost"] = dict(BOOST)
    if audit is not None:
        cfg["acquisition"]["audit"] = dict(audit)
    cfg["convergence"]["max_iterations"] = 4
    path = d / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def only_run(directory):
    (run_dir,) = Path(directory).iterdir()
    return run_dir


def check_tempered_once(run_dir):
    """The tempered phase's networks are trained once: no member file, no pilot."""
    for n in TEMPERED:
        assert (run_dir / "trained_models" / f"model_it_{n}.keras").exists(), n
        assert not list((run_dir / "trained_models/members").glob(f"*_it_{n}*")), n
        assert not list((run_dir / "training_history").glob(f"history_it_{n}_member*")), n


def check_members(run_dir, networks, log):
    check_tempered_once(run_dir)
    for n in networks:
        record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
        assert [m["member"] for m in record["members"]] == [0, 1, 2], record
        assert all(m.get("error") is None for m in record["members"]), record
        assert all(str(m.get("device")).startswith(("CPU", "GPU")) for m in record["members"]), record
        assert record["selection_points"] > 0 and record["kept"] in (0, 1, 2), record
        for m in range(3):
            assert (run_dir / "trained_models/members" / f"model_it_{n}_member{m}.keras").exists()
            assert (run_dir / "training_history" / f"history_it_{n}_member{m}.csv").exists()
        phase = json.loads((run_dir / "phases" / f"training_it_{n}.json").read_text())
        listed = json.dumps(phase)
        assert f"members_it_{n}.json" in listed and f"model_it_{n}_member2.keras" in listed, phase
    assert "Members (" in log and "Kept:" in log and "members trained on:" in log, log[-3000:]
    return record


PILOT = dict(members=3, member_pilot=12, member_pilot_steps=200, member_pilot_walkers=16)

# The pilot's verdict on the average (combine_candidate) is tested in tests/test_members.py; on the
# networks of this smoke test, four epochs on a few dozen points, it is rarely "used". These lines
# force it, so that the cases below test what follows a used average: the file, the warm start
# from the kept member, the continuation.
FORCE_AVERAGE = """import sys
sys.path.insert(0, {root!r})
import training.members
candidate = training.members.combine_candidate
def forced(*args, **kwargs):
    record, prediction = candidate(*args, **kwargs)
    if prediction is not None:
        record.update(used=True, reason="forced by tests/mpi_members_smoke.py")
    return record, prediction
training.members.combine_candidate = forced
"""

STOP_AT_ACQUISITION = """import sys
sys.path.insert(0, {root!r})
import run.storage
begin = run.storage.PhaseStore.begin
def stop(self, phase):
    if phase.startswith("acquisition_it_2"):
        raise RuntimeError("stopped after the first training with members")
    return begin(self, phase)
run.storage.PhaseStore.begin = stop
import client
client.main()
"""


def check_pilot(run_dir, networks, log, members=3):
    import pandas as pd

    check_tempered_once(run_dir)
    for n in networks:
        record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
        assert record["choice"] == "pilot" and record["kept"] in range(members), record
        # training.member_combine: auto, the default, scores the members' average wherever the pilot runs
        assert record["combine"]["method"] == "weighted", record
        assert all(np.isfinite(m["pilot_error"]) for m in record["members"]), record
        assert all(str(m.get("device")).startswith(("CPU", "GPU")) for m in record["members"]), record
        pilot = pd.read_csv(run_dir / "trained_models/members" / f"pilot_it_{n}.csv")
        assert len(pilot) == record["pilot_points"] == members * 12, (len(pilot), record)
        assert sorted(set(pilot["member"])) == list(range(members)), pilot["member"].unique()
        assert {f"pred_member{k}" for k in range(members)} <= set(pilot.columns), pilot.columns
        from run.layout import has_set, training_set

        if has_set(run_dir, n + 1):
            names = [c for c in pilot.columns if c not in ("member", "loglkl") and not c.startswith(("pred_", "derived:"))]
            data = training_set(run_dir, n + 1)[names].to_numpy(np.float32)
            rows = {r.tobytes() for r in data}
            assert all(r.tobytes() in rows for r in pilot[names].to_numpy(np.float32)), f"pilot {n} not in training set {n + 1}"
        phase = json.dumps(json.loads((run_dir / "phases" / f"training_it_{n}.json").read_text()))
        assert f"pilot_it_{n}.csv" in phase, phase
    assert "Members' pilot errors:" in log and "pilot points added" in log, log[-3000:]
    assert "Members (" not in log, log[-3000:]          # no held-out selection set with the pilot
    return record


# The cut opened so that all three members are candidates. SAMPLED: the loop samples the average
# (member_combine_sampled: average; the default, kept, is cases 10 and 11).
AVERAGE = dict(PILOT, member_combine="weighted", member_combine_within=1e6)
SAMPLED = dict(AVERAGE, member_combine_sampled="average")


def check_average(run_dir, networks, log, warm_from=None, forced=False):
    """Each network's average is recorded with the pilot's verdict (`forced`: FORCE_AVERAGE's):
    where it is used, network N is the weighted sum of its members' files; where not, network N is
    the kept member. With `warm_from`, the training after network `warm_from` warm-started (from its
    kept member: the average cannot be warm-started). Returns the networks that are averages."""
    import pandas as pd

    from model.network import load_model
    from training.audit import _predict

    used = []
    for n in networks:
        record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
        combine = record["combine"]
        weights = {int(k): w for k, w in combine["weights"].items()}
        assert sorted(weights) == [0, 1, 2] and abs(sum(weights.values()) - 1) < 1e-12, combine
        scores = {m["member"]: m["pilot_error"] for m in record["members"]}
        raw = {k: 1 / scores[k] ** 2 for k in weights}
        assert all(abs(weights[k] - raw[k] / sum(raw.values())) < 1e-12 for k in weights), (weights, scores)
        if forced:
            assert combine["used"] and "forced" in combine["reason"], combine
        else:
            assert combine["used"] == (combine["pilot_error"] < (1 - combine["margin"]) * scores[record["kept"]]), \
                combine
        pilot = pd.read_csv(run_dir / "trained_models/members" / f"pilot_it_{n}.csv")
        names = [c for c in pilot.columns if c not in ("member", "loglkl") and not c.startswith(("pred_", "derived:"))]
        x = pilot[names].to_numpy(np.float32)
        expected = sum(w * pilot[f"pred_member{k}"].to_numpy() for k, w in weights.items())
        assert np.max(np.abs(pilot["pred_average"].to_numpy() - expected)) < 1e-9
        network = load_model(run_dir / "trained_models" / f"model_it_{n}.keras")
        if combine["used"]:
            used.append(n)
            expected = sum(w * _predict(load_model(run_dir / "trained_models/members" / f"model_it_{n}_member{k}.keras"),
                                        x) for k, w in weights.items())
            assert network.name == "member_average", network.name
        else:
            expected = _predict(load_model(run_dir / "trained_models/members" /
                                           f"model_it_{n}_member{record['kept']}.keras"), x)
            assert network.name != "member_average", network.name
        assert np.max(np.abs(_predict(network, x) - expected)) < 1e-3, np.max(np.abs(_predict(network, x) - expected))
    assert "Members' average (3 within" in log, log[-3000:]
    assert "Warm start SKIPPED" not in log, log[-3000:]
    if warm_from is not None:
        assert f"from iteration {warm_from}" in log, log[-3000:]
    return used


def check_audited(run_dir, n, log):
    """acquisition.audit with member_combine_sampled: kept, the audit fine-tuning network n's kept
    member: network n is that member (saved over the average), its record says so, and the boost
    after it was drawn from it."""
    import pandas as pd

    from model.network import load_model
    from training.audit import _predict

    record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
    assert record["combine"]["used"] is False and record["combine"].get("audit") is True, record["combine"]
    assert f"the audit fine-tuned network {n}'s kept member" in log, log[-3000:]
    network = load_model(run_dir / "trained_models" / f"model_it_{n}.keras")
    assert network.name != "member_average", network.name
    boost = pd.read_csv(run_dir / "boost" / f"boost_it_{n}.csv")
    x = boost[[c for c in boost.columns if c not in ("loglkl", "predicted", "mode")]].to_numpy(np.float32)
    assert np.max(np.abs(boost["predicted"].to_numpy() - _predict(network, x))) < 1e-3


def check_sampled(run_dir, n, log, sampled="kept"):
    """Network n is the saved average, and the loop sampled `sampled`: with kept (the default of
    member_combine_sampled) the network's values recorded with the boost drawn from network n
    (boost_it_n.csv) are its kept member's, not the average's; with average the other way round."""
    import pandas as pd

    from model.network import load_model
    from training.audit import _predict

    record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
    assert record["combine"]["used"] and record["combine"]["sampled"] == sampled, record["combine"]
    member = run_dir / "trained_models/members" / f"model_it_{n}_member{record['kept']}.keras"
    network = load_model(run_dir / "trained_models" / f"model_it_{n}.keras")
    assert network.name == "member_average", network.name
    assert (f"The loop samples {member.name}" in log) == (sampled == "kept"), log[-3000:]
    boost = pd.read_csv(run_dir / "boost" / f"boost_it_{n}.csv")
    x = boost[[c for c in boost.columns if c not in ("loglkl", "predicted", "mode")]].to_numpy(np.float32)
    kept = np.max(np.abs(boost["predicted"].to_numpy() - _predict(load_model(member), x)))
    average = np.max(np.abs(boost["predicted"].to_numpy() - _predict(network, x)))
    if sampled == "kept":
        assert kept < 1e-3 < average, (kept, average)
    else:
        assert average < 1e-3 < kept, (kept, average)


MESSAGES = """import sys
sys.path.insert(0, {root!r})
import numpy as np
from mpi4py import MPI
from training import members
comm = MPI.COMM_WORLD
members.train_member = lambda task: dict(member=task["member"], rows=len(task["inputs"]), rank=comm.Get_rank())
if comm.Get_rank() == 0:
    big = np.zeros((200000, 23), np.float32)          # 18 MB, as a real training set
    members.dispatch(comm, {{1: dict(member=1, inputs=big), 2: None}})
    results = members.collect(comm, [1])
    assert results == [dict(member=1, rows=200000, rank=1)], results
    print("messages OK", flush=True)
else:
    members.serve(comm)
"""


SETTINGS = dict(members=4, member_pilot=12, member_pilot_steps=200, member_pilot_walkers=16, lr_schedule="plateau",
                lr_patience=2, lr_grace=2, lr_min=1.0e-4, n_epochs=40, weight_decay=0.01, member_epochs_limit=1.5,
                member_settings=[{"lr_hold": 6, "lr_patience": 2}, {"input_scale": "prior"},
                                 {"start": "warm", "weight_decay": 0.1}])


def check_settings(run_dir, networks, log):
    """15. every member trained with its own settings (training.member_settings)."""
    import pandas as pd
    import tensorflow as tf

    from model.network import load_model
    from training.training import schedule_epochs

    check_tempered_once(run_dir)
    limit = int(np.ceil(1.5 * schedule_epochs(1e-3, 0.3, 2, 1e-4, 2)))
    warm = 0
    bounds = json.loads((run_dir / "metadata.json").read_text())["parameters"]
    lower, upper = np.array([q["lower"] for q in bounds]), np.array([q["upper"] for q in bounds])
    for n in networks:
        record = json.loads((run_dir / "trained_models/members" / f"members_it_{n}.json").read_text())
        by = {m["member"]: m for m in record["members"]}
        assert sorted(by) == [0, 1, 2, 3] and all(m.get("error") is None for m in by.values()), record
        assert [by[k]["settings"] for k in range(4)] == [{}, *SETTINGS["member_settings"]], record
        assert by[3]["rank"] == 0, record                     # three ranks: the fourth member trains on rank 0
        warm += by[0]["start"] == "warm start"
        assert by[3]["start"] == ("warm (network N - 1)" if by[0]["start"] == "warm start" else "random weights"), by[3]
        for k in (1, 2):
            assert by[k]["start"] == "random weights" and by[k]["epochs"] <= limit, (k, by[k], limit)
        lr = pd.read_csv(run_dir / "training_history" / f"history_it_{n}_member1.csv")["learning_rate"].to_numpy()
        assert np.allclose(lr[:min(6, len(lr))], 1e-3, rtol=1e-6, atol=0.0), lr[:8]   # the CSV's float, by platform
        norm = [layer for layer in load_model(run_dir / "trained_models/members" / f"model_it_{n}_member2.keras").layers
                if isinstance(layer, tf.keras.layers.Normalization)][0]
        np.testing.assert_allclose(np.asarray(norm.mean).ravel(), (lower + upper) / 2, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(norm.variance).ravel(), (upper - lower) ** 2 / 12, rtol=1e-4)
    assert ("training.member_settings: member 1: lr_hold 6, lr_patience 2, at most "
            f"{limit} epochs; member 2: input_scale prior, at most {limit} epochs; member 3: start warm, "
            "weight_decay 0.1") in log, log[-3000:]
    # training.weight_decay: rank 0's warm-started trainings of the boost phase, and only those.
    decayed = log.count("Weight decay 0.01 (training.weight_decay; warm-started training of the boost phase)")
    assert decayed == warm, (decayed, warm)
    return record


def messages(d):
    """0. rank 0's task of megabytes reaches its member rank, and the result comes back."""
    script = d / "messages.py"
    script.write_text(MESSAGES.format(root=str(ROOT)))
    result = subprocess.run([*MPI, "-n", "3", sys.executable, str(script)], cwd=ROOT, text=True, timeout=300,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
    if result.returncode != 0 or "messages OK" not in result.stdout:
        raise AssertionError(f"exit {result.returncode}\n{result.stdout[-4000:]}")


with tempfile.TemporaryDirectory() as temporary:
    d = Path(temporary)
    messages(d)
    print("0. an 18 MB task reaches its member rank, the result comes back")
    log = run([config(d, "three", members=3), "-i", 4, "-o", d / "mpi"], ranks=3)
    record = check_members(only_run(d / "mpi"), BOOSTED, log)
    ranks = sorted({m["rank"] for m in record["members"]})
    assert ranks == [0, 1, 2], record
    print("1. three ranks: networks 0 and 1 trained once; members on ranks", ranks, "; last kept", record["kept"],
          "-", record["reason"])

    log = run([config(d, "alone", members=3), "-i", 4, "-o", d / "alone"])
    record = check_members(only_run(d / "alone"), BOOSTED, log)
    assert {m["rank"] for m in record["members"]} == {0}, record
    print("2. one process: all members on rank 0; last kept", record["kept"])

    run([config(d, "one", members=1), "-i", 4, "-o", d / "one"])
    run([config(d, "none"), "-i", 4, "-o", d / "none"])
    a, b = only_run(d / "one"), only_run(d / "none")
    from run.layout import has_set, set_files

    for n in range(5):
        if has_set(a, n) or has_set(b, n):
            files = [[p.read_bytes() for p in set_files(run, n)] for run in (a, b)]
            assert files[0] == files[1], f"training set {n}"
    assert not (a / "trained_models/members").exists()
    print("3. members: 1 = no key: training sets identical, no member files")

    log = run([config(d, "pilot", **PILOT), "-i", 4, "-o", d / "pilot"], ranks=3)
    record = check_pilot(only_run(d / "pilot"), BOOSTED, log)
    assert sorted({m["rank"] for m in record["members"]}) == [0, 1, 2], record
    print("4. three ranks, the pilot from network 2: last kept", record["kept"], "-", record["reason"])

    log = run([config(d, "pilot1", **PILOT), "-i", 4, "-o", d / "pilot1"])
    record = check_pilot(only_run(d / "pilot1"), BOOSTED, log)
    print("5. one process, the pilot: last kept", record["kept"])

    stopper = d / "stop.py"
    stopper.write_text(STOP_AT_ACQUISITION.format(root=str(ROOT)))
    stopped = subprocess.run([sys.executable, str(stopper), str(config(d, "stopped", **PILOT)), "-i", "4", "-o",
                              str(d / "stopped")], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=900,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                                      TF_NUM_INTRAOP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3"))
    assert stopped.returncode != 0 and "stopped after the first training with members" in stopped.stdout, \
        stopped.stdout[-3000:]
    run_dir = only_run(d / "stopped")
    log = run([run_dir, "-i", 1])
    assert "plus 36 pilot points from pilot_it_2.csv" in log, log[-3000:]
    check_pilot(run_dir, (2,), "Members' pilot errors: pilot points added")
    print("6. stopped after training and continued: the 36 pilot points are in the training set again")

    log = run([config(d, "average", **AVERAGE), "-i", 4, "-o", d / "average"], ranks=3)
    check_pilot(only_run(d / "average"), BOOSTED, log)
    used = check_average(only_run(d / "average"), BOOSTED, log, warm_from=2)
    print(f"7. three ranks, member_combine: weighted: the pilot's verdicts are recorded and followed (averages: "
          f"{used or 'none'}; the other networks are the kept member)")

    forcer = d / "force.py"
    forcer.write_text(FORCE_AVERAGE.format(root=str(ROOT)) + "import client\nclient.main()\n")
    log = run([config(d, "forced", **SAMPLED), "-i", 4, "-o", d / "forced"], ranks=3, script=forcer)
    check_pilot(only_run(d / "forced"), BOOSTED, log)
    assert check_average(only_run(d / "forced"), BOOSTED, log, warm_from=2, forced=True) == list(BOOSTED)
    check_sampled(only_run(d / "forced"), 2, log, sampled="average")
    print("8. three ranks, the average forced: networks 2 and 3 are the members' averages; network 3 "
          "warm-started from network 2's kept member")

    stop_forced = d / "stop_forced.py"
    stop_forced.write_text(FORCE_AVERAGE.format(root=str(ROOT)) + STOP_AT_ACQUISITION.format(root=str(ROOT)))
    stopped = subprocess.run([sys.executable, str(stop_forced), str(config(d, "avstop", **SAMPLED)), "-i", "4",
                              "-o", str(d / "avstop")], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=900,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                                      TF_NUM_INTRAOP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3"))
    assert stopped.returncode != 0 and "stopped after the first training with members" in stopped.stdout, \
        stopped.stdout[-3000:]
    run_dir = only_run(d / "avstop")
    first = stopped.stdout
    log = run([run_dir, "-i", 1], script=forcer)
    assert check_average(run_dir, (2,), first, forced=True) == [2]
    check_average(run_dir, (2, 3), first + log, warm_from=2, forced=True)
    print("9. the average forced, stopped after the first average and continued: network 3 warm-started from "
          "network 2's kept member")

    kept = dict(AVERAGE)                    # member_combine_sampled: kept, the default
    log = run([config(d, "sampled", **kept), "-i", 4, "-o", d / "sampled"], ranks=3, script=forcer)
    check_average(only_run(d / "sampled"), BOOSTED, log, warm_from=2, forced=True)
    check_sampled(only_run(d / "sampled"), 2, log)
    print("10. three ranks, the average forced and saved only (member_combine_sampled: kept, the default): network 2 is the "
          "average, its boost was drawn from its kept member")

    stop_forced.write_text(FORCE_AVERAGE.format(root=str(ROOT)) + STOP_AT_ACQUISITION.format(root=str(ROOT)))
    stopped = subprocess.run([sys.executable, str(stop_forced), str(config(d, "sastop", **kept)), "-i", "4",
                              "-o", str(d / "sastop")], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=900,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                                      TF_NUM_INTRAOP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="3"))
    assert stopped.returncode != 0 and "stopped after the first training with members" in stopped.stdout, \
        stopped.stdout[-3000:]
    run_dir = only_run(d / "sastop")
    log = run([run_dir, "-i", 1], script=forcer)
    check_sampled(run_dir, 2, log)
    print("11. the same stopped after the first average and continued: the continued run loaded network 2's kept "
          "member for its boost, not the saved average")

    log = run([config(d, "quiet", audit=dict(tau=1.0e6), **kept), "-i", 4, "-o", d / "quiet"], ranks=3, script=forcer)
    assert "audit: 0 true evaluations" in log, log[-3000:]
    check_sampled(only_run(d / "quiet"), 2, log)
    print("12. with the audit (it found nothing): network 2 is the saved average, the loop sampled its kept member")

    # The networks of 4 epochs lie below the truth everywhere, and the audit corrects optimism only: the chain search
    # of tests/mpi_audit_chain_smoke.py's loud case, with 30 epochs, makes it act at networks 2 and 3.
    loud = dict(chain=True, starts=16, steps=60, epochs=2, rounds=1, k=2, tau=1.0e-6)
    log = run([config(d, "loud", audit=loud, **dict(kept, n_epochs=30)), "-i", 4, "-o", d / "loud"], ranks=3,
              script=forcer)
    check_audited(only_run(d / "loud"), 2, log)
    print("13. with the audit fine-tuning the kept member: network 2 is that member, not the average, and its boost "
          "was drawn from it")

    # The audit's posterior pilot adds its points at every network; with a tolerance nothing exceeds, it fine-tunes
    # nothing (the axion audit branch on Grendel, network 16), and network 2 must stay the average.
    pilot = dict(chain=True, starts=16, steps=60, rounds=1, k=2, tau=1.0e6, posterior=8, posterior_tolerance=1.0e6)
    log = run([config(d, "auditpilot", audit=pilot, **kept), "-i", 4, "-o", d / "auditpilot"], ranks=3, script=forcer)
    assert "8 audit points added" in log and "fine-tuned" not in log, log[-3000:]
    assert "the audit added points but did not change network 2's kept member" in log, log[-3000:]
    check_sampled(only_run(d / "auditpilot"), 2, log)
    print("14. with the audit's posterior pilot adding points and fine-tuning nothing: network 2 stays the saved "
          "average, the loop sampled its kept member")

    log = run([config(d, "settings", **SETTINGS), "-i", 4, "-o", d / "settings"], ranks=3)
    check_pilot(only_run(d / "settings"), BOOSTED, log, members=4)
    record = check_settings(only_run(d / "settings"), BOOSTED, log)
    print("15. three ranks, members with settings of their own: held rate, prior-box scale, a warm-started member "
          "with weight decay 0.1; last kept", record["kept"], "-", record["reason"])
print("mpi members smoke: OK")
