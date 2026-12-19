"""acquisition.idle_points under MPI (utils/idle_points.py, docs/idle_points.md). In the boosts only (Steen, 19
December 2026): no extras are ever drawn beside a tempered batch.

Run by tests/run_mpi_smokes.py, or by itself: it starts mpiexec.

1. The exchange alone, four ranks, keep_cores 2: ranks 0 and 1 get no extras, ranks 2 and 3 get whole clusters of 4,
   evaluate them, in order, while they wait in bcast_idle for rank 0, under the stage they were given, and rank 0
   collects exactly the points they evaluated with their values. A broadcast that comes during a point waits for it.
2. The loop on the Gaussian example, three ranks, keep_cores auto, two tempered networks and three boosts with the
   density filter: the tempered batches draw all their points and nothing is handed out beside them; the first boost
   draws all its points, and the filter's extras drawn beside it (journalled under idle/itN, recorded) take the place
   of as many of the second's; beside the last, as many as it lacked, for its report only.
3. share 0.5 and after 1: nothing beside the first boost; half a boost beside the second, counted at the third.
4. Without the setting the same run has no extras, no record and no such stage.
5. A boost that finds no mode (NoModeFound forced at the second boost): the extras of the first boost stay in the
   training set, the fallback's tempered batch draws all its points, and nothing is handed out beside it.
6. Stopped while the extras of the second boost were evaluated, and continued: the continued run finishes, and the
   third boost, whose extras were lost with the job, draws all its points.
7. With acquisition.fast_slow (k = 4, boost_k = 4) on the Cobaya model of tests/fast_slow_toy.py, whose theory code
   records its calculations: the extras are clusters, each on one rank with its members in order, so the theory code
   runs once per extra cluster; the tempered batch before the boosts has none.
8. With acquisition.fast_slow.outer (3 cosmologies of 4 points that share a): the extras are clusters of clusters of
   12, each on one rank in order, so the toy's stage of a alone runs once per extra cluster of clusters.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCHANGE = """import sys, time
sys.path.insert(0, {root!r})
import numpy as np
from mpi4py import MPI
from utils import idle_points
from utils.mpi_utils import bcast_idle

comm = MPI.COMM_WORLD
master = comm.rank == 0

class Journal:
    stage = "audit/it0"
journal, seen = Journal(), []

def evaluate(x):
    seen.append(journal.stage)
    time.sleep(0.02)
    return np.array([-float(x[0]), float(comm.rank)])

assert idle_points.setup(2) == 2
points = np.arange(40.0)[:, None]
first = idle_points.collect()
assert (first[2]["handed"], first[2]["evaluated"]) == (0, 0) if master else first is None, first
handed = idle_points.hand_out(points if master else None, 4, "idle/it0", evaluate, journal, boost=True)
assert handed == (40 if master else None), handed
# Rank 0 works alone: four long waits for the workers, the last two short enough to come during a point.
for pause in (0.3, 0.3, 0.01, 0.01):
    if master:
        time.sleep(pause)
    bcast_idle(None)
got = idle_points.collect()
assert journal.stage == "audit/it0"
assert set(seen) <= {{"idle/it0"}}, seen
mine = comm.gather(len(seen), root=0)
if master:
    collected, values, record = got
    assert mine[:2] == [0, 0], mine                                       # the kept ranks evaluated nothing
    assert record["handed"] == 40 and record["evaluated"] == sum(mine) == len(values) == len(collected), record
    assert record["boost"] and record["completed"] == record["evaluated"], record
    assert 0 < record["evaluated"] <= 40, record
    for x, v in zip(collected[:, 0], values):
        assert v[0] == -x and v[1] in (2.0, 3.0), (x, v)                  # its own value
    by_rank = {{r: collected[[i for i, v in enumerate(values) if v[1] == r], 0] for r in (2, 3)}}
    assert all(np.all(np.diff(p) == 1) for p in by_rank.values()), by_rank            # in order
    assert all(p[0] % 4 == 0 for p in by_rank.values() if len(p)), by_rank            # from a cluster's start
    assert sorted(by_rank) == [2, 3] and by_rank[2][0] == 0 and by_rank[3][0] == 20, by_rank
    assert record["waits"] >= 1 and record["longest_wait"] < 1, record
    assert record["longest_wait"] <= record["waited"] <= record["waits"] * record["longest_wait"] + 1e-9, record
    print("PASS exchange", record["evaluated"], "extras, waits", record["waits"], flush=True)
"""

FALLBACK = """import runpy, sys
sys.path.insert(0, {root!r})
import dataset.boost as boost
from sampling.modes import NoModeFound
original, calls = boost.draw_boost, []
def patched(*a, **k):
    calls.append(1)
    if len(calls) == 2:
        raise NoModeFound("forced by the smoke")
    return original(*a, **k)
boost.draw_boost = patched
sys.argv = [{client!r}] + sys.argv[1:]
runpy.run_path({client!r}, run_name="__main__")
"""

STOPPED = """import os, runpy, sys
sys.path.insert(0, {root!r})
from utils import idle_points
from utils.mpi_utils import is_master
original, calls = idle_points.collect, []
def stopping():
    calls.append(1)
    if len(calls) == 4 and is_master():      # at the third boost's collection: its extras are lost with the job
        sys.stdout.flush()
        os._exit(3)
    return original()
idle_points.collect = stopping
sys.argv = [{client!r}] + sys.argv[1:]
runpy.run_path({client!r}, run_name="__main__")
"""


def mpi(n, arguments, timeout=900, extra=None, succeeds=True):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="1",
                       CLIENT_MPI_SCHEDULE="chunked", **(extra or {}))
    launcher = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", "")),
                "-n", str(n), sys.executable]
    result = subprocess.run([*launcher, *map(str, arguments)], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, env=environment)
    if (result.returncode == 0) != succeeds:
        raise AssertionError(f"exit {result.returncode}\n{result.stdout[-6000:]}")
    return result.stdout


if __name__ == "__main__":
    import yaml

    def records_of(run):
        return {int(p.stem.split("_")[-1]): json.loads(p.read_text()) for p in (run / "idle_points").glob("idle_it_*.json")}

    def stages_of(run):
        return json.loads((run / "objective_calls/summary.json").read_text())["stages"]

    def tempered_untouched(run, records, tempered, batch, said):
        """No extras beside a tempered batch: none handed out, none counted, every point drawn."""
        stages = stages_of(run)
        acquisitions = {a["iteration"]: a for a in json.loads((run / "metrics.json").read_text())["acquisition"]}
        for n in tempered:
            r = records[n]
            assert r["handing_out"] == 0 and r["counted"] == 0, (n, r)
            assert stages[f"acquisition/it{n}"]["attempts"] == batch, (n, stages)
            assert acquisitions[n]["n_evaluated"] == batch, (n, acquisitions[n])
            assert f"idle/it{n}" not in stages, (n, stages)
            assert f"extras of network {n} handed out" not in said, said[-4000:]

    with tempfile.TemporaryDirectory() as temporary:
        d = Path(temporary)
        (d / "exchange.py").write_text(EXCHANGE.format(root=str(ROOT)))
        said = mpi(4, [d / "exchange.py"])
        assert "PASS exchange" in said, said[-4000:]
        print(said.strip().splitlines()[-1], flush=True)

        config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
        config["likelihood"]["input"] = str(ROOT / "docs/site/examples/gaussian_likelihood.yaml")
        config["training"]["n_epochs"] = 2
        config["sampling"].update(n_walkers=32)
        (d / "plain.yaml").write_text(yaml.safe_dump(config))
        batch = config["acquisition"]["n_append"]
        boost = dict(n=48, walkers=32, cool_steps=100, steps=400)
        config["acquisition"]["idle_points"] = dict(keep_cores="auto")    # TF_NUM_INTRAOP_THREADS=1 below: rank 0 alone

        # 2. Two tempered networks, then three boosts with the density filter.
        config["acquisition"]["boost"] = dict(boost, start_iteration=2, boosts=3, density_filter=True)
        (d / "idle.yaml").write_text(yaml.safe_dump(config))
        said = mpi(3, [ROOT / "client.py", d / "idle.yaml", "-i", 6, "-o", d / "idle"])
        assert "acquisition.idle_points: extras beside the boosts (none beside a tempered batch) for 2 of 3 ranks" \
            in said, said[-4000:]
        (run,) = (d / "idle").iterdir()
        records, stages = records_of(run), stages_of(run)
        assert sorted(records) == [0, 1, 2, 3, 4], records
        tempered_untouched(run, records, (0, 1), batch, said)
        assert records[2]["handed"] == 0 and records[2]["counted"] == 0 and records[2]["handing_out"] == 48, records[2]
        assert stages["boost/it2"]["attempts"] == 48, stages
        assert said.count("extras drawn after them") >= 2, said[-4000:]          # the filter's extras
        for n in (3, 4):                                     # the extras of boost n - 1 in place of its own points
            r = records[n]
            assert r["boost"] and r["handed"] == 48 and 0 < r["counted"] <= 48, r
            assert sorted(r["per_rank"]) == ["1", "2"], r                  # rank 0 kept its core
            assert stages.get(f"boost/it{n}", {}).get("attempts", 0) + r["counted"] == 48, (stages, r)
            assert stages[f"idle/it{n - 1}"]["attempts"] == r["evaluated"], (stages, r)
        assert records[3]["handing_out"] == 48 and records[4]["handing_out"] == records[4]["counted"], records
        reports = {n: json.loads((run / "boost" / f"boost_it_{n}.json").read_text()) for n in (2, 3, 4)}
        assert reports[2]["idle"]["older"] == 0 and reports[2]["idle"]["fresh"] == 48, reports[2]["idle"]
        print(f"PASS boosts only, filtered: {records[3]['counted']} and {records[4]['counted']} of the second and third "
              "boosts' 48 points were extras; the tempered batches drew all theirs", flush=True)

        # 3. share 0.5 and after 1.
        config["acquisition"]["idle_points"] = dict(keep_cores="auto", share=0.5, after=1)
        config["acquisition"]["boost"] = dict(boost, start_iteration=1, boosts=3)
        (d / "half.yaml").write_text(yaml.safe_dump(config))
        said = mpi(3, [ROOT / "client.py", d / "half.yaml", "-i", 5, "-o", d / "half"])
        assert "none beside the first 1 boosts" in said, said[-4000:]
        (run,) = (d / "half").iterdir()
        records, stages = records_of(run), stages_of(run)
        tempered_untouched(run, records, (0,), batch, said)
        assert records[1]["handing_out"] == 0 and stages["boost/it1"]["attempts"] == 48, (records[1], stages)
        assert records[2]["handed"] == 0 and records[2]["handing_out"] == 24, records[2]
        assert stages["boost/it2"]["attempts"] == 48, stages
        r = records[3]
        assert r["handed"] == 24 and 0 < r["counted"] <= 24, r
        assert stages.get("boost/it3", {}).get("attempts", 0) + r["counted"] == 48, (stages, r)
        print(f"PASS share 0.5 after one boost: {r['counted']} of the third boost's 48 were extras", flush=True)

        # 4. Without the setting.
        said = mpi(3, [ROOT / "client.py", d / "plain.yaml", "-i", 4, "-o", d / "plain"])
        (run,) = (d / "plain").iterdir()
        stages = stages_of(run)
        assert not (run / "idle_points").exists() and not any(s.startswith("idle/") for s in stages), stages
        assert "idle_points" not in said and "idle ranks" not in said, said[-4000:]
        print("PASS loop without the setting: no extras", flush=True)

        # 5. The second boost finds no mode.
        config["acquisition"]["idle_points"] = dict(keep_cores="auto")
        (d / "fallback.yaml").write_text(yaml.safe_dump(config))
        (d / "fallback.py").write_text(FALLBACK.format(root=str(ROOT), client=str(ROOT / "client.py")))
        said = mpi(3, [d / "fallback.py", d / "fallback.yaml", "-i", 5, "-o", d / "fallback"])
        (run,) = (d / "fallback").iterdir()
        records, stages = records_of(run), stages_of(run)
        r = records[2]
        assert r.get("fallback") and r["counted"] == 0 and r["handed"] == 48 and r["added"] > 0, r
        assert "stay in the training set beside this tempered batch" in said, said[-4000:]
        assert stages["acquisition/it2"]["attempts"] == batch and r["handing_out"] == 0, (stages, r)
        assert "idle/it2" not in stages, stages
        assert records[3]["handed"] == 0 and stages["boost/it3"]["attempts"] == 48, (records[3], stages)
        print(f"PASS a boost without a mode: the {r['added']} extras of the boost before stay, the tempered batch "
              f"drew its {batch}", flush=True)

        # 6. Stopped while the second boost's extras were evaluated, and continued.
        (d / "stopped.py").write_text(STOPPED.format(root=str(ROOT), client=str(ROOT / "client.py")))
        mpi(3, [d / "stopped.py", d / "fallback.yaml", "-i", 5, "-o", d / "stopped"], succeeds=False)
        (run,) = (d / "stopped").iterdir()
        assert (run / "trained_models/model_it_3.keras").exists() and not (run / "trained_models/model_it_4.keras").exists()
        said = mpi(3, [ROOT / "client.py", run, "-i", 5])
        assert (run / "trained_models/model_it_4.keras").exists(), said[-4000:]
        phases = {f.stem: json.loads(f.read_text())["status"] for f in (run / "phases").glob("*.json")}
        assert set(phases.values()) == {"complete"}, phases
        records, stages = records_of(run), stages_of(run)
        assert records[3]["handed"] == 0 and records[3]["counted"] == 0, records[3]
        assert stages["boost/it3"]["attempts"] == 48, stages
        missing = [n for n in (1, 2, 3) if not (run / "boost" / f"boost_it_{n}.json").exists()]
        print(f"PASS stopped and continued: the third boost drew its 48; boost reports missing: {missing or 'none'}",
              flush=True)

        # 7. Clusters (fast_slow k = 4, boost_k = 4) on the toy.
        parameter = dict(prior=dict(min=-5, max=5), ref=dict(dist="norm", loc=0, scale=1), proposal=0.2)
        (d / "toy.yaml").write_text(yaml.safe_dump(dict(
            theory={"fast_slow_toy.Slow": dict(python_path=str(ROOT / "tests"))},
            likelihood={"fast_slow_toy.Fast": dict(python_path=str(ROOT / "tests"))},
            params={name: parameter for name in ("a", "n1", "n2", "b", "n3", "n4")})))
        config["likelihood"]["input"] = str(d / "toy.yaml")
        config["acquisition"].update(n_append=12, pool_factor=4,
                                     fast_slow=dict(k=4, slow="auto", steps=5, boost_k=4))
        config["acquisition"]["boost"] = dict(boost, start_iteration=1, boosts=3)
        (d / "boosts.yaml").write_text(yaml.safe_dump(config))
        record = d / "theory_boosts"
        said = mpi(3, [ROOT / "client.py", d / "boosts.yaml", "-i", 5, "-o", d / "boosts"],
                   extra=dict(FAST_SLOW_TOY_RECORD=str(record)))
        (run,) = (d / "boosts").iterdir()
        stages, records = stages_of(run), records_of(run)
        assert stages["acquisition/it0"]["attempts"] == 48 and "idle/it0" not in stages, stages
        assert records[0]["handing_out"] == 0 and records[1]["handed"] == 0 and records[1]["counted"] == 0, records
        assert stages["boost/it1"]["attempts"] == 48, stages
        for n in (2, 3):                                     # the extras of boost n - 1 in place of its own points
            r = records[n]
            assert r["boost"] and 0 < r["counted"] <= 48 and r["counted"] % 4 == 0, r
            assert stages.get(f"boost/it{n}", {}).get("attempts", 0) + r["counted"] == 48, (stages, r)
        reports = {n: json.loads((run / "boost" / f"boost_it_{n}.json").read_text()) for n in (1, 2, 3)}
        for n in (1, 2, 3):                                  # each report on the boost's fresh points and its extras
            idle = reports[n]["idle"]
            assert idle["fresh"] == 48 - idle["older"] and idle["own_extras"] > 0, (n, idle)
            assert reports[n]["n"] == idle["fresh"] + idle["own_extras"], (n, reports[n]["n"], idle)
        clustered = sum(stage["attempts"] for name, stage in stages.items()
                        if name.startswith(("acquisition/", "boost/", "idle/")))
        theory = sum(len(file.read_text().splitlines()) for file in d.glob("theory_boosts.*"))
        assert clustered % 4 == 0 and theory == 128 + clustered // 4, (stages, theory)
        print(f"PASS clustered boosts: {records[2]['counted']} and {records[3]['counted']} of the second and third "
              "boosts' 48 points were extras; none beside the tempered batch", flush=True)

        # 8. Clusters of clusters (outer: 3 cosmologies of 4 that share a).
        config["acquisition"]["fast_slow"] = dict(k=4, slow="auto", steps=5, boost_k=4,
                                                  outer=dict(slow=["a"], k=3, boost_k=3))
        config["acquisition"]["boost"] = dict(boost, start_iteration=2, boosts=2)
        (d / "outer.yaml").write_text(yaml.safe_dump(config))
        record, stage_record = d / "theory_outer", d / "stage_outer"
        said = mpi(3, [ROOT / "client.py", d / "outer.yaml", "-i", 5, "-o", d / "outer"],
                   extra=dict(FAST_SLOW_TOY_RECORD=str(record), FAST_SLOW_TOY_STAGE_RECORD=str(stage_record)))
        (run,) = (d / "outer").iterdir()
        stages, records = stages_of(run), records_of(run)
        idle = {name: stage["attempts"] for name, stage in stages.items() if name.startswith("idle/")}
        assert sorted(idle) == ["idle/it2", "idle/it3"] and all(n % 12 == 0 for n in idle.values()), (idle, said[-4000:])
        for n in (0, 1):
            assert stages[f"acquisition/it{n}"]["attempts"] == 144 and records[n]["handing_out"] == 0, (stages, records[n])
        assert stages["boost/it2"]["attempts"] == 48 and records[2]["handed"] == 0, (stages, records[2])
        r = records[3]                                       # the extras of boost 2 in place of boost 3's points
        assert r["boost"] and r["group"] == 12 and 0 < r["counted"] <= 48 and r["counted"] % 12 == 0, r
        assert stages.get("boost/it3", {}).get("attempts", 0) + r["counted"] == 48, (stages, r)
        clustered = sum(stage["attempts"] for name, stage in stages.items()
                        if name.startswith(("acquisition/", "boost/", "idle/")))
        others = sum(stage["attempts"] for name, stage in stages.items()
                     if not name.startswith(("acquisition/", "boost/", "idle/", "initial")))
        solves = sum(len(file.read_text().splitlines()) for file in d.glob("stage_outer.*"))
        theory = sum(len(file.read_text().splitlines()) for file in d.glob("theory_outer.*"))
        assert 0 <= solves - (128 + clustered // 12) <= others, (stages, solves)
        assert theory <= 128 + clustered // 4 + others, (stages, theory)
        print(f"PASS clusters of clusters: {sum(idle.values())} extra evaluations, the stage ran {solves} times for "
              f"{128 + clustered // 12} clusters of clusters and design points", flush=True)
    print("MPI idle points smoke passed", flush=True)
