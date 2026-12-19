"""acquisition.fast_slow under MPI, two ranks, with both schedules (static and chunked).

Run by tests/run_mpi_smokes.py, or by itself: it starts mpiexec.

1. The dispatch alone: every cluster is evaluated on one rank, its members one after the other and in order, and
   the values come back in the order of the points.
2. The loop on a Cobaya model whose theory code records its calculations (tests/fast_slow_toy.py), tempered batches
   of 12 clusters of 4: the theory code must have run once per cluster, so 36 of a batch's 48 evaluations
   reused it. That is the whole point of the setting, and it fails if a member's slow coordinates are
   not the very numbers of its cluster's first point, or if the members are not consecutive on a rank.
3. design_k and boost_k.
4. acquisition.fast_slow.outer: clusters of clusters, whose stage (a toy of a neutrino stage that depends on one
   slow parameter) must run once per cluster of clusters in every phase.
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
sys.path.insert(0, str(ROOT))

DISPATCH = """import sys
sys.path.insert(0, {root!r})
import numpy as np
from mpi4py import MPI
from utils.mpi_utils import broadcast_and_evaluate

comm = MPI.COMM_WORLD
master = comm.rank == 0
order = []
def evaluate(x):
    order.append(float(x[0]))
    return np.array([x[0], comm.rank, len(order)])
for clusters, k in ((7, 4), (2, 8), (5, 3)):
    order.clear()
    points = np.arange(float(clusters * k))[:, None]
    got, values = broadcast_and_evaluate(points if master else None, evaluate, group=k)
    mine = comm.gather(list(order), root=0)
    if master:
        values = np.asarray(values)
        assert np.array_equal(values[:, 0], points[:, 0]), values[:, 0]            # in the order of the points
        for cluster in values.reshape(clusters, k, 3):
            assert len(set(cluster[:, 1])) == 1, cluster                             # one rank
            assert np.array_equal(np.diff(cluster[:, 2]), np.ones(k - 1)), cluster   # one after the other
        assert sorted(sum(mine, [])) == list(points[:, 0])
        assert all(evaluated == sorted(evaluated) for evaluated in mine)
        assert sum(1 for evaluated in mine if evaluated) == min(2, clusters), [len(m) for m in mine]
if master:
    print("PASS dispatch", flush=True)
"""


def mpi(arguments, schedule, extra=None, timeout=600):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", **(extra or {}))
    environment.pop("CLIENT_MPI_SCHEDULE", None)
    if schedule != "static":
        environment["CLIENT_MPI_SCHEDULE"] = schedule
    launcher = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", "")), "-n", "2",
                sys.executable]
    result = subprocess.run([*launcher, *map(str, arguments)], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout, env=environment)
    if result.returncode:
        raise AssertionError(f"{schedule}: exit {result.returncode}\n{result.stdout[-6000:]}")
    return result.stdout


if __name__ == "__main__":
    import yaml

    with tempfile.TemporaryDirectory() as temporary:
        d = Path(temporary)
        (d / "dispatch.py").write_text(DISPATCH.format(root=str(ROOT)))
        parameter = dict(prior=dict(min=-5, max=5), ref=dict(dist="norm", loc=0, scale=1), proposal=0.2)
        (d / "likelihood.yaml").write_text(yaml.safe_dump(dict(
            theory={"fast_slow_toy.Slow": dict(python_path=str(ROOT / "tests"))},
            likelihood={"fast_slow_toy.Fast": dict(python_path=str(ROOT / "tests"))},
            params={name: parameter for name in ("a", "n1", "n2", "b", "n3", "n4")})))
        config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
        config["likelihood"]["input"] = str(d / "likelihood.yaml")
        config["training"]["n_epochs"] = 2
        config["sampling"].update(n_walkers=32)
        config["acquisition"].update(n_append=12, pool_factor=2, fast_slow=dict(k=4, slow="auto", steps=5, cost_ratio=0.1))
        (d / "config.yaml").write_text(yaml.safe_dump(config))

        for schedule in ("static", "chunked"):
            assert "PASS dispatch" in mpi([d / "dispatch.py"], schedule)

            record = d / f"theory_{schedule}"
            said = mpi([ROOT / "client.py", d / "config.yaml", "-i", 3, "-o", d / f"runs_{schedule}"], schedule,
                       extra=dict(FAST_SLOW_TOY_RECORD=str(record)))
            assert "a cluster shares a, b" in said, said[-4000:]
            (directory,) = (d / f"runs_{schedule}").iterdir()
            stages = json.loads((directory / "objective_calls/summary.json").read_text())["stages"]
            batches = [name for name in stages if name.startswith("acquisition/")]
            assert len(batches) >= 2 and all(stages[name]["attempts"] == 48 for name in batches), stages
            assert said.count("12 clusters of 4 (48 points)") == len(batches), said[-4000:]
            assert said.count("at the clusters' other members") == len(batches), said[-4000:]
            evaluations = sum(stage["attempts"] for stage in stages.values())
            theory = sum(len(file.read_text().splitlines()) for file in d.glob(f"theory_{schedule}.*"))
            # the design's 128 points and every cluster's first point are full evaluations; the 3 others of a cluster reuse
            assert evaluations == 128 + 48 * len(batches), (schedule, evaluations)
            assert theory == 128 + 12 * len(batches), (schedule, evaluations, theory)
            batch = json.loads((directory / "fast_slow/batch_it_1.json").read_text())
            assert batch["slow"] == ["a", "b"] and batch["clusters"] == 12 and batch["k"] == 4, batch
            assert batch["held_out_first"]["n"] == 12 and batch["held_out_others"]["n"] == 36, batch
            assert abs(batch["cost"] - 12 * 1.3) < 1e-9, batch
            print(f"PASS loop, {schedule}: {evaluations} true evaluations, the theory code ran {theory} times", flush=True)

        # 3. design_k and boost_k: the design and a boost in clusters of 4 as well. Whatever the stages are called,
        #    the theory code must have run for a quarter of the clustered points.
        config["acquisition"]["fast_slow"].update(design_k=4, boost_k=4)
        config["acquisition"]["boost"] = dict(n=48, start_iteration=1, boosts=1, walkers=32, cool_steps=100, steps=400)
        (d / "config_all.yaml").write_text(yaml.safe_dump(config))
        record = d / "theory_all"
        said = mpi([ROOT / "client.py", d / "config_all.yaml", "-i", 3, "-o", d / "runs_all"], "chunked",
                   extra=dict(FAST_SLOW_TOY_RECORD=str(record)))
        assert "the design's 128 points are 32 cosmologies, 4 points at each" in said, said[-4000:]
        assert "a boost's 48 points are 12 posterior points, each the first of a cluster of 4" in said, said[-4000:]
        (directory,) = (d / "runs_all").iterdir()
        stages = json.loads((directory / "objective_calls/summary.json").read_text())["stages"]
        boosts = [name for name in stages if name.startswith("boost/")]
        assert len(boosts) == 1 and stages[boosts[0]]["attempts"] == 48, (stages, said[-4000:])
        clustered = sum(stage["attempts"] for name, stage in stages.items()
                        if name.startswith(("acquisition/", "boost/", "initial")))
        others = sum(stage["attempts"] for stage in stages.values()) - clustered
        theory = sum(len(file.read_text().splitlines()) for file in d.glob("theory_all.*"))
        assert clustered % 4 == 0 and clustered >= 128 + 48 + 48, stages
        assert clustered // 4 <= theory <= clustered // 4 + others, (stages, theory)
        boost = json.loads((directory / "fast_slow" / f"boost_it_{boosts[0].split('it')[-1]}.json").read_text())
        assert boost["k"] == 4 and boost["clusters"] == 12 and abs(boost["cost"] - 12 * 1.3) < 1e-9, boost
        print(f"PASS design and boost in clusters: {clustered} clustered evaluations of {clustered + others}, "
              f"the theory code ran {theory} times", flush=True)

        # 4. acquisition.fast_slow.outer: clusters of 3 cosmologies at one value of a, each of 4 points, in the
        #    tempered batches, the design and a boost. The theory code must run once per cosmology and the stage of a
        #    once per cluster of clusters: 12 per tempered batch of 12 x 3 x 4 points, 16 in the design of 128 points
        #    (2 cosmologies at each), 4 in a boost of 48 points.
        config["acquisition"]["fast_slow"] = dict(k=4, slow="auto", steps=5, cost_ratio=0.1, design_k=4, boost_k=4,
                                                  outer=dict(slow=["a"], k=3, design_k=2, boost_k=3, cost_ratio=0.5))
        (d / "config_outer.yaml").write_text(yaml.safe_dump(config))
        record, stage_record = d / "theory_outer", d / "stage_outer"
        said = mpi([ROOT / "client.py", d / "config_outer.yaml", "-i", 3, "-o", d / "runs_outer"], "chunked",
                   extra=dict(FAST_SLOW_TOY_RECORD=str(record), FAST_SLOW_TOY_STAGE_RECORD=str(stage_record)))
        assert "a cluster is 3 cosmologies that share a (acquisition.fast_slow.outer), each with 4 points" in said, \
            said[-4000:]
        assert "outer.design_k: 16 values of a, 2 cosmologies at each" in said, said[-4000:]
        assert "a boost's 48 points are 4 posterior points, each the first of a cluster of 12" in said, said[-4000:]
        (directory,) = (d / "runs_outer").iterdir()
        stages = json.loads((directory / "objective_calls/summary.json").read_text())["stages"]
        batches = [name for name in stages if name.startswith("acquisition/")]
        boosts = [name for name in stages if name.startswith("boost/")]
        assert len(batches) >= 1 and all(stages[name]["attempts"] == 144 for name in batches), stages
        assert len(boosts) == 1 and stages[boosts[0]]["attempts"] == 48, (stages, said[-4000:])
        design = [name for name in stages if name.startswith("initial")]
        assert sum(stages[name]["attempts"] for name in design) == 128, stages
        # evaluations outside the clusters (if a stage the loop adds has any) may each cost a calculation
        others = sum(stage["attempts"] for name, stage in stages.items() if name not in {*design, *batches, *boosts})
        theory = sum(len(file.read_text().splitlines()) for file in d.glob("theory_outer.*"))
        solves = sum(len(file.read_text().splitlines()) for file in d.glob("stage_outer.*"))
        batch = json.loads((directory / "fast_slow" / f"batch_it_{batches[0].split('it')[-1]}.json").read_text())
        boost = json.loads((directory / "fast_slow" / f"boost_it_{boosts[0].split('it')[-1]}.json").read_text())
        # a cosmology whose chain rejected every proposal since the one before repeats it, and Cobaya's cache keeps it
        repeated = round(batch["outer"]["unmoved"] * batch["outer"]["clusters"] * 2) + sum(
            round(mode["unmoved"] * mode["clusters"] * 2) for mode in boost["outer_modes"] if mode)
        assert 0 <= theory - (32 + 36 * len(batches) + 12 - repeated) <= others, (stages, theory, repeated)
        assert 0 <= solves - (16 + 12 * len(batches) + 4) <= others, (stages, solves)
        assert batch["clusters"] == 36 and batch["outer"]["clusters"] == 12 and batch["outer"]["slow"] == ["a"], batch
        assert (batch["held_out_first"]["n"], batch["held_out_cosmologies"]["n"], batch["held_out_others"]["n"]) \
            == (12, 24, 108), batch
        assert abs(batch["cost"] - 12 * (1 + 2 * 0.5 + 3 * 3 * 0.1)) < 1e-9, batch
        assert boost["k"] == 4 and boost["outer_k"] == 3 and boost["clusters"] == 4, boost
        assert abs(boost["cost"] - 4 * (1 + 2 * 0.5 + 3 * 3 * 0.1)) < 1e-9, boost
        print(f"PASS clusters of clusters: the theory code ran {theory} times, the stage {solves} times", flush=True)
    print("MPI fast/slow smoke passed", flush=True)
