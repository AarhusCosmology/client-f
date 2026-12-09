"""The launcher's stop near the kernel's limit on memory mappings, on two ranks (hpc/mappings.py).

Run by itself: it starts mpiexec. Linux only (the count is read from /proc); elsewhere it says so
and passes. The analytic two-parameter Gaussian:

* with CLIENT_MAPPINGS_STOP so small that any process is above it, the job ends as a failed one
  as soon as CLiENT has committed its design, with the reason and the command that continues the
  run in its output, and the run holds its first training set;
* continued with CLIENT_MAPPINGS_STOP=0, which never stops, the run trains its first network and
  makes its acquisition: the stopped job left nothing to repair.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "hpc"
MPI = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", "")), "-n", "2"]


def launch(cwd, job, *arguments, stop, fails=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", CLIENT_REPO=str(ROOT),
               CLIENT_HPC_DIR=str(cwd), SLURM_JOB_ID=f"{job}{os.getpid()}", CLIENT_MAPPINGS_STOP=stop)
    env.pop("CLIENT_REFUSED_VALUE", None)
    result = subprocess.run([*MPI, sys.executable, str(KIT / "launch.py"), "domain_bounds.json", *map(str, arguments)],
                            cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, env=env)
    if bool(result.returncode) != fails:
        raise AssertionError(f"exit {result.returncode}: {arguments}\n{result.stdout[-6000:]}")
    return result.stdout


if not Path("/proc/self/maps").exists() or not Path("/proc/sys/vm/max_map_count").exists():
    print("mpi_mappings_stop_smoke: no /proc here, nothing is counted and nothing stops; passed")
    raise SystemExit(0)

with tempfile.TemporaryDirectory() as temporary:
    d = Path(temporary)
    (d / "domain_bounds.json").write_text(json.dumps(dict(x=[-5, 5], y=[-5, 5])))
    config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
    config["likelihood"]["input"] = str(ROOT / "docs/site/examples/gaussian_likelihood.yaml")
    config["convergence"]["max_iterations"] = 8
    (d / "run.yaml").write_text(yaml.safe_dump(config))

    said = launch(d, "stopped", "run.yaml", "-n", "stop", "-o", "results", "-i", 2, stop="0.0001", fails=True)
    (run,) = (d / "results").glob("*_stop")
    assert "memory mappings, more than 0.0001 of the" in said and "continue the run in a new job" in said, said[-4000:]
    assert f"launch.py domain_bounds.json results/{run.name}" in said, said[-4000:]      # the command that continues it
    assert (run / "training_data" / "data_it_0.csv").exists(), list(run.iterdir())
    assert not list((run / "trained_models").glob("model_it_*")), "the stopped job went on to train"
    backend = json.loads(next((d / "logs").glob("backend_stopped*.json")).read_text())
    assert backend["mappings_stop"] == 0.0001 and backend["mappings_limit"] > 0, backend
    print(f"stopped after the design at {backend['mappings_stop']:g} of {backend['mappings_limit']} mappings")

    said = launch(d, "continued", run, "-i", 1, stop="0")
    assert "memory mappings, more than" not in said, said[-4000:]
    assert list((run / "trained_models").glob("model_it_0*")), list((run / "trained_models").iterdir())
    assert any((run / "training_data" / f"{name}_it_1.csv").exists() for name in ("data", "added")), \
        list((run / "training_data").iterdir())
    lines = [json.loads(line) for line in next((d / "logs").glob("evaluations_continued*.jsonl")).read_text().splitlines()]
    assert lines and all(line["memory_regions"] > 0 for line in lines), lines
    print("continued with CLIENT_MAPPINGS_STOP=0: network 0 trained and its acquisition made")
    print("mpi_mappings_stop_smoke: passed")
