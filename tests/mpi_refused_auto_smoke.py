"""CLIENT_REFUSED_VALUE=auto, the default, through hpc/launch.py on two ranks (hpc/refused.py).

Run by itself: it starts mpiexec. The analytic two-parameter Gaussian with a refused region:

* where the peak is refused (x > -1), unset: the design leaves the value pending and its refused
  points out, the network puts its maximum in the refused region, as in real runs that stalled, and
  the first acquisition batch switches the value on; the points of that batch carry it. Rewound to
  network 0 (-s 0 --rewind), the run no longer holds that batch: its record is set aside, and the
  acquisition done again switches the value on again.
* where only a far corner is refused (x > 4.5), auto:0.2: no batch of the network's points reaches
  it, the value stays pending, and a continued run goes on waiting. Continued with another setting,
  the run is stopped.
* the same with a number (-100): the design's refused points carry it from the start.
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
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "hpc"
MPI = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", "")), "-n", "2"]


def launch(cwd, job, *arguments, setting=None, fails=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", CLIENT_REPO=str(ROOT),
               CLIENT_HPC_DIR=str(cwd), SLURM_JOB_ID=f"{job}{os.getpid()}")
    env.pop("CLIENT_REFUSED_VALUE", None)
    if setting is not None:
        env["CLIENT_REFUSED_VALUE"] = setting
    result = subprocess.run([*MPI, sys.executable, str(KIT / "launch.py"), "domain_bounds.json", *map(str, arguments)],
                            cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, env=env)
    if bool(result.returncode) != fails:
        raise AssertionError(f"exit {result.returncode}: {arguments}\n{result.stdout[-6000:]}")
    return result.stdout


def new_run(d, name, refused_above):
    (d / "domain_bounds.json").write_text(json.dumps(dict(x=[-5, 5], y=[-5, 5])))
    likelihood = yaml.safe_load((ROOT / "docs/site/examples/gaussian_likelihood.yaml").read_text())
    likelihood["likelihood"] = {"refused_gaussian": {"external": (
        f"lambda x, y: -0.5 * (x*x + (y-0.6*x)**2 / 0.64) if x < {refused_above} else float('-inf')")}}
    (d / f"{name}_likelihood.yaml").write_text(yaml.safe_dump(likelihood))
    config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
    config["likelihood"]["input"] = str(d / f"{name}_likelihood.yaml")
    config["convergence"]["max_iterations"] = 8
    (d / f"{name}.yaml").write_text(yaml.safe_dump(config))


def training_values(run):
    return np.concatenate([pd.read_csv(f)["loglkl"].to_numpy(float) for f in sorted((run / "training_data").glob("*.csv"))])


with tempfile.TemporaryDirectory() as temporary:
    d = Path(temporary)

    # The peak refused, CLIENT_REFUSED_VALUE unset.
    new_run(d, "stall", -1.0)
    said = launch(d, "stall", "stall.yaml", "-n", "stall", "-o", "results", "-i", 3)
    (run,) = (d / "results").glob("*_stall")
    pending = json.loads((run / "refused_value_pending.json").read_text())
    assert pending["setting"] == "auto:0.05" and pending["design_refused"] > 0, pending
    switched = json.loads((run / "refused_value.json").read_text())
    assert switched["value"] == pending["value"] and switched["switched"]["stage"].startswith("acquisition/it"), switched
    assert switched["switched"]["share"] > 0.05, switched
    assert "kept back" in said and "from now on a refused point gets" in said, said[-4000:]
    values = training_values(run)
    carried = np.isclose(values, switched["value"], rtol=1e-6, atol=0)           # the training files are single precision
    assert np.count_nonzero(carried) >= switched["switched"]["refused"], (switched, values)
    assert np.isfinite(values).all(), values
    batches = [json.loads(line) for line in next((d / "logs").glob("evaluations_stall*.jsonl")).read_text().splitlines()]
    assert batches[0]["stage"] == "initial/design" and batches[0]["refused"] == 0, batches[0]     # left out, not valued
    print(f"stall: switched at {switched['switched']['stage']} ({switched['switched']['share']:.0%} of its points), "
          f"value {switched['value']:g}")
    if switched["switched"]["stage"] == "acquisition/it0":
        said = launch(d, "rewound", run, "-s", 0, "--rewind", "-i", 1)
        assert "is no longer in the run (a recovery or a rewind set it aside)" in said, said[-4000:]
        assert len(list((run / "interrupted").glob("refused_value-*.json"))) == 1, list((run / "interrupted").iterdir())
        again = json.loads((run / "refused_value.json").read_text())
        assert again["switched"]["stage"] == "acquisition/it0" and again["switched"]["job"].startswith("rewound"), again
        print("stall: rewound to network 0, waited again and switched again at acquisition/it0")

    # A far corner refused, auto:0.2.
    new_run(d, "corner", 4.5)
    said = launch(d, "corner", "corner.yaml", "-n", "corner", "-o", "results", "-i", 2, setting="auto:0.2")
    (run,) = (d / "results").glob("*_corner")
    pending = json.loads((run / "refused_value_pending.json").read_text())
    assert pending["setting"] == "auto:0.2" and pending["threshold"] == 0.2, pending
    assert not (run / "refused_value.json").exists(), "the corner's run switched"
    said = launch(d, "corner_more", run, "-i", 1, setting="auto:0.2")
    assert "until a batch of the network's own points has more than 0.2 of them refused" in said, said[-4000:]
    assert not (run / "refused_value.json").exists(), "the corner's continued run switched"
    said = launch(d, "corner_other", run, "-i", 1, fails=True)                        # unset is auto:0.05
    assert "CLIENT_REFUSED_VALUE=auto:0.2 and no batch has switched" in said, said[-4000:]
    print("corner: pending, continued pending, stopped when continued with another setting")

    # A number, from the start: no automatic step at any batch.
    new_run(d, "fixed", 4.5)
    said = launch(d, "fixed", "fixed.yaml", "-n", "fixed", "-o", "results", "-i", 2, setting="-100")
    (run,) = (d / "results").glob("*_fixed")
    assert json.loads((run / "refused_value.json").read_text())["value"] == -100.0
    assert not (run / "refused_value_pending.json").exists()
    assert np.count_nonzero(training_values(run) == -100.0) > 0, "the design's refused points do not carry -100"
    print("fixed: -100 from the design on")
    print("mpi_refused_auto_smoke: passed")
