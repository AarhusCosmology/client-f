"""The audit's searches shared among the ranks in the main loop, two ranks (acquisition.audit.search_ranks),
and the cooled walkers of its chain search handed on to the boost (acquisition.audit.chain).

Run by tests/run_mpi_smokes.py, or by itself: it starts mpiexec. The unit tests stand in for the
ranks (tests/test_audit_search.py); this is the loop with its broadcasts. With a threshold no
maximum reaches, every audit runs a quick and a full search, each climbed half on the worker, which
runs TensorFlow at one thread for it although the job's environment asks for four; in the boost
iterations the chain search finds nothing either, its chain is the sampling step's, and the boost
of network 1 takes its cooled walkers. With a threshold every maximum exceeds, the worker climbs for networks
that the fine-tunes have changed and joins the true evaluations between its searches.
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
LAUNCHER = [shutil.which("mpiexec") or "mpiexec", *shlex.split(os.environ.get("CLIENT_TEST_MPI_ARGS", "")), "-n", "2", sys.executable]
SHARED = "the climbs of a search are shared among the ranks"
HANDED_ON = "the walkers are those the audit's last look cooled and climbed for this network: not done again"


def run(arguments, timeout=400):
    result = subprocess.run([*LAUNCHER, str(ROOT / "client.py"), *map(str, arguments)], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                                     TF_NUM_INTRAOP_THREADS="4"))
    if result.returncode:
        raise AssertionError(f"exit {result.returncode}\n{result.stdout[-6000:]}")
    return result.stdout


def settings(directory, name, **audit):
    config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
    config["likelihood"]["input"] = str(ROOT / "docs/site/examples/gaussian_likelihood.yaml")
    config["acquisition"].update(
        audit=dict(chain=True, starts=256, steps=40, epochs=2, rounds=1, k=2, **audit),
        boost=dict(n=24, start_iteration=1, walkers=32, cool_steps=50, steps=200, components=1))
    file = directory / f"{name}.yaml"
    file.write_text(yaml.safe_dump(config))
    return file


def report(run_directory, iteration):
    return json.loads((run_directory / "audit" / f"audit_it_{iteration}.json").read_text())


with tempfile.TemporaryDirectory() as temporary:
    d = Path(temporary)

    said = run([settings(d, "quiet", tau=1.0e6, search_ranks="all"), "-i", 3, "-o", d / "quiet"])
    (quiet,) = (d / "quiet").iterdir()
    assert said.count(SHARED) == 3 and "audit: WARNING" not in said and "failed on rank" not in said, said[-4000:]
    assert said.count(HANDED_ON) == 1, said[-4000:]                       # the boost of network 1 (network 2 is the last)
    for iteration in (0, 1, 2):
        record = report(quiet, iteration)
        assert record["search_ranks"] == 2 and record["true_calls"] == 0 and record["clear"], (iteration, record)
    assert not list((quiet / "audit").glob("search_model_it_*")), list((quiet / "audit").iterdir())
    boost = json.loads((quiet / "boost" / "boost_it_1.json").read_text())
    assert boost["search"]["cooled_walkers"] == "reused", sorted(boost["search"])
    assert (quiet / "trained_models" / "model_it_2.keras").exists()

    # Without the key no search is shared and no report says so; the cooled walkers are handed on all the same.
    said = run([settings(d, "alone", tau=1.0e6), "-i", 3, "-o", d / "alone"])
    (alone,) = (d / "alone").iterdir()
    assert SHARED not in said and said.count(HANDED_ON) == 1, said[-4000:]
    assert "search_ranks" not in report(alone, 0)

    # Every maximum is flagged: fine-tunes between the searches, true evaluations on both ranks.
    said = run([settings(d, "loud", tau=1.0e-6, search_ranks=2), "-i", 3, "-o", d / "loud"])
    (loud,) = (d / "loud").iterdir()
    assert said.count(SHARED) == 3 and "audit: WARNING" not in said and "failed on rank" not in said, said[-4000:]
    for iteration in (0, 1, 2):
        record = report(loud, iteration)
        assert record["search_ranks"] == 2, (iteration, record)
        # network 0's maxima are not above its best true value; the boost networks' are
        assert iteration == 0 or record["true_calls"] > 0, (iteration, record["true_calls"])
    assert (loud / "boost" / "boost_it_1.json").exists() and (loud / "trained_models" / "model_it_2.keras").exists()
print("PASS the audit's searches shared between two ranks, and its cooled walkers handed on to the boost", flush=True)
