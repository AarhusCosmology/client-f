"""training.target_tail and training.target_tail_boosts (docs/target_tail.md): their parsing and defaults, the
compression of the far tail, and the loop through client.py with and without it, in the boosts too.
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import TrainingConfig  # noqa: E402
from training.target_tail import compress, expand, tail_scale  # noqa: E402

BASE = dict(learning_rate=1e-3, loss="msre", sigma_level=3, n_epochs=40, batch_size=16, validation_split=0.25, patience=3)


class Settings(unittest.TestCase):
    def test_defaults(self):
        cfg = TrainingConfig.from_dict(dict(BASE))
        self.assertEqual(cfg.target_tail, 1000.0)
        self.assertTrue(cfg.target_tail_boosts)

    def test_values(self):
        self.assertIsNone(TrainingConfig.from_dict(dict(BASE, target_tail=None)).target_tail)
        self.assertEqual(TrainingConfig.from_dict(dict(BASE, target_tail=100)).target_tail, 100.0)
        self.assertFalse(TrainingConfig.from_dict(dict(BASE, target_tail_boosts=False)).target_tail_boosts)
        off = TrainingConfig.from_dict(dict(BASE, target_tail=None, target_tail_boosts=True))   # no effect, accepted
        self.assertIsNone(off.target_tail)

    def test_refused(self):
        for bad in (dict(target_tail=0), dict(target_tail=-5), dict(target_tail_boosts="yes")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrainingConfig.from_dict(dict(BASE, **bad))


class Tail(unittest.TestCase):
    def test_identity_near_the_best_and_inverse(self):
        rng = np.random.default_rng(1)
        y = -np.concatenate([rng.uniform(0, 100, 50), 10 ** rng.uniform(2, 8, 50)])
        best, scale = float(y.max()), 1000.0
        c = compress(y, best, scale)
        near = best - y <= scale
        np.testing.assert_array_equal(c[near], y[near])
        self.assertTrue(np.all(best - c[~near] < best - y[~near]))
        np.testing.assert_allclose(expand(c, best, scale), y, rtol=1e-12)
        order = np.argsort(y)
        self.assertTrue(np.all(np.diff(c[order]) >= 0))                     # monotonic

    def test_nothing_beyond_is_the_identity(self):
        y = -np.linspace(0.0, 500.0, 41).astype(np.float32)
        c = compress(y, float(y.max()), 1000.0)
        self.assertEqual(c.dtype, y.dtype)
        np.testing.assert_array_equal(c, y)

    def test_continuity_and_shape(self):
        best, scale = 3.0, 10.0
        d = np.array([scale * (1 - 1e-9), scale * (1 + 1e-9)])
        c = compress((best - d).astype(np.float32).reshape(-1, 1), best, scale)
        self.assertEqual(c.shape, (2, 1))
        self.assertEqual(c.dtype, np.float32)
        self.assertAlmostEqual(float(c[0, 0]), float(c[1, 0]), places=4)
        self.assertEqual(tail_scale(100, 7.0, 44), 15400.0)
        self.assertIsNone(tail_scale(None, 7.0, 44))


class Loop(unittest.TestCase):
    """The documentation's Gaussian example, networks 0 to 2 of the ordinary loop (-i 3)."""

    def run_client(self, root, boost=None, iterations=3, **training_settings):
        config = yaml.safe_load((ROOT / "docs/site/examples/gaussian_client.yaml").read_text())
        config["likelihood"]["input"] = str(ROOT / "docs/site/examples/gaussian_likelihood.yaml")
        config["training"].update(lr_schedule="plateau", lr_patience=2, lr_min=1e-4, lr_grace=2, n_epochs=2000)
        config["training"].update(training_settings)
        config["acquisition"].pop("boost", None)
        if boost is not None:
            config["acquisition"]["boost"] = boost
            config["convergence"]["max_iterations"] = iterations
        root.mkdir(parents=True, exist_ok=True)
        path = root / "gaussian.yaml"
        path.write_text(yaml.safe_dump(config))
        result = subprocess.run([sys.executable, str(ROOT / "client.py"), str(path), "-i", str(iterations), "-o",
                                 str(root / "runs")],
                                cwd=ROOT, capture_output=True, text=True, timeout=900,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        return result.stdout

    def test_default_without_far_points_is_the_loop_without_it(self):
        """No design point of the example lies beyond D' (1000 x T x ndim / 2): the default trains on the same
        arrays as target_tail: null, network for network."""
        batch = re.compile(r"network \d+ at its tempered batch.*")
        with tempfile.TemporaryDirectory() as tmp:
            default = self.run_client(Path(tmp) / "default")
            off = self.run_client(Path(tmp) / "off", target_tail=None)
        for said in (default, off):
            self.assertNotIn("Far tail of the targets", said)
        self.assertEqual(batch.findall(default), batch.findall(off))
        self.assertEqual(len(batch.findall(default)), 2)   # networks 0 and 1; network 2 has no batch of its own

    def test_with_far_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            said = self.run_client(Path(tmp), target_tail=0.5)
            first, later = said.split("--- Iteration 1/")
            self.assertIn("Far tail of the targets (training.target_tail 0.5)", first)
            self.assertIn("at its tempered batch, which it had not seen", later)

    def test_tail_in_the_boosts(self):
        """Boosts from network 1: network 2 is a boost training. With target_tail_boosts (the default) its targets
        are compressed too; with false the compression stops at the boosts' start."""
        boost = dict(n=24, start_iteration=1, boosts=1, walkers=32, cool_steps=50, steps=200, components=1)
        for boosts, expected in ((False, 0), (True, 1)):
            with self.subTest(target_tail_boosts=boosts), tempfile.TemporaryDirectory() as tmp:
                said = self.run_client(Path(tmp), boost=boost, iterations=3, target_tail=0.5, target_tail_boosts=boosts)
                tempered, boosted = said.split("--- Iteration 2/")
                self.assertIn("Far tail of the targets (training.target_tail 0.5)", tempered)
                self.assertNotIn("boost phase", tempered.split("Far tail of the targets")[1].split("\n")[0])
                self.assertEqual(boosted.count("Far tail of the targets (training.target_tail 0.5; boost phase)"),
                                 expected)
                self.assertEqual(boosted.count("Far tail of the targets"), expected)


if __name__ == "__main__":
    unittest.main()
