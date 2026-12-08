"""sampling/hmc.py, the opt-in HMC chain of a boost's modes (acquisition.boost.sampler: hmc): moments of a
correlated Gaussian, a Gaussian cut by the box's wall (the reflection), the checks between the walkers that decide
the chain's length, the bridge ln Z of a mode through posterior_modes, and the config keys."""
import unittest
from unittest import mock

import numpy as np
import tensorflow as tf
from scipy.stats import truncnorm

from config.config import BoostConfig
from sampling.base import build_sampler
import sampling.hmc as hmc
from sampling.hmc import HMCSampler, HMCTooCostly, van_der_corput, walker_settling, warmup_windows
from sampling.modes import posterior_modes


def gaussian(cov):
    precision = tf.constant(np.linalg.inv(cov), tf.float32)
    return lambda x: -0.5 * tf.reduce_sum(tf.matmul(x, precision) * x, axis=1)


class Sampler(unittest.TestCase):
    def test_correlated_gaussian(self):
        # Widths from 0.1 to 10 in a random rotation, started three times too narrow: the warm-up's
        # mass matrix and step size find it. Widths within 3%, means within 0.03 sd.
        rng = np.random.default_rng(1)
        d = 12
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        cov = (q * np.geomspace(0.1, 10, d) ** 2) @ q.T
        sd = np.sqrt(np.diag(cov))
        sampler = build_sampler("hmc", 128, d, gaussian(cov), lower=-20 * sd, upper=20 * sd, seed=2)
        sampler.run(400, initial_positions=rng.multivariate_normal(np.zeros(d), cov / 9, 128), burn_in=200)
        x = sampler.chain().reshape(-1, d)
        self.assertEqual(sampler.chain().shape, (400, 128, d))
        self.assertLess(np.max(np.abs(x.var(axis=0) / sd ** 2 - 1)), 0.03)
        self.assertLess(np.max(np.abs(x.mean(axis=0)) / sd), 0.03)
        self.assertAlmostEqual(sampler.mean_accept_prob, 0.75, delta=0.08)
        self.assertLess(sampler.max_tau, 10)
        self.assertGreater(sampler.gradient_evaluations, sampler.sampling_leapfrog)

    def test_the_wall_reflects(self):
        # Independent unit Gaussians cut at -0.3 by the box: truncated normals, with no rejections at the wall.
        d, lo, hi = 4, -0.3, 3.0
        log_prob = lambda x: tf.where(tf.reduce_all((x >= lo) & (x <= hi), axis=1),
                                      -0.5 * tf.reduce_sum(x * x, axis=1), -np.inf)
        sampler = HMCSampler(128, d, log_prob, lower=np.full(d, lo), upper=np.full(d, hi), seed=3)
        sampler.run(1500, initial_positions=np.abs(np.random.default_rng(4).normal(size=(128, d))), burn_in=200)
        x = sampler.chain().reshape(-1, d)
        exact = truncnorm(lo, hi)
        self.assertTrue(np.all(x >= lo) and np.all(x <= hi))
        self.assertLess(np.max(np.abs(x.mean(axis=0) - exact.mean())), 0.01)
        self.assertLess(np.max(np.abs(x.std(axis=0) - exact.std())), 0.01)

    def test_too_costly(self):
        # A thin spherical shell of a Gaussian (a hard wall that is not the box's, curved, so no metric whitens
        # it): the step size collapses and the warm-up stops at the end of its second metric window. A plain
        # Gaussian stays far below the same limit.
        d = 4
        shell = lambda x: tf.where(tf.abs(tf.norm(x, axis=1) - 1.0) < 0.01, -0.5 * tf.reduce_sum(x * x, axis=1), -np.inf)
        rng = np.random.default_rng(8)
        u = rng.normal(size=(64, d))
        start = u / np.linalg.norm(u, axis=1, keepdims=True) * (1.0 + 0.008 * rng.uniform(-1, 1, (64, 1)))
        sampler = HMCSampler(64, d, shell, seed=9)
        with self.assertRaises(HMCTooCostly) as stop:
            sampler.run(50, initial_positions=start, burn_in=200, max_mean_leapfrog=16)
        detail = stop.exception.detail
        self.assertEqual(detail["iteration"], warmup_windows(200)[1][1])
        self.assertGreater(detail["leapfrog_per_iteration"], 16)
        self.assertEqual(detail["limit"], 16)
        plain = HMCSampler(64, d, gaussian(np.eye(d)), seed=9)
        plain.run(50, initial_positions=rng.normal(size=(64, d)), burn_in=200, max_mean_leapfrog=16)
        costs = [mean for _, mean in plain.warmup["leapfrog_per_window"]]
        self.assertEqual(len(costs), len(warmup_windows(200)))   # windows 2, 3, ... and the chain's own
        self.assertLess(max(costs), 16)

    def test_schedule(self):
        self.assertEqual([van_der_corput(n) for n in (1, 2, 3, 4)], [0.5, 0.25, 0.75, 0.125])
        windows = warmup_windows(300)
        self.assertEqual(windows[0][0], 30)
        self.assertEqual(windows[-1][1], 240)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(windows, windows[1:])))


class Settling(unittest.TestCase):
    def test_checks(self):
        # 256 independent walkers in equilibrium, autocorrelated (AR(1), tau about 10): settled, whatever tau.
        rng = np.random.default_rng(5)
        f = np.empty((400, 256))
        f[0] = rng.normal(size=256)
        for t in range(1, 400):
            f[t] = 0.82 * f[t - 1] + np.sqrt(1 - 0.82 ** 2) * rng.normal(size=256)
        self.assertTrue(walker_settling(f)["settled"])
        tail = f.copy()
        tail[:, :3] -= 20.0                       # three walkers still far out in a tail
        got = walker_settling(tail)
        self.assertFalse(got["settled"])
        self.assertGreater(got["outlier"], hmc.SETTLE_OUTLIER)
        apart = f.copy()
        apart[:, :80] -= 1.0                      # walkers that keep their own level
        got = walker_settling(apart)
        self.assertFalse(got["settled"])
        self.assertGreater(got["memory"], hmc.SETTLE_MEMORY_SIGMAS / 16)
        moving = f + np.linspace(-2.0, 0.0, 400)[:, None]   # all still moving together
        got = walker_settling(moving)
        self.assertFalse(got["settled"])
        self.assertGreater(got["drift"], hmc.SETTLE_DRIFT)
        self.assertTrue(walker_settling(np.zeros((50, 16)))["settled"])          # a flat target
        self.assertFalse(walker_settling(np.full((50, 16), -np.inf))["settled"])

    def test_blocks(self):
        # Until the checks pass, another block of n_steps, and only the last block is kept; at most max_steps.
        start = np.random.default_rng(7).normal(size=(32, 2))
        calls = []

        def settles_at(block):
            def check(log_prob):
                calls.append(len(log_prob))
                return dict(walker_settling(log_prob), settled=len(calls) >= block)
            return check

        sampler = HMCSampler(32, 2, gaussian(np.eye(2)), seed=6)
        with mock.patch.object(hmc, "walker_settling", settles_at(3)):
            sampler.run(40, initial_positions=start, burn_in=30, max_steps=400)
        self.assertEqual(calls, [40, 40, 40])
        self.assertTrue(sampler.settled)
        self.assertEqual((sampler.sampling_iterations, len(sampler.settling)), (120, 3))
        self.assertEqual(sampler.settling[-1]["iterations"], 120)
        self.assertEqual(sampler.chain().shape, (40, 32, 2))
        calls.clear()
        with mock.patch.object(hmc, "walker_settling", settles_at(99)):
            sampler.run(40, initial_positions=start, burn_in=30, max_steps=100)
        self.assertEqual((sampler.sampling_iterations, sampler.settled, calls), (80, False, [40, 40]))
        sampler.run(40, initial_positions=start, burn_in=30)   # without max_steps: one block, checked
        self.assertEqual((sampler.sampling_iterations, len(sampler.settling)), (40, 1))


class Boost(unittest.TestCase):
    def test_mode_evidence_by_hmc(self):
        tempered = np.clip(0.3 + 0.1 * np.random.default_rng(0).normal(size=(2000, 4)), 0, 1).astype(np.float32)
        peak = lambda x: -0.5 * tf.reduce_sum(((x - 0.3) / 0.04) ** 2, axis=1)
        found, info = posterior_modes(peak, np.zeros(4), np.ones(4), tempered, 7.0, seed=3, log=lambda *_: None,
                                      walkers=64, cool_steps=300, components=1, chain_sampler="hmc",
                                      hmc_iterations=200, hmc_warmup=100)
        mode = found[0]
        self.assertEqual(info["sampler"], "hmc")
        self.assertEqual(mode["x"].shape, (200 * 64, 4))
        self.assertTrue(0.0 < mode["log_evidence_error"] < 0.1)
        self.assertAlmostEqual(mode["log_evidence"], 0.5 * 4 * np.log(2 * np.pi * 0.04 ** 2),
                               delta=5 * mode["log_evidence_error"])
        self.assertGreater(mode["leapfrog_per_iteration"], 0)
        self.assertEqual(info["hmc_max_blocks"], 10)
        self.assertTrue(mode["settled"])
        self.assertEqual(mode["chain_iterations"], 200 * len(mode["settling"]))
        self.assertEqual((info["hmc_fallback_leapfrog"], info["hmc_fallbacks"]), (64, 0))

    def test_fallback_to_aies(self):
        # A mode whose HMC warm-up needs more leapfrog steps than hmc_fallback_leapfrog is run by AIES (here every
        # mode, with a limit of 1): AIES's chain and record, the same evidence.
        tempered = np.clip(0.3 + 0.1 * np.random.default_rng(0).normal(size=(2000, 4)), 0, 1).astype(np.float32)
        peak = lambda x: -0.5 * tf.reduce_sum(((x - 0.3) / 0.04) ** 2, axis=1)
        lines = []
        found, info = posterior_modes(peak, np.zeros(4), np.ones(4), tempered, 7.0, seed=3, log=lines.append,
                                      walkers=64, cool_steps=300, steps=2000, components=1, chain_sampler="hmc",
                                      hmc_iterations=200, hmc_warmup=100, hmc_fallback_leapfrog=1)
        mode = found[0]
        self.assertEqual((mode["sampler"], mode["steps"], info["hmc_fallbacks"]), ("aies", 2000, 1))
        self.assertEqual(mode["x"].shape, (2000 // 20 * 64, 4))
        self.assertNotIn("settled", mode)
        self.assertGreater(mode["hmc_fallback"]["leapfrog_per_iteration"], 1)
        self.assertAlmostEqual(mode["log_evidence"], 0.5 * 4 * np.log(2 * np.pi * 0.04 ** 2),
                               delta=5 * mode["log_evidence_error"] + 0.05)
        self.assertTrue(any("by AIES (2000 steps)" in line for line in lines))


class Config(unittest.TestCase):
    def test_key(self):
        base = dict(n=10, start_iteration=3)
        self.assertEqual(BoostConfig.from_dict(base).sampler, "aies")
        got = BoostConfig.from_dict(dict(base, sampler="hmc", hmc_iterations=800, hmc_warmup=400, hmc_max_blocks=4))
        self.assertEqual((got.sampler, got.hmc_iterations, got.hmc_warmup, got.hmc_max_blocks), ("hmc", 800, 400, 4))
        self.assertEqual(BoostConfig.from_dict(dict(base, sampler="hmc")).hmc_max_blocks, 10)
        self.assertEqual(BoostConfig.from_dict(dict(base, sampler="hmc")).hmc_fallback_leapfrog, 64)
        self.assertIsNone(BoostConfig.from_dict(dict(base, sampler="hmc", hmc_fallback_leapfrog=None)).hmc_fallback_leapfrog)
        self.assertEqual(BoostConfig.from_dict(dict(base, sampler="hmc", hmc_fallback_leapfrog=32)).hmc_fallback_leapfrog, 32.0)
        for bad in (dict(sampler="nuts"), dict(hmc_iterations=800), dict(sampler="hmc", hmc_warmup=5),
                    dict(sampler="hmc", hmc_iterations=1.5), dict(hmc_max_blocks=3),
                    dict(sampler="hmc", hmc_max_blocks=0), dict(sampler="hmc", hmc_max_blocks=2.0),
                    dict(hmc_fallback_leapfrog=64), dict(sampler="hmc", hmc_fallback_leapfrog=0.5),
                    dict(sampler="hmc", hmc_fallback_leapfrog="64")):
            with self.assertRaises(ValueError):
                BoostConfig.from_dict(dict(base, **bad))


if __name__ == "__main__":
    unittest.main()
