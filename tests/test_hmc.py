"""sampling/hmc.py, the opt-in HMC chain of a boost's modes (acquisition.boost.sampler: hmc): moments of a
correlated Gaussian, a Gaussian cut by the box's wall (the reflection), the bridge ln Z of a mode through
posterior_modes, and the config key."""
import unittest

import numpy as np
import tensorflow as tf
from scipy.stats import truncnorm

from config.config import BoostConfig
from sampling.base import build_sampler
from sampling.hmc import HMCSampler, van_der_corput, warmup_windows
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

    def test_schedule(self):
        self.assertEqual([van_der_corput(n) for n in (1, 2, 3, 4)], [0.5, 0.25, 0.75, 0.125])
        windows = warmup_windows(300)
        self.assertEqual(windows[0][0], 30)
        self.assertEqual(windows[-1][1], 240)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(windows, windows[1:])))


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


class Config(unittest.TestCase):
    def test_key(self):
        base = dict(n=10, start_iteration=3)
        self.assertEqual(BoostConfig.from_dict(base).sampler, "aies")
        got = BoostConfig.from_dict(dict(base, sampler="hmc", hmc_iterations=800, hmc_warmup=400))
        self.assertEqual((got.sampler, got.hmc_iterations, got.hmc_warmup), ("hmc", 800, 400))
        for bad in (dict(sampler="nuts"), dict(hmc_iterations=800), dict(sampler="hmc", hmc_warmup=5),
                    dict(sampler="hmc", hmc_iterations=1.5)):
            with self.assertRaises(ValueError):
                BoostConfig.from_dict(dict(base, **bad))


if __name__ == "__main__":
    unittest.main()
