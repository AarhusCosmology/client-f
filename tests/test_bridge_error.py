"""The error of sampling.modes.bridge_log_evidence (return_error=True): the delta-method error of the mean
over the halvings, with the chain's noise from the scatter between its walkers. The spread of the three
halvings, all the boosts reported until 4 December 2026, is not an error: on network 14 of the 44-parameter
Euclid e2e run it was 0.0036 for the boost and 0.006 to 0.019 for eight replica chains, where independent
chains scatter by 0.0105."""
import unittest

import numpy as np
import tensorflow as tf

import sampling.modes as modes
from sampling.modes import _error_clusters, bridge_log_evidence


def ar1_chain(rng, ndim, walkers, steps, rho, sigma, centre):
    """(steps, walkers, ndim): every walker an AR(1) process with stationary law N(centre, sigma^2),
    started in it; its autocorrelation time is (1 + rho) / (1 - rho) steps."""
    z = rng.normal(size=(walkers, ndim))
    chain = np.empty((steps, walkers, ndim))
    for t in range(steps):
        z = rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=z.shape)
        chain[t] = z
    return centre + sigma * chain


NDIM, SIGMA = 8, 0.05
EXACT = 0.5 * NDIM * np.log(2 * np.pi * SIGMA ** 2)
values = lambda y: -0.5 * np.sum((np.asarray(y) - 0.5) ** 2, axis=1) / SIGMA ** 2
inside = lambda y: np.all((y >= 0) & (y <= 1), axis=1)
BOX = (np.zeros(NDIM), np.ones(NDIM))


def estimates(seeds, walkers, steps, rho, n=5000, **options):
    """(ln Z - exact, spread, error) of independent AR(1) chains."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = ar1_chain(rng, NDIM, walkers, steps, rho, SIGMA, 0.5).reshape(-1, NDIM)
        log_z, spread, _, error = bridge_log_evidence(x, values(x), values, inside, *BOX, 1, rng, n=n,
                                                      walkers=walkers, return_error=True, **options)
        out.append((log_z - EXACT, spread, error))
    return np.array(out)


class Clusters(unittest.TestCase):
    def test_walkers_blocks_of_one_walker_and_rows(self):
        np.testing.assert_array_equal(_error_clusters(12, 4), [0, 1, 2, 3] * 3)
        blocks = _error_clusters(100, 1)
        self.assertEqual(len(np.unique(blocks)), modes.ERROR_TIME_BLOCKS)
        self.assertTrue(np.all(np.diff(blocks) >= 0))                       # consecutive rows
        np.testing.assert_array_equal(_error_clusters(7, None), np.arange(7))


class Unchanged(unittest.TestCase):
    def test_the_estimate_its_spread_and_the_random_numbers_are_those_without_the_error(self):
        x = ar1_chain(np.random.default_rng(0), NDIM, 32, 200, 0.9, SIGMA, 0.5).reshape(-1, NDIM)
        for walkers in (32, None):
            plain, with_error = np.random.default_rng(5), np.random.default_rng(5)
            a = bridge_log_evidence(x, values(x), values, inside, *BOX, 2, plain, n=2000, walkers=walkers)
            b = bridge_log_evidence(x, values(x), values, inside, *BOX, 2, with_error, n=2000, walkers=walkers,
                                    return_error=True)
            self.assertEqual(len(a), 3)
            self.assertEqual(a, b[:3])
            self.assertGreater(b[3], 0.0)
            self.assertEqual(plain.integers(2 ** 31), with_error.integers(2 ** 31))

    def test_no_estimate_no_error(self):
        x = ar1_chain(np.random.default_rng(0), NDIM, 8, 50, 0.5, SIGMA, 0.5).reshape(-1, NDIM)
        nowhere = lambda y: np.zeros(len(y), bool)
        got = bridge_log_evidence(x, values(x), values, nowhere, *BOX, 1, np.random.default_rng(0), walkers=8,
                                  return_error=True)
        self.assertEqual(len(got), 4)
        self.assertTrue(np.isnan(got[3]))


class AgainstIndependentChains(unittest.TestCase):
    def test_the_error_is_the_scatter_between_chains_where_the_spread_scatters_itself(self):
        # 8 parameters, 64 walkers of 400 rows with an autocorrelation time of 39 rows (10 per walker).
        # 40 chains: their ln Z scatter by 0.0081 about the exact value (mean -0.0005); the error is
        # 0.0083 in rms and varies by 11% from chain to chain; the spread of the three halvings goes
        # from 0.0003 to 0.020 (59%).
        got = estimates(range(40), 64, 400, 0.95)
        scatter = np.sqrt(np.mean(got[:, 0] ** 2))
        rms_error = np.sqrt(np.mean(got[:, 2] ** 2))
        self.assertAlmostEqual(np.mean(got[:, 0]), 0.0, delta=3 * scatter / np.sqrt(len(got)))
        self.assertAlmostEqual(rms_error / scatter, 1.0, delta=0.25)
        self.assertLess(np.std(got[:, 2]) / np.mean(got[:, 2]), 0.15)
        self.assertGreater(np.std(got[:, 1]) / np.mean(got[:, 1]), 0.35)

    def test_the_error_follows_the_autocorrelation_time(self):
        # The same 25 600 rows, independent or with an autocorrelation time of 199 rows: the chain's
        # part of the error grows as the square root of it; the draws' part stays (0.0031 and 0.0175).
        independent = estimates(range(3), 64, 400, 0.0)[:, 2].mean()
        correlated = estimates(range(3), 64, 400, 0.99)[:, 2].mean()
        self.assertGreater(correlated / independent, 3.0)

    def test_independent_rows(self):
        # Without walkers the rows are independent draws: 30 samples of 20 000 iid points, error 0.0033
        # in rms against a scatter of 0.0033.
        got = []
        for seed in range(30):
            rng = np.random.default_rng(100 + seed)
            x = 0.5 + SIGMA * rng.normal(size=(20000, NDIM))
            log_z, _, _, error = bridge_log_evidence(x, values(x), values, inside, *BOX, 1, rng, n=5000,
                                                     return_error=True)
            got.append((log_z - EXACT, error))
        got = np.array(got)
        self.assertAlmostEqual(np.sqrt(np.mean(got[:, 1] ** 2)) / np.sqrt(np.mean(got[:, 0] ** 2)), 1.0, delta=0.3)

    def test_a_region_that_cuts_the_mixture(self):
        # Half the Gaussian inside the box: half the mixture's draws are cut, and the noise of that
        # share moves ln Z one for one. 40 samples of 4000 iid points, n = 1000: error 0.0097 in rms
        # against a scatter of 0.0106.
        lower = np.r_[0.5, np.zeros(NDIM - 1)]
        cut = lambda y: np.all((y >= lower) & (y <= 1), axis=1)
        got = []
        for seed in range(40):
            rng = np.random.default_rng(300 + seed)
            x = 0.5 + SIGMA * rng.normal(size=(8000, NDIM))
            x = x[cut(x)][:4000]
            log_z, _, _, error = bridge_log_evidence(x, values(x), values, cut, lower, np.ones(NDIM), 1, rng, n=1000,
                                                     return_error=True)
            got.append((log_z - EXACT - np.log(0.5), error))
        got = np.array(got)
        self.assertAlmostEqual(np.sqrt(np.mean(got[:, 1] ** 2)) / np.sqrt(np.mean(got[:, 0] ** 2)), 1.0, delta=0.3)

    def test_one_long_walker_in_blocks_of_its_steps(self):
        # One walker of 40 000 steps with an autocorrelation time of 39: 20 blocks of 2000 steps.
        # Error 0.0066 in rms against a scatter of 0.0057 over 30 walkers.
        got = []
        for seed in range(30):
            rng = np.random.default_rng(200 + seed)
            x = ar1_chain(rng, NDIM, 1, 40000, 0.95, SIGMA, 0.5)[:, 0]
            log_z, _, _, error = bridge_log_evidence(x, values(x), values, inside, *BOX, 1, rng, n=5000, walkers=1,
                                                     return_error=True)
            got.append((log_z - EXACT, error))
        got = np.array(got)
        self.assertAlmostEqual(np.sqrt(np.mean(got[:, 1] ** 2)) / np.sqrt(np.mean(got[:, 0] ** 2)), 1.0, delta=0.35)


class Boost(unittest.TestCase):
    def test_the_modes_carry_the_error(self):
        tempered = np.clip(0.3 + 0.1 * np.random.default_rng(0).normal(size=(2000, 4)), 0, 1).astype(np.float32)
        peak = lambda x: -0.5 * tf.reduce_sum(((x - 0.3) / 0.04) ** 2, axis=1)
        found, _ = modes.posterior_modes(peak, np.zeros(4), np.ones(4), tempered, 7.0, seed=3, log=lambda *_: None,
                                         walkers=64, cool_steps=300, steps=1000, components=1)
        error = found[0]["log_evidence_error"]
        self.assertTrue(np.isfinite(error) and 0.0 < error < 0.1)
        self.assertAlmostEqual(found[0]["log_evidence"], 0.5 * 4 * np.log(2 * np.pi * 0.04 ** 2), delta=5 * error)


if __name__ == "__main__":
    unittest.main()
