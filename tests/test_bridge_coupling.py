"""How a chain is halved for the bridge against coupled walkers (sampling.modes.bridge_log_evidence, split=...), and the AIES sampler's
independent groups (sampling.aies.AIESampler, groups=...).

The walkers of one AIES chain are coupled through the stretch move, so a mixture fitted to half of them is a
little fitted to the other half's noise, and the bridge reads low. On 44-parameter Gaussians of known ln Z with a
boost's settings (512 walkers, 10 000 steps) by about two thirds of the error of one chain; see
split="ensembles"."""
import unittest

import numpy as np
import tensorflow as tf

from config.config import BoostConfig
from dataset.boost import draw_boost
from sampling.aies import AIESampler
import sampling.modes as modes
from sampling.modes import _ensemble_labels, _halves, bridge_log_evidence


class Halves(unittest.TestCase):
    def test_time_split_walkers_and_steps_apart(self):
        walkers, steps = 8, 10
        for repeat in range(4):
            fit, use = _halves(walkers * steps, walkers, repeat, np.random.default_rng(repeat), "time")
            self.assertEqual(len(fit), len(use))
            self.assertEqual(len(fit), walkers // 2 * steps // 2)
            self.assertFalse(set(fit % walkers) & set(use % walkers))           # other walkers
            early, late = (fit, use) if repeat % 2 == 0 else (use, fit)
            self.assertLess((early // walkers).max(), (late // walkers).min())   # other steps

    def test_ensembles_split_follows_the_sampler_groups(self):
        walkers, steps = 8, 3
        fit, use = _halves(walkers * steps, walkers, 0, np.random.default_rng(0), "ensembles")
        np.testing.assert_array_equal(np.unique(fit % walkers), [0, 1, 4, 5])
        np.testing.assert_array_equal(np.unique(use % walkers), [2, 3, 6, 7])
        again, other = _halves(walkers * steps, walkers, 1, np.random.default_rng(0), "ensembles")
        np.testing.assert_array_equal(again, use)
        np.testing.assert_array_equal(other, fit)

    def test_four_ensembles_paired_three_ways(self):
        walkers = 16
        labels = _ensemble_labels(walkers, 4)
        np.testing.assert_array_equal(labels, np.tile(np.repeat([0, 1, 2, 3], 2), 2))
        seen = []
        for repeat in range(6):
            fit, use = _halves(walkers * 2, walkers, repeat, None, "ensembles", 4)
            a, b = tuple(np.unique(labels[fit % walkers])), tuple(np.unique(labels[use % walkers]))
            self.assertEqual(len(a) + len(b), 4)
            self.assertFalse(set(a) & set(b))
            seen.append(a)
        self.assertEqual(seen, [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)])

    def test_unknown_split(self):
        x = np.random.default_rng(0).normal(size=(40, 2))
        with self.assertRaises(ValueError):
            bridge_log_evidence(x, np.zeros(40), lambda y: np.zeros(len(y)), lambda y: np.ones(len(y), bool),
                                -5 * np.ones(2), 5 * np.ones(2), 1, np.random.default_rng(0), walkers=4, split="rows")


class Groups(unittest.TestCase):
    def run_one_step(self, groups):
        # Flat in the box; group 0's walkers start in a tiny cloud at 0.2, group 1's at 0.8. A stretch move
        # puts a walker on the line through its partner, so a partner from the other group throws it far.
        walkers, ndim = 64, 2
        flat = lambda x: tf.where(tf.reduce_all((x >= 0) & (x <= 1), axis=1), 0.0, -float("inf"))
        sampler = AIESampler(walkers, ndim, flat, groups=groups)
        group = (np.arange(walkers) % (walkers // 2)) // (walkers // 4)
        own = np.where((group == 0)[:, None], 0.2, 0.8)
        start = own + 1e-3 * np.random.default_rng(0).normal(size=(walkers, ndim))
        sampler.run(n_steps=1, initial_positions=start.astype(np.float32), progress=False)
        return np.abs(sampler.chain()[0] - own).max(), group

    def test_partners_only_from_the_own_group(self):
        # With one group about one walker in six takes a partner from the other cloud and lands more than
        # 0.1 away: none of 64 does so with a probability of about 1e-5.
        apart, group = self.run_one_step(2)
        self.assertLess(apart, 0.01)
        np.testing.assert_array_equal(group, np.tile(np.repeat([0, 1], 16), 2))
        mixed, _ = self.run_one_step(1)
        self.assertGreater(mixed, 0.1)

    def test_groups_must_divide_the_half(self):
        flat = lambda x: tf.zeros(tf.shape(x)[0])
        with self.assertRaises(ValueError):
            AIESampler(12, 2, flat, groups=4)
        with self.assertRaises(ValueError):
            AIESampler(16, 4, flat, groups=4)                                    # 4 walkers each: < 2 * ndim


class EnsemblesUnbiased(unittest.TestCase):
    def test_two_ensembles_on_a_gaussian(self):
        # 8 parameters, 64 walkers in two ensembles, 3000 steps: the bridge with split="ensembles" agrees
        # with the exact ln Z within its error.
        sigma, ndim = 0.05, 8
        exact = 0.5 * ndim * np.log(2 * np.pi * sigma ** 2)
        peak = lambda x: -0.5 * tf.reduce_sum(((x - 0.5) / sigma) ** 2, axis=1)
        values = lambda y: -0.5 * np.sum((np.asarray(y) - 0.5) ** 2, axis=1) / sigma ** 2
        inside = lambda y: np.all((y >= 0) & (y <= 1), axis=1)
        rng = np.random.default_rng(4)
        tf.random.set_seed(4)
        sampler = AIESampler(64, ndim, peak, groups=2)
        sampler.run(n_steps=3000, initial_positions=(0.5 + sigma * rng.normal(size=(64, ndim))).astype(np.float32),
                    burn_in=500, progress=False, thin=10)
        x = np.array(sampler.chain(), float).reshape(-1, ndim)
        log_z, _, _, error = bridge_log_evidence(x, values(x), values, inside, np.zeros(ndim), np.ones(ndim), 1, rng,
                                                 n=5000, walkers=64, return_error=True, split="ensembles", repeats=4)
        self.assertTrue(0.0 < error < 0.05)
        self.assertAlmostEqual(log_z, exact, delta=4 * error)


class MirrorTerm(unittest.TestCase):
    """The error of split="ensembles" adds MIRROR_CORRELATION of the variances of every halving and its mirror."""

    def errors(self, split, ensembles, repeats):
        # iid rows of a Gaussian, as a chain of 32 walkers and 400 stored steps
        rng = np.random.default_rng(5)
        x = 0.5 + 0.05 * rng.normal(size=(32 * 400, 3))
        values = lambda y: -0.5 * np.sum((np.asarray(y) - 0.5) ** 2, axis=1) / 0.05 ** 2
        inside = lambda y: np.all((y >= 0) & (y <= 1), axis=1)
        out = []
        saved = modes.MIRROR_CORRELATION
        try:
            for rho in (0.0, 0.15, 0.3):
                modes.MIRROR_CORRELATION = rho
                out.append(bridge_log_evidence(x, values(x), values, inside, np.zeros(3), np.ones(3), 1,
                                               np.random.default_rng(0), n=2000, walkers=32, return_error=True,
                                               split=split, ensembles=ensembles, repeats=repeats))
        finally:
            modes.MIRROR_CORRELATION = saved
        return out

    def test_added_for_the_mirrors_of_two_and_four_ensembles(self):
        for ensembles, repeats in ((2, 4), (4, 6)):
            none, some, more = self.errors("ensembles", ensembles, repeats)
            self.assertEqual(none[:3], some[:3])                                # estimate, spread, efficiency
            self.assertGreater(some[3], none[3])
            self.assertAlmostEqual(more[3] ** 2 - none[3] ** 2, 2 * (some[3] ** 2 - none[3] ** 2), delta=1e-12)
            # 2 ensembles: 8 of the 12 pairs of halvings are mirrors; 4: 6 of 30. About rho V / 2 and rho V / 6
            # on top of about V / R.
            share = (some[3] ** 2 - none[3] ** 2) / none[3] ** 2
            self.assertAlmostEqual(share, 0.15 * {2: 4 / 2, 4: 6 / 6}[ensembles], delta=0.05)

    def test_not_for_the_other_splits(self):
        for split in ("walkers", "time"):
            none, some, _ = self.errors(split, 2, 4)
            self.assertEqual(none, some)


class Settings(unittest.TestCase):
    BASE = dict(n=60, start_iteration=0)

    def test_the_keys(self):
        default = BoostConfig.from_dict(self.BASE)
        self.assertEqual((default.bridge_split, default.bridge_ensembles), ("walkers", None))
        on = BoostConfig.from_dict(dict(self.BASE, bridge_split="ensembles"))
        self.assertEqual((on.bridge_split, on.bridge_ensembles), ("ensembles", None))
        self.assertEqual(BoostConfig.from_dict(dict(self.BASE, bridge_split="ensembles", bridge_ensembles=2)).bridge_ensembles, 2)
        for wrong in (dict(bridge_split="time"), dict(bridge_split="ensembles", bridge_ensembles=3),
                      dict(bridge_split="ensembles", bridge_ensembles=True), dict(bridge_ensembles=4)):
            with self.assertRaisesRegex(ValueError, "bridge_"):
                BoostConfig.from_dict(dict(self.BASE, **wrong))


class Boost(unittest.TestCase):
    TEMPERED = np.clip(0.3 + 0.1 * np.random.default_rng(0).normal(size=(2000, 4)), 0, 1).astype(np.float32)
    PEAK = staticmethod(lambda x: -0.5 * tf.reduce_sum(((x - 0.3) / 0.04) ** 2, axis=1))

    def test_the_modes_chain_in_independent_ensembles(self):
        said = []
        found, info = modes.posterior_modes(self.PEAK, np.zeros(4), np.ones(4), self.TEMPERED, 7.0, seed=3,
                                            log=said.append, walkers=64, cool_steps=300, steps=1000, components=1,
                                            bridge_split="ensembles")
        error = found[0]["log_evidence_error"]
        self.assertTrue(np.isfinite(error) and 0.0 < error < 0.1)
        self.assertAlmostEqual(found[0]["log_evidence"], 0.5 * 4 * np.log(2 * np.pi * 0.04 ** 2), delta=5 * error)
        # 64 walkers, 4 parameters: 4 ensembles of 16 >= 2 * 4
        self.assertEqual((info["bridge_split"], info["bridge_ensembles"]), ("ensembles", 4))
        self.assertTrue(any("4 independent ensembles" in line for line in said))
        with self.assertRaises(ValueError):
            modes.posterior_modes(self.PEAK, np.zeros(4), np.ones(4), self.TEMPERED, 7.0, seed=3, log=lambda *_: None,
                                  walkers=64, cool_steps=300, steps=1000, components=1, bridge_split="ensembles",
                                  bridge_ensembles=3)

    def test_two_ensembles_where_four_would_be_too_small(self):
        ndim = 10                                                   # 64 / 4 < 2 * 10 <= 64 / 2
        tempered = np.clip(0.3 + 0.1 * np.random.default_rng(0).normal(size=(2000, ndim)), 0, 1).astype(np.float32)
        _, info = modes.posterior_modes(self.PEAK, np.zeros(ndim), np.ones(ndim), tempered, 7.0, seed=3,
                                        log=lambda *_: None, walkers=64, cool_steps=300, steps=500, components=1,
                                        bridge_split="ensembles")
        self.assertEqual(info["bridge_ensembles"], 2)

    def test_the_boost_passes_the_keys_on(self):
        config = BoostConfig.from_dict(dict(n=40, start_iteration=0, walkers=64, cool_steps=300, steps=1000,
                                            components=1, bridge_split="ensembles", bridge_ensembles=2))
        points, draw = draw_boost(self.PEAK, np.zeros(4), np.ones(4), self.TEMPERED, 7.0, config, seed=1,
                                  log=lambda *_: None)
        self.assertEqual(len(points), 40)
        self.assertEqual((draw["info"]["bridge_split"], draw["info"]["bridge_ensembles"]), ("ensembles", 2))
        default = BoostConfig.from_dict(dict(n=40, start_iteration=0, walkers=64, cool_steps=300, steps=1000,
                                             components=1))
        _, plain = draw_boost(self.PEAK, np.zeros(4), np.ones(4), self.TEMPERED, 7.0, default, seed=1,
                              log=lambda *_: None)
        self.assertNotIn("bridge_split", plain["info"])


if __name__ == "__main__":
    unittest.main()
