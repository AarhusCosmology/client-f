"""acquisition.fast_slow (dataset/fast_slow.py, docs/fast_slow.md): the clusters, their dispatch and the setting."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import AcquisitionConfig, FastSlowConfig  # noqa: E402
from dataset.fast_slow import (cluster_design, cost, draw_clusters, outer_indices, reference_from_chain,  # noqa: E402
                                slow_indices)
from utils.mpi_utils import _split  # noqa: E402

BASE = dict(n_append=10, n_neighbors=5, target_temperature=7.0, pool_factor=4)


class Setting(unittest.TestCase):
    def test_absent_is_off(self):
        self.assertIsNone(AcquisitionConfig.from_dict(dict(BASE)).fast_slow)
        self.assertIsNone(AcquisitionConfig.from_dict(dict(BASE, fast_slow=False)).fast_slow)

    def test_values(self):
        got = AcquisitionConfig.from_dict(dict(BASE, fast_slow=dict(k=8, slow=["H0", "ns"], cost_ratio=0.05))).fast_slow
        self.assertEqual((got.k, got.slow, got.steps, got.cost_ratio), (8, ("H0", "ns"), 150, 0.05))
        self.assertEqual(FastSlowConfig.from_dict(dict(k=2)).slow, "auto")

    def test_refusals(self):
        for bad in (dict(), dict(k=1), dict(k=4, slow="H0"), dict(k=4, slow=[]), dict(k=4, slow=[1]),
                    dict(k=4, cost_ratio=1.5), dict(k=4, steps=0), dict(k=4, members=3)):
            with self.assertRaises(ValueError, msg=bad):
                FastSlowConfig.from_dict(bad)
        for bad in (None, True):
            with self.assertRaises(ValueError):
                AcquisitionConfig.from_dict(dict(BASE, fast_slow=bad))

    def test_slow_indices(self):
        names = ["a", "n1", "b", "n2"]
        np.testing.assert_array_equal(slow_indices(names, ["b", "a"]), [0, 2])
        for bad in (["c"], [], names):
            with self.assertRaises(ValueError):
                slow_indices(names, bad)

    def test_cost(self):
        self.assertAlmostEqual(cost(4132 * 8, 8, 0.03), 4132 * 1.21)


class GrowingBatch(unittest.TestCase):
    """acquisition.n_append_step: the tempered batch that follows network i holds n_append + i * step points."""

    def test_absent_is_constant(self):
        got = AcquisitionConfig.from_dict(dict(BASE))
        self.assertEqual(got.n_append_step, 0)
        self.assertEqual([got.batch(i) for i in (0, 1, 7)], [10, 10, 10])

    def test_arithmetic(self):
        got = AcquisitionConfig.from_dict(dict(BASE, n_append_step=5))
        self.assertEqual([got.batch(i) for i in range(4)], [10, 15, 20, 25])

    def test_refusals(self):
        for bad in (-1, 2.5, "3", True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                AcquisitionConfig.from_dict(dict(BASE, n_append_step=bad))


class Dispatch(unittest.TestCase):
    def test_without_groups_as_before(self):
        points = np.arange(46.0).reshape(23, 2)
        for parts in (1, 2, 5, 48):
            for mine, numpy in zip(_split(points, parts), np.array_split(points, parts, axis=0)):
                np.testing.assert_array_equal(mine, numpy)

    def test_clusters_stay_whole_and_in_order(self):
        for n, k, parts in ((96, 8, 5), (40, 4, 48), (21, 4, 3), (8, 8, 2)):
            points = np.arange(float(n))[:, None]
            slices = _split(points, parts, k)
            self.assertEqual(len(slices), parts)
            np.testing.assert_array_equal(np.concatenate(slices), points)
            for part in slices:
                if len(part):
                    self.assertEqual(int(part[0, 0]) % k, 0)             # a slice begins at a cluster's first point
            sizes = [len(part) for part in slices if len(part)]
            self.assertTrue(all(size % k == 0 for size in sizes[:-1]))    # only the batch's last cluster may be short
            self.assertLessEqual(max(sizes) - min(sizes), 2 * k)


def gaussian(ndim, n_slow, seed):
    """A correlated Gaussian of covariance C over (slow, fast), and the fast block's conditional covariance."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((ndim, ndim))
    covariance = a @ a.T / ndim + 0.5 * np.eye(ndim)
    precision = np.linalg.inv(covariance)
    slow, fast = np.arange(n_slow), np.arange(n_slow, ndim)
    regression = np.linalg.solve(covariance[np.ix_(slow, slow)], covariance[np.ix_(slow, fast)]).T
    conditional = covariance[np.ix_(fast, fast)] - regression @ covariance[np.ix_(slow, fast)]
    return covariance, precision, slow, fast, regression, conditional


class Clusters(unittest.TestCase):
    T = 7.0

    def draw(self, reference_covariance=None, k=4, steps=60, count=6000):
        covariance, precision, slow, fast, regression, conditional = gaussian(8, 2, seed=3)
        rng = np.random.default_rng(11)
        tempered = self.T * covariance
        seeds = rng.multivariate_normal(np.zeros(8), tempered, size=count)
        chain = rng.multivariate_normal(np.zeros(8), tempered if reference_covariance is None else reference_covariance,
                                        size=20000)
        box = 1e3 * np.ones(8)
        points, report = draw_clusters(
            lambda x: -0.5 * np.einsum("ij,jk,ik->i", x, precision, x) / self.T, seeds,
            reference_from_chain(chain, slow), -box, box, k, steps, rng)
        return points.reshape(count, k, 8), seeds, report, (slow, fast, regression, conditional)

    def check_conditional(self, members, seeds, parts, places):
        slow, fast, regression, conditional = parts
        np.testing.assert_array_equal(members[:, 0], seeds)
        for j in range(members.shape[1]):
            # the very numbers of the seed, which is what the likelihood's cache compares
            self.assertTrue(np.array_equal(members[:, j][:, slow], seeds[:, slow]))
        residual = members[:, :, fast] - (seeds[:, slow] @ regression.T)[:, None, :]
        for j in range(1, members.shape[1]):
            got = np.cov(residual[:, j], rowvar=False)
            np.testing.assert_allclose(got, self.T * conditional, atol=places * self.T * np.abs(conditional).max())
            self.assertLess(np.abs(residual[:, j].mean(axis=0)).max(), 0.15)
        return residual

    def test_members_follow_the_conditional_distribution(self):
        members, seeds, report, parts = self.draw()
        residual = self.check_conditional(members, seeds, parts, 0.08)
        # with the exact reference every proposal is taken, and the last member has forgotten the first
        self.assertGreater(report["acceptance"], 0.95)
        self.assertLess(abs(report["cosine_last"]), 0.05)
        self.assertEqual(report["unmoved"], 0.0)
        whitened = np.linalg.solve(np.linalg.cholesky(self.T * parts[3]), residual[:, 0].T).T
        last = np.linalg.solve(np.linalg.cholesky(self.T * parts[3]), residual[:, -1].T).T
        self.assertLess(abs(np.mean(np.einsum("ij,ij->i", whitened, last)) / 6), 0.05)

    def test_a_wrong_reference_costs_acceptance_not_the_distribution(self):
        wrong = self.T * np.diag([1.0, 2.0, 0.5, 3.0, 1.0, 0.3, 2.0, 1.0])
        members, seeds, report, parts = self.draw(reference_covariance=wrong, steps=400, count=4000)
        self.assertLess(report["acceptance"], 0.9)
        self.assertGreater(report["acceptance"], 0.1)
        self.check_conditional(members[:, [0, -1]], seeds, parts, 0.12)

    def test_the_box_is_kept(self):
        # flat target in a box: the members must be uniform in the fast coordinates, never outside
        rng = np.random.default_rng(5)
        lower, upper = np.zeros(4), np.ones(4)
        seeds = rng.random((3000, 4))
        chain = rng.random((5000, 4))
        points, report = draw_clusters(lambda x: np.zeros(len(x)), seeds, reference_from_chain(chain, [0]),
                                       lower, upper, 3, 80, rng)
        self.assertTrue(np.all((points >= 0) & (points <= 1)))
        members = points.reshape(3000, 3, 4)[:, 1:]                       # single precision, as the training set stores them
        np.testing.assert_array_equal(members[:, :, 1:], members[:, :, 1:].astype(np.float32).astype(np.float64))
        last = points.reshape(3000, 3, 4)[:, -1, 1:]
        np.testing.assert_allclose(last.mean(axis=0), 0.5, atol=0.03)
        np.testing.assert_allclose(last.var(axis=0), 1 / 12, atol=0.01)

    def test_reference_needs_enough_states(self):
        with self.assertRaises(ValueError):
            reference_from_chain(np.zeros((4, 6)), [0])
        # a coordinate the chain never moved in: the jitter keeps the factor
        chain = np.random.default_rng(1).standard_normal((500, 5))
        chain[:, 3] = 0.25
        self.assertTrue(np.all(np.isfinite(reference_from_chain(chain, [0, 1]).factor)))

    def test_same_seed_same_clusters(self):
        a = self.draw(count=200, steps=20)[0]
        b = self.draw(count=200, steps=20)[0]
        np.testing.assert_array_equal(a, b)


class DesignClusters(unittest.TestCase):
    def test_setting(self):
        self.assertIsNone(FastSlowConfig.from_dict(dict(k=8)).design_k)
        self.assertEqual(FastSlowConfig.from_dict(dict(k=8, design_k=4)).design_k, 4)
        for bad in (1, 2.5, True, "four"):
            with self.assertRaises(ValueError, msg=bad):
                FastSlowConfig.from_dict(dict(k=8, design_k=bad))

    def test_groups_share_the_slow_coordinates_and_keep_the_fast(self):
        design = np.random.default_rng(0).random((24, 5))
        got = cluster_design(design, [3, 1], 4)
        np.testing.assert_array_equal(got[:, [0, 2, 4]], design[:, [0, 2, 4]])
        np.testing.assert_array_equal(got[:, [1, 3]], np.repeat(design[::4][:, [1, 3]], 4, axis=0))
        self.assertEqual(len(np.unique(got[:, 1])), 6)
        self.assertFalse(np.shares_memory(got, design))
        with self.assertRaises(ValueError):
            cluster_design(design[:22], [1], 4)

    def test_a_hypercube_stays_one_in_every_coordinate(self):
        from scipy.stats import qmc

        n, k, slow = 240, 8, [0, 3]
        design = qmc.LatinHypercube(5, seed=1).random(n)
        got = cluster_design(design, slow, k, cosmologies=qmc.LatinHypercube(5, seed=2).random(n // k))
        for column in (1, 2, 4):                      # fast: one point in each of the n strata
            np.testing.assert_array_equal(np.sort(np.floor(got[:, column] * n)), np.arange(n))
        for column in slow:                           # slow: k points in each of the n / k strata
            np.testing.assert_array_equal(np.bincount(np.floor(got[:, column] * (n // k)).astype(int)), np.full(n // k, k))
        np.testing.assert_array_equal(got[:, slow].reshape(n // k, k, 2).std(axis=1), 0)
        with self.assertRaises(ValueError):
            cluster_design(design, slow, k, cosmologies=design[:7])


class BoostClusters(unittest.TestCase):
    """acquisition.fast_slow.boost_k: a boost's points as clusters (dataset/boost.py draw_boost, clusters=)."""

    def draw(self, n=96, k=4, seed=1, **settings):
        import test_boost as tb
        from config.config import BoostConfig
        from dataset.boost import draw_boost

        config = BoostConfig.from_dict(dict(n=n, start_iteration=0, **dict(tb.SETTINGS, **settings)))
        lines = []
        points, draw = draw_boost(tb.two_peaks(), tb.LOWER, tb.UPPER, tb.tempered(), 7.0, config, seed=seed,
                                  log=lines.append, clusters=dict(k=k, slow=np.array([0]), steps=40))
        return tb, points, draw, lines

    def test_setting(self):
        self.assertIsNone(FastSlowConfig.from_dict(dict(k=8)).boost_k)
        self.assertEqual(FastSlowConfig.from_dict(dict(k=8, boost_k=4)).boost_k, 4)
        for bad in (1, 2.5, True, "four"):
            with self.assertRaises(ValueError, msg=bad):
                FastSlowConfig.from_dict(dict(k=8, boost_k=bad))

    def test_n_points_in_clusters_that_share_the_slow_coordinate(self):
        tb, points, draw, lines = self.draw()
        self.assertEqual(len(points), 96)
        self.assertEqual(np.bincount(draw["label"]).tolist(), [48, 48])
        clusters = points.reshape(-1, 4, tb.NDIM)
        np.testing.assert_array_equal(clusters[:, :, 0], np.repeat(clusters[:, :1, 0], 4, axis=1))
        self.assertTrue(np.all(np.ptp(clusters[:, :, 1:], axis=1) > 0))          # the members moved in the others
        np.testing.assert_array_equal(draw["label"].reshape(-1, 4), np.repeat(draw["label"][::4, None], 4, axis=1))
        self.assertTrue(np.all((points >= tb.LOWER) & (points <= tb.UPPER)))
        self.assertEqual(draw["clusters"]["k"], 4)
        self.assertEqual(len(draw["clusters"]["modes"]), 2)
        self.assertFalse(draw["evidence_correction_valid"])
        self.assertTrue(any("cluster of 4" in line for line in lines))
        np.testing.assert_array_equal(draw["cluster_index"], np.arange(96) // 4)     # the unit of the error of ln Z

    def test_predicted_is_the_network_at_every_point(self):
        tb, points, draw, _ = self.draw()
        np.testing.assert_allclose(draw["predicted"], np.asarray(tb.two_peaks()(points)), atol=2e-3)

    def test_members_stay_in_their_mode_with_its_width(self):
        tb, points, draw, _ = self.draw(n=1600, k=8)
        for mode, (centre, sigma) in enumerate(((0.3, tb.SIGMA_A), (0.7, tb.SIGMA_B))):
            members = points[draw["label"] == mode].reshape(-1, 8, tb.NDIM)[:, 1:, 1:]
            self.assertLess(abs(members.mean() - centre), 0.2 * sigma)
            self.assertLess(abs(members.std() / sigma - 1), 0.1)

    def test_without_clusters_as_before(self):
        import test_boost as tb
        from config.config import BoostConfig
        from dataset.boost import draw_boost

        config = BoostConfig.from_dict(dict(n=96, start_iteration=0, **tb.SETTINGS))
        plain, draw = draw_boost(tb.two_peaks(), tb.LOWER, tb.UPPER, tb.tempered(), 7.0, config, seed=1, log=lambda *_: None)
        self.assertNotIn("clusters", draw)
        self.assertNotIn("cluster_index", draw)
        self.assertTrue(draw["evidence_correction_valid"])
        self.assertEqual(len(plain), 96)

    def test_the_boost_is_finished_as_any_other(self):
        import tempfile

        from dataset.boost import finish_boost

        tb, points, draw, _ = self.draw()
        truth = np.asarray(tb.two_peaks()(points), float)
        order = np.random.default_rng(0).permutation(len(points))
        with tempfile.TemporaryDirectory() as directory:
            report = finish_boost(Path(directory), 3, [f"x{i}" for i in range(tb.NDIM)], draw, points[order], truth[order],
                                  log=lambda *_: None)
            self.assertLess(report["error"]["sd"], 1e-2)
            self.assertTrue((Path(directory) / "boost_it_3.csv").exists())
            self.assertEqual(report["evidence"]["corrected"]["error_unit"], "cluster")


class OuterBlock(unittest.TestCase):
    """acquisition.fast_slow.outer: clusters of clusters that share a block slower than the slow parameters."""

    SETTING = dict(k=4, slow=["T", "a", "b"], boost_k=4, design_k=4,
                   outer=dict(slow=["T"], k=8, boost_k=2, design_k=3, cost_ratio=0.1))

    def test_absent_is_off(self):
        got = FastSlowConfig.from_dict(dict(k=4, boost_k=2, design_k=4))
        self.assertIsNone(got.outer)
        self.assertEqual((got.group, got.boost_group, got.design_group), (4, 2, 4))
        self.assertEqual(FastSlowConfig.from_dict(dict(k=4)).boost_group, 1)
        self.assertEqual(FastSlowConfig.from_dict(dict(k=4)).design_group, 1)

    def test_values_and_groups(self):
        got = FastSlowConfig.from_dict(self.SETTING)
        self.assertEqual((got.outer.slow, got.outer.k, got.outer.boost_k, got.outer.design_k, got.outer.cost_ratio),
                         (("T",), 8, 2, 3, 0.1))
        self.assertEqual((got.group, got.boost_group, got.design_group), (32, 8, 12))
        # without its own sizes in the boosts and the design those keep fast_slow's clusters
        got = FastSlowConfig.from_dict(dict(k=4, boost_k=4, design_k=4, outer=dict(slow=["T"], k=8)))
        self.assertEqual((got.group, got.boost_group, got.design_group), (32, 4, 4))
        got = AcquisitionConfig.from_dict(dict(BASE, fast_slow=self.SETTING)).fast_slow
        self.assertEqual(got.outer.k, 8)

    def test_refusals(self):
        outer = dict(slow=["T"], k=8)
        for bad in (dict(k=4, outer=dict(slow=["T"])), dict(k=4, outer=dict(k=8)), dict(k=4, outer=dict(slow=[], k=8)),
                    dict(k=4, outer=dict(slow="T", k=8)), dict(k=4, outer=dict(slow=["T", "T"], k=8)),
                    dict(k=4, outer=dict(slow=["T"], k=1)), dict(k=4, outer=dict(slow=["T"], k=8, cost_ratio=2)),
                    dict(k=4, outer=dict(outer, members=2)), dict(k=4, outer=None),
                    dict(k=4, outer=dict(outer, boost_k=2)),               # needs fast_slow.boost_k
                    dict(k=4, outer=dict(outer, design_k=2)),              # needs fast_slow.design_k
                    dict(k=4, slow=["a", "b"], outer=outer),               # T is not slow
                    dict(k=4, slow=["T"], outer=outer)):                   # nothing slow left for a cosmology
            with self.assertRaises(ValueError, msg=bad):
                FastSlowConfig.from_dict(bad)

    def test_outer_indices(self):
        names = ["a", "T", "n1", "b", "n2"]
        np.testing.assert_array_equal(outer_indices(names, ["T"], [0, 1, 3]), [1])
        for bad, slow in ((["c"], [0, 1, 3]), (["n1"], [0, 1, 3]), (["T", "a", "b"], [0, 1, 3])):
            with self.assertRaises(ValueError, msg=bad):
                outer_indices(names, bad, slow)

    def test_cost(self):
        self.assertAlmostEqual(cost(4132 * 8, 8, 0.03), 4132 * 1.21)      # as without the block
        # 100 clusters of 4 cosmologies of 8 points: one full evaluation, three at 0.1, 28 at 0.01
        self.assertAlmostEqual(cost(3200, 8, 0.01, 4, 0.1), 100 * (1 + 0.3 + 0.28))
        self.assertIsNone(cost(3200, 8, None))
        self.assertIsNone(cost(3200, 8, 0.01, 4, None))
        self.assertAlmostEqual(cost(800, 8, 0.03, 1, None), 100 * 1.21)        # no outer block: its ratio is not needed

    def test_nested_clusters_share_their_blocks(self):
        # the tempered batch's two draws (client.py): the outer block first, then the slow parameters
        covariance, precision, slow, fast, regression, conditional = gaussian(8, 3, seed=4)
        outer, k_outer, k, count, T = np.array([0]), 3, 4, 500, 7.0
        rng = np.random.default_rng(2)
        seeds = rng.multivariate_normal(np.zeros(8), T * covariance, size=count)
        chain = rng.multivariate_normal(np.zeros(8), T * covariance, size=20000)
        box = 1e3 * np.ones(8)

        def density(x):
            return -0.5 * np.einsum("ij,jk,ik->i", x, precision, x) / T

        cosmologies, outer_report = draw_clusters(density, seeds, reference_from_chain(chain, outer), -box, box,
                                                  k_outer, 40, rng)
        points, report = draw_clusters(density, cosmologies, reference_from_chain(chain, slow), -box, box, k, 40, rng)
        self.assertEqual((outer_report["clusters"], report["clusters"]), (count, count * k_outer))
        points = points.reshape(count, k_outer, k, 8)
        np.testing.assert_array_equal(points[:, 0, 0], seeds)                       # the chosen points come first
        for i in range(k_outer):
            for j in range(k):                                                      # the outer coordinate, bit for bit
                self.assertTrue(np.array_equal(points[:, i, j][:, outer], seeds[:, outer]))
                self.assertTrue(np.array_equal(points[:, i, j][:, slow], points[:, i, 0][:, slow]))
        # the other cosmologies moved in the slow parameters outside the block, and their members in the fast ones
        self.assertTrue(np.all(np.ptp(points[:, :, 0, 1:3], axis=1) > 0))
        self.assertTrue(np.all(np.ptp(points[:, :, :, 3:], axis=2) > 0))
        # a cosmology after the first follows the network's distribution at the outer coordinate (here a Gaussian)
        rest = np.arange(1, 8)
        b = np.linalg.solve(covariance[np.ix_(outer, outer)], covariance[np.ix_(outer, rest)]).T
        c = covariance[np.ix_(rest, rest)] - b @ covariance[np.ix_(outer, rest)]
        residual = points[:, -1, 0, 1:] - seeds[:, outer] @ b.T
        np.testing.assert_allclose(np.cov(residual, rowvar=False), T * c, atol=0.15 * T * np.abs(c).max())
        # one rank evaluates a cluster of clusters whole
        flat = np.arange(float(count * k_outer * k))[:, None]
        for part in _split(flat, 7, k_outer * k):
            if len(part):
                self.assertEqual(int(part[0, 0]) % (k_outer * k), 0)

    def test_nested_design_is_stratified_in_every_block(self):
        from scipy.stats import qmc

        n, k, k_outer, slow, outer = 240, 4, 3, [0, 3], [3]
        design = qmc.LatinHypercube(5, seed=1).random(n)
        cosmologies = cluster_design(qmc.LatinHypercube(5, seed=2).random(n // k), outer, k_outer,
                                     cosmologies=qmc.LatinHypercube(5, seed=3).random(n // (k * k_outer)))
        got = cluster_design(design, slow, k, cosmologies=cosmologies)
        for column in (1, 2, 4):                      # fast: one point in each of the n strata
            np.testing.assert_array_equal(np.sort(np.floor(got[:, column] * n)), np.arange(n))
        # slow, outside the block: k points in each of the n / k strata
        np.testing.assert_array_equal(np.bincount(np.floor(got[:, 0] * (n // k)).astype(int)), np.full(n // k, k))
        # the block: k * k_outer points in each of its n / (k * k_outer) strata, consecutive
        groups = n // (k * k_outer)
        np.testing.assert_array_equal(np.bincount(np.floor(got[:, 3] * groups).astype(int)), np.full(groups, k * k_outer))
        np.testing.assert_array_equal(np.ptp(got[:, 3].reshape(groups, k * k_outer), axis=1), 0)
        np.testing.assert_array_equal(got[:, slow].reshape(n // k, k, 2).std(axis=1), 0)
        self.assertGreater(len(np.unique(got[:, 0])), groups)                   # several cosmologies per value

    def test_boost_clusters_of_clusters(self):
        import test_boost as tb
        from config.config import BoostConfig
        from dataset.boost import draw_boost

        config = BoostConfig.from_dict(dict(n=96, start_iteration=0, **tb.SETTINGS))
        lines = []
        points, draw = draw_boost(tb.two_peaks(), tb.LOWER, tb.UPPER, tb.tempered(), 7.0, config, seed=1,
                                  log=lines.append,
                                  clusters=dict(k=4, slow=np.array([0, 1]), steps=40,
                                                outer=dict(k=3, slow=np.array([0]))))
        self.assertEqual(len(points), 96)                             # 8 posterior points x 3 cosmologies x 4
        groups = points.reshape(-1, 12, tb.NDIM)
        np.testing.assert_array_equal(groups[:, :, 0], np.repeat(groups[:, :1, 0], 12, axis=1))
        cosmologies = points.reshape(-1, 4, tb.NDIM)
        np.testing.assert_array_equal(cosmologies[:, :, 1], np.repeat(cosmologies[:, :1, 1], 4, axis=1))
        self.assertTrue(np.all(np.ptp(groups[:, ::4, 1], axis=1) > 0))       # the cosmologies differ in x1
        np.testing.assert_array_equal(draw["label"].reshape(-1, 12), np.repeat(draw["label"][::12, None], 12, axis=1))
        self.assertEqual((draw["clusters"]["k"], draw["clusters"]["outer"]["k"]), (4, 3))
        self.assertEqual(len(draw["clusters"]["outer"]["modes"]), 2)
        np.testing.assert_allclose(draw["predicted"], np.asarray(tb.two_peaks()(points)), atol=2e-3)
        self.assertTrue(any("3 cosmologies at its outer coordinates" in line for line in lines))
        self.assertFalse(draw["evidence_correction_valid"])
        np.testing.assert_array_equal(draw["cluster_index"], np.arange(96) // 12)    # the outer cluster is the unit


class SlowParameters(unittest.TestCase):
    def test_cobaya_reads_its_own_dependence_record(self):
        from likelihood.cobaya import CobayaLikelihood

        theory, primordial, like = object(), object(), object()
        likelihood = object.__new__(CobayaLikelihood)
        likelihood._params = [SimpleNamespace(name=name) for name in ("H0", "A_planck", "logA", "calib")]
        likelihood.cobaya_model = SimpleNamespace(
            theory={"camb.transfers": theory, "camb": primordial},
            sampled_dependence={"H0": [theory, primordial, like], "logA": [primordial, like],
                                "A_planck": [like], "calib": [like]})
        self.assertEqual(likelihood.slow_parameters(), ["H0", "logA"])

    def test_other_backends_do_not_guess(self):
        from likelihood.base import BaseLikelihood

        self.assertIsNone(BaseLikelihood.slow_parameters(object()))


if __name__ == "__main__":
    unittest.main()
