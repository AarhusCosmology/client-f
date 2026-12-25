"""The evidence of a boost (dataset/boost.py, boost_evidence): ln Z of the network from its modes'
bridge evidences, and ln Z with the true values at the boost's points."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from dataset.boost import boost_report, evidence_line, finish_boost


def two_modes(n=400, seed=0, filtered=False):
    rng = np.random.default_rng(seed)
    label = np.repeat([0, 1], n // 2)
    draw = dict(predicted=rng.normal(0.0, 1.0, n), label=label,
                modes=[dict(weight=0.75, log_evidence=-10.0, log_evidence_error=0.01),
                       dict(weight=0.25, log_evidence=-10.0 - np.log(3.0), log_evidence_error=0.02)])
    if filtered:
        draw["evidence_correction_valid"] = False
    return draw


class BoostEvidence(unittest.TestCase):
    def test_the_network_and_the_correction(self):
        draw = two_modes()
        truth = draw["predicted"] + np.where(draw["label"] == 0, -0.3, 0.2)     # the network off by a constant per mode
        e = boost_report(draw, truth)["evidence"]
        self.assertFalse(e["approximate"])
        self.assertEqual(e["points"], "posterior draws")
        self.assertIsNone(e["withheld"])
        self.assertAlmostEqual(e["network"]["log_evidence"], -10.0 + np.log(4.0 / 3.0))
        self.assertAlmostEqual(e["network"]["error"], np.hypot(0.75 * 0.01, 0.25 * 0.02))
        expected = logsumexp([-10.0 - 0.3, -10.0 - np.log(3.0) + 0.2])
        self.assertAlmostEqual(e["corrected"]["log_evidence"], expected)
        self.assertAlmostEqual(e["corrected"]["correction"], expected - e["network"]["log_evidence"])
        self.assertAlmostEqual(e["corrected"]["correction_error"], 0.0)             # a constant offset is known exactly
        share = np.exp(np.array([-10.3, -10.0 - np.log(3.0) + 0.2]) - expected)
        self.assertAlmostEqual(e["corrected"]["error"], np.sqrt(np.sum(share ** 2 * np.array([0.01, 0.02]) ** 2)))

    def test_the_mean_of_exp_and_its_error(self):
        draw = two_modes(n=4000, seed=1)
        d = np.random.default_rng(2).normal(0.1, 0.3, 4000)                         # truth minus network
        e = boost_report(draw, draw["predicted"] + d)["evidence"]["corrected"]
        per_mode = [logsumexp(d[draw["label"] == k]) - np.log(2000) for k in (0, 1)]
        values = np.array([-10.0, -10.0 - np.log(3.0)])
        self.assertAlmostEqual(e["log_evidence"], logsumexp(values + per_mode))
        # about 0.1 + 0.3^2 / 2 for a Gaussian D, to its standard error
        self.assertLess(abs(e["correction"] - 0.145), 4 * e["correction_error"])
        self.assertAlmostEqual(e["correction_error"], 0.3 / np.sqrt(4000), delta=0.002)

    def test_few_effective_points_are_not_reliable(self):
        draw = two_modes(n=2000, seed=3)
        rng = np.random.default_rng(4)
        calm = boost_report(draw, draw["predicted"] + rng.normal(0.0, 0.3, 2000))["evidence"]["corrected"]
        self.assertTrue(calm["reliable"])
        self.assertGreater(calm["effective_fraction"], 0.85)                          # about exp(-0.3^2)
        e = boost_report(draw, draw["predicted"] + rng.normal(0.0, 1.5, 2000))["evidence"]
        self.assertFalse(e["corrected"]["reliable"])
        self.assertLess(e["corrected"]["effective_fraction"], 0.2)                    # about exp(-1.5^2)
        self.assertIn("NOT RELIABLE", evidence_line(e))
        # a mode with under 1% of the corrected evidence does not decide it
        light = two_modes(n=2000, seed=5)
        light["modes"][1]["log_evidence"] = -30.0
        d = np.where(light["label"] == 0, rng.normal(0.0, 0.2, 2000), rng.normal(0.0, 2.0, 2000))
        self.assertTrue(boost_report(light, light["predicted"] + d)["evidence"]["corrected"]["reliable"])

    def test_a_mode_with_a_false_part_is_not_reliable(self):
        # 5% of the points of a mode that carries the evidence lie where the truth is thousands
        # below the network: nine tenths of its points are effective, and the value is not reliable.
        draw = two_modes(n=2000, seed=6)
        rng = np.random.default_rng(7)
        d = rng.normal(0.05, 0.2, 2000)
        calm = boost_report(draw, draw["predicted"] + d)["evidence"]
        self.assertEqual(calm["corrected"]["false_fraction"], 0.0)
        self.assertTrue(calm["corrected"]["reliable"])
        rows = np.flatnonzero(draw["label"] == 0)[:50]                               # 5% of mode 1's 1000 points
        false = d.copy()
        false[rows] = -3000.0
        e = boost_report(draw, draw["predicted"] + false)["evidence"]
        self.assertAlmostEqual(e["corrected"]["false_fraction"], 0.05)
        self.assertGreater(e["corrected"]["effective_fraction"], 0.85)
        self.assertFalse(e["corrected"]["reliable"])
        self.assertIn("a part of that mode of the network is false", evidence_line(e))
        # a constant offset of the network is no false part, however large
        shifted = boost_report(draw, draw["predicted"] + d - 500.0)["evidence"]["corrected"]
        self.assertEqual(shifted["false_fraction"], 0.0)
        self.assertTrue(shifted["reliable"])
        # under 1% of a mode's points, and points the likelihood refused, do not decide it
        few = d.copy()
        few[rows[:9]] = -3000.0
        self.assertTrue(boost_report(draw, draw["predicted"] + few)["evidence"]["corrected"]["reliable"])
        refused = (draw["predicted"] + d).astype(float)
        refused[rows] = -np.inf
        marked = np.zeros(2000, bool)
        marked[rows] = True
        r = boost_report(draw, refused, zero_density=marked)["evidence"]["corrected"]
        self.assertEqual(r["false_fraction"], 0.0)
        self.assertTrue(r["reliable"])

    def test_refused_points_have_weight_zero_and_count(self):
        draw = two_modes(n=8)
        draw["predicted"] = np.zeros(8)
        truth = np.zeros(8)
        truth[1] = -999.0                                                          # the launcher's refused value
        e = boost_report(draw, truth, ignore=-999.0)["evidence"]
        self.assertAlmostEqual(e["corrected"]["log_evidence"], logsumexp([-10.0 + np.log(3 / 4), -10.0 - np.log(3.0)]))
        truth[1] = -np.inf                                                         # a marked refusal: the same
        marked = boost_report(draw, truth, zero_density=np.isneginf(truth))["evidence"]
        self.assertAlmostEqual(marked["corrected"]["log_evidence"], e["corrected"]["log_evidence"])

    def test_withheld(self):
        draw = two_modes(n=8)
        truth = np.array(draw["predicted"])
        truth[2] = np.nan
        e = boost_report(draw, truth)["evidence"]
        self.assertIsNone(e["corrected"])
        self.assertIn("without a value", e["withheld"])
        self.assertIsNotNone(e["network"])
        self.assertIn("withheld", evidence_line(e))
        draw["label"] = np.zeros(8, int)                                           # mode 2 got no point
        self.assertIn("no points", boost_report(draw, np.array(draw["predicted"]))["evidence"]["withheld"])
        refused = boost_report(two_modes(n=8), np.full(8, -999.0), ignore=-999.0)["evidence"]
        self.assertIsNone(refused["corrected"])
        self.assertIn("refused", refused["withheld"])
        no_bridge = dict(predicted=np.zeros(4), label=np.array([0, 0, 1, 1]), modes=[dict(weight=.5)] * 2)
        e = boost_report(no_bridge, np.zeros(4))["evidence"]
        self.assertIsNone(e["network"])
        self.assertIn("not known", evidence_line(e))

    def test_filtered_points_give_an_approximate_value_and_no_mode_weights(self):
        draw = two_modes(filtered=True)
        truth = draw["predicted"] - 0.2
        report = boost_report(draw, truth)
        e = report["evidence"]
        self.assertTrue(e["approximate"])
        self.assertEqual(e["points"], "density filter")
        self.assertAlmostEqual(e["corrected"]["correction"], -0.2)
        self.assertIn("approximate", evidence_line(e))
        # the corrected mode weights stay withheld for filtered rows
        self.assertFalse(report["evidence_correction_valid"])
        self.assertTrue(all("corrected_weight" not in m and "log_mean_exp" not in m for m in report["modes"]))

    def test_the_boost_file_and_log(self):
        from config.config import BoostConfig
        from dataset.boost import draw_boost

        x = np.random.default_rng(0).normal(size=(500, 2)).astype(np.float32)
        mode = dict(x=x, f=-0.5 * np.sum(x * x, axis=1), weight=1., log_evidence=np.log(2 * np.pi),
                    log_evidence_error=0.003, log_evidence_spread=0., efficiency=1., walkers=10,
                    peak=np.zeros(2), peak_value=0., acceptance=.5)
        with patch('dataset.boost.posterior_modes', return_value=([mode], {})):
            points, draw = draw_boost(lambda y: -0.5 * np.sum(y * y, axis=1), -5 * np.ones(2), 5 * np.ones(2),
                                      x, 7., BoostConfig(n=200, start_iteration=0), seed=3, log=lambda _: None)
        truth = -0.5 * np.sum(points.astype(float) ** 2, axis=1) + 0.05
        said = []
        with tempfile.TemporaryDirectory() as td:
            finish_boost(Path(td), 4, ['a', 'b'], draw, points, truth, log=said.append)
            saved = json.loads((Path(td) / 'boost_it_4.json').read_text())
        e = saved["evidence"]
        self.assertAlmostEqual(e["network"]["log_evidence"], np.log(2 * np.pi))
        self.assertAlmostEqual(e["corrected"]["correction"], 0.05, places=5)
        self.assertAlmostEqual(e["corrected"]["error"], 0.003, places=5)
        line = [s for s in said if "ln Z of the network" in s]
        self.assertEqual(len(line), 1)
        self.assertIn("correction +0.0500", line[0])
        self.assertNotIn("approximate", line[0])
        self.assertNotIn("NOT RELIABLE", line[0])
        self.assertTrue(e["corrected"]["reliable"])


def one_mode(n, predicted=None):
    return dict(predicted=np.zeros(n) if predicted is None else predicted, label=np.zeros(n, int),
                modes=[dict(weight=1.0, log_evidence=-10.0, log_evidence_error=0.01)])


def error_over_clusters(w, cluster):
    """sqrt(G / (G - 1) sum_j s_j^2) / (n m), s_j the sum of w - m over cluster j, written out."""
    m = w.mean()
    sums = np.array([np.sum(w[cluster == j] - m) for j in np.unique(cluster)])
    return np.sqrt(len(sums) / (len(sums) - 1) * np.sum(sums ** 2)) / (len(w) * m)


class ClusteredBoostEvidence(unittest.TestCase):
    """acquisition.fast_slow.boost_k: the points of a boost come in clusters that share their slow parameters
    (draw["cluster_index"]), and the cluster is the unit of the error of ln <exp(D)>."""

    def clustered(self, n, k, shared, s=0.4, seed=0):
        """D with the share `shared` of its variance s^2 common to the k points of a cluster."""
        rng = np.random.default_rng(seed)
        common = np.repeat(rng.normal(size=n // k), k)
        return s * (np.sqrt(shared) * common + np.sqrt(1 - shared) * rng.normal(size=n))

    def test_without_clusters_as_it_was(self):
        d = np.random.default_rng(1).normal(0.1, 0.3, 500)
        d[[3, 77]] = -999.0                                                       # refused: weight zero, counted
        e = boost_report(one_mode(500), d, ignore=-999.0)["evidence"]["corrected"]
        ok = d != -999.0
        w = np.concatenate([np.exp(d[ok] - d[ok].max()), np.zeros(2)])
        self.assertEqual(e["correction_error"], float(np.std(w, ddof=1) / w.mean() / np.sqrt(500)))   # to the last bit
        self.assertEqual(e["log_evidence"], float(-10.0 + d[ok].max() + np.log(w.mean())))
        self.assertEqual(e["error"], float(np.sqrt(0.01 ** 2 + e["correction_error"] ** 2)))
        self.assertEqual(e["error_unit"], "point")

    def test_clusters_of_one_point_are_points(self):
        d = np.random.default_rng(2).normal(0.0, 0.5, 300)
        plain = boost_report(one_mode(300), d)["evidence"]["corrected"]
        single = boost_report(dict(one_mode(300), cluster_index=np.arange(300)), d)["evidence"]["corrected"]
        self.assertAlmostEqual(single["correction_error"] / plain["correction_error"], 1.0, places=12)
        self.assertEqual(single["log_evidence"], plain["log_evidence"])
        self.assertEqual(single["error_unit"], "cluster")

    def test_a_cluster_with_one_error_counts_once(self):
        # the network's error the same at the four points of a cluster: 250 values, not 1000
        d = self.clustered(1000, 4, shared=1.0)
        draw = dict(one_mode(1000), cluster_index=np.arange(1000) // 4)
        e = boost_report(draw, d)["evidence"]["corrected"]
        firsts = boost_report(one_mode(250), d[::4])["evidence"]["corrected"]
        self.assertAlmostEqual(e["correction_error"], firsts["correction_error"], places=12)
        self.assertAlmostEqual(e["log_evidence"], firsts["log_evidence"], places=12)
        points = boost_report(one_mode(1000), d)["evidence"]["corrected"]
        self.assertAlmostEqual(e["correction_error"] / points["correction_error"], 2.0, delta=0.01)     # sqrt(4)
        # the value and the two fractions are over the points, as without clusters
        for key in ("log_evidence", "correction", "effective_fraction", "false_fraction", "reliable"):
            self.assertEqual(e[key], points[key], key)
        self.assertAlmostEqual(e["error"], np.hypot(0.01, e["correction_error"]))

    def test_independent_errors_in_a_cluster_change_little(self):
        d = self.clustered(8000, 4, shared=0.0)
        e = boost_report(dict(one_mode(8000), cluster_index=np.arange(8000) // 4), d)["evidence"]["corrected"]
        points = boost_report(one_mode(8000), d)["evidence"]["corrected"]
        self.assertAlmostEqual(e["correction_error"] / points["correction_error"], 1.0, delta=0.05)

    def test_the_error_is_the_scatter_of_the_value(self):
        # 300 boosts of 800 points in clusters of 4, half the variance of D common to a cluster: the value's
        # scatter about the exact s^2 / 2 is the cluster error, and 1.5 times the error over the points
        k, s, pulls = 4, 0.4, []
        index = np.arange(800) // k
        for seed in range(300):
            d = self.clustered(800, k, shared=0.5, s=s, seed=seed)
            e = boost_report(dict(one_mode(800), cluster_index=index), d)["evidence"]["corrected"]
            points = boost_report(one_mode(800), d)["evidence"]["corrected"]
            off = e["correction"] - s * s / 2
            pulls.append((off / e["correction_error"], off / points["correction_error"]))
        rms = np.sqrt(np.mean(np.square(pulls), axis=0))
        self.assertAlmostEqual(rms[0], 1.0, delta=0.12)
        self.assertGreater(rms[1], 1.35)

    def test_a_refused_point_stays_in_its_cluster(self):
        d = self.clustered(400, 4, shared=0.7, seed=3)
        d[[5, 6, 130]] = -999.0
        index = np.arange(400) // 4
        e = boost_report(dict(one_mode(400), cluster_index=index), d, ignore=-999.0)["evidence"]["corrected"]
        w = np.where(d == -999.0, 0.0, np.exp(d))
        self.assertAlmostEqual(e["correction_error"], error_over_clusters(w, index), places=12)
        self.assertAlmostEqual(e["log_evidence"], -10.0 + np.log(w.mean()), places=12)
        # and it is not what the same weights give with the refused points moved to the end of the mode
        moved = np.concatenate([w[w > 0], np.zeros(3)])
        self.assertGreater(abs(error_over_clusters(moved, index) / e["correction_error"] - 1), 1e-3)

    def test_clusters_of_any_size_in_any_order(self):
        # a boost with its extras (acquisition.idle_points): some clusters not whole, the rows of a cluster apart
        rng = np.random.default_rng(4)
        index = np.concatenate([np.arange(60) // 4, 15 + np.array([0, 0, 0, 1, 2, 2, 0, 3, 3, 3, 3, 2])])
        d = 0.5 * rng.normal(size=20)[np.unique(index, return_inverse=True)[1]] + 0.2 * rng.normal(size=len(index))
        e = boost_report(dict(one_mode(len(d)), cluster_index=index), d)["evidence"]["corrected"]
        self.assertAlmostEqual(e["correction_error"], error_over_clusters(np.exp(d), index), places=12)
        order = rng.permutation(len(d))
        again = boost_report(dict(one_mode(len(d)), cluster_index=index[order]), d[order])["evidence"]["corrected"]
        self.assertAlmostEqual(again["correction_error"], e["correction_error"], places=12)

    def test_each_mode_its_own_clusters(self):
        draw = two_modes(n=800, seed=5)
        draw["cluster_index"] = np.arange(800) // 4                               # 100 clusters in each mode
        d = self.clustered(800, 4, shared=0.6, seed=6)
        e = boost_report(draw, draw["predicted"] + d)["evidence"]
        self.assertTrue(e["approximate"] is False and e["corrected"]["error_unit"] == "cluster")
        values = np.array([-10.0, -10.0 - np.log(3.0)])
        per_mode = np.array([logsumexp(d[draw["label"] == k]) - np.log(400) for k in (0, 1)])
        share = np.exp(values + per_mode - logsumexp(values + per_mode))
        errors = np.array([error_over_clusters(np.exp(d[draw["label"] == k]), draw["cluster_index"][draw["label"] == k])
                           for k in (0, 1)])
        self.assertAlmostEqual(e["corrected"]["correction_error"], np.sqrt(np.sum((share * errors) ** 2)), places=12)
        self.assertAlmostEqual(e["corrected"]["error"],
                               np.sqrt(np.sum(share ** 2 * (np.array([0.01, 0.02]) ** 2 + errors ** 2))), places=12)

    def test_one_cluster_gives_no_error(self):
        d = np.array([0.1, -0.2, 0.3, 0.0])
        e = boost_report(dict(one_mode(4), cluster_index=np.zeros(4, int)), d)["evidence"]["corrected"]
        self.assertEqual(e["correction_error"], float("inf"))
        self.assertAlmostEqual(e["log_evidence"], -10.0 + logsumexp(d) - np.log(4))
        with self.assertRaises(ValueError):                                       # one number for every point
            boost_report(dict(one_mode(4), cluster_index=np.zeros(3, int)), d)

    def test_a_clustered_draw_numbers_its_clusters(self):
        from config.config import BoostConfig
        from dataset.boost import draw_boost, join_cluster_index

        x = np.random.default_rng(0).normal(size=(4000, 3)).astype(np.float32)
        mode = dict(x=x, f=-0.5 * np.sum(x * x, axis=1), weight=1., log_evidence=1.5 * np.log(2 * np.pi),
                    log_evidence_error=0.003, log_evidence_spread=0., efficiency=1., walkers=10,
                    peak=np.zeros(3), peak_value=0., acceptance=.5)
        network = lambda y: -0.5 * np.sum(np.asarray(y, float) ** 2, axis=1)
        with patch('dataset.boost.posterior_modes', return_value=([mode], {})):
            points, draw = draw_boost(network, -6 * np.ones(3), 6 * np.ones(3), x, 7., BoostConfig(n=1200, start_iteration=0),
                                      seed=3, log=lambda _: None, clusters=dict(k=4, slow=np.array([0]), steps=20),
                                      extra=40, extra_seed=5)
        np.testing.assert_array_equal(draw["cluster_index"], np.arange(1200) // 4)
        np.testing.assert_array_equal(draw["extra"]["cluster_index"], np.arange(40) // 4)
        for cluster in points.reshape(-1, 4, 3):
            self.assertTrue(np.all(cluster[:, 0] == cluster[0, 0]))
        # the true likelihood off the network by a function of the slow parameter: one error per cluster
        truth = network(points) + 0.4 * points[:, 0].astype(float)
        said = []
        with tempfile.TemporaryDirectory() as td:
            order = np.random.default_rng(1).permutation(1200)                   # evaluated in any order
            finish_boost(Path(td), 4, list("abc"), draw, points[order], truth[order], log=said.append)
            saved = json.loads((Path(td) / 'boost_it_4.json').read_text())["evidence"]["corrected"]
        self.assertEqual(saved["error_unit"], "cluster")
        d = 0.4 * points[::4, 0].astype(float)
        w = np.exp(d - d.max())
        self.assertAlmostEqual(saved["correction_error"], np.std(w, ddof=1) / w.mean() / np.sqrt(300), places=9)
        self.assertAlmostEqual(saved["correction"], 0.08, delta=4 * saved["correction_error"])          # 0.4^2 / 2
        without = dict(draw)
        del without["cluster_index"]
        points_error = boost_report(without, truth)["evidence"]["corrected"]["correction_error"]
        self.assertAlmostEqual(saved["correction_error"] / points_error, 2.0, delta=0.02)
        # the extras that came back keep their clusters, numbered after the boost's own
        joined = join_cluster_index(draw["cluster_index"], draw["extra"]["cluster_index"][[9, 8, 2, 39]])
        self.assertEqual(joined[-4:].tolist(), [302, 302, 300, 309])
        self.assertEqual(join_cluster_index(np.zeros(0, int), np.array([1, 1, 0])).tolist(), [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
