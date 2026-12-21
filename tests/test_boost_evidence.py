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


if __name__ == "__main__":
    unittest.main()
