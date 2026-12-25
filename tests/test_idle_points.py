"""acquisition.idle_points (utils/idle_points.py, docs/idle_points.md): the setting, the extras drawn beside a batch,
which ranks get them, and their evaluation while a rank waits for rank 0."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import AcquisitionConfig, Config, IdlePointsConfig  # noqa: E402

BASE = dict(n_append=10, n_neighbors=5, target_temperature=7.0, pool_factor=4)


class Setting(unittest.TestCase):
    def test_absent_is_off(self):
        self.assertIsNone(AcquisitionConfig.from_dict(dict(BASE)).idle_points)
        self.assertIsNone(AcquisitionConfig.from_dict(dict(BASE, idle_points=False)).idle_points)

    def test_defaults(self):
        for value in (None, True, {}):
            got = AcquisitionConfig.from_dict(dict(BASE, idle_points=value)).idle_points
            self.assertEqual((got.share, got.keep_cores), (1.0, "socket"))

    def test_values(self):
        got = IdlePointsConfig.from_dict(dict(share=0.5, keep_cores=4))
        self.assertEqual((got.share, got.keep_cores), (0.5, 4))
        # written out, as a run's YAML has it: a word for an integer-or-word field reaches the class's own check
        for word in ("auto", "socket"):
            self.assertEqual(IdlePointsConfig.from_dict(dict(keep_cores=word)).keep_cores, word)
        got = AcquisitionConfig.from_dict(dict(BASE, idle_points=dict(share=1, keep_cores="auto"))).idle_points
        self.assertEqual((got.share, got.keep_cores), (1.0, "auto"))

    def test_refusals(self):
        for bad, said in ((dict(share=0), "above 0 and at most 1"), (dict(share=-1), "above 0 and at most 1"),
                          (dict(share=1.5), "above 0 and at most 1"), (dict(share="many"), "numeric"),
                          (dict(keep_cores=0), "socket, auto or an integer"), (dict(keep_cores=2.5), "integer"),
                          (dict(keep_cores="node"), "socket, auto or an integer"), (dict(keep_cores=True), "integer"),
                          (dict(candidates=1.5), "unknown keys"), (dict(points=3), "unknown keys")):
            with self.assertRaisesRegex(ValueError, said, msg=bad):
                IdlePointsConfig.from_dict(bad)

    def test_after(self):
        self.assertEqual(IdlePointsConfig.from_dict({}).after, 0)
        self.assertEqual(IdlePointsConfig.from_dict(dict(after=3)).after, 3)
        for bad in (-1, 1.5, True, "two"):
            with self.assertRaisesRegex(ValueError, "after must be an integer", msg=bad):
                IdlePointsConfig.from_dict(dict(after=bad))

    def test_boosts_only_and_not_with_members(self):
        # Steen, 19 December 2026: never in the tempered phase, so the setting needs the boosts.
        raw = yaml.safe_load((ROOT / "input" / "_smoke.yaml").read_text())
        raw["acquisition"]["idle_points"] = {}
        with self.assertRaisesRegex(ValueError, "acts only in the boosts"):
            Config.from_dict(copy.deepcopy(raw))
        raw["acquisition"]["boost"] = dict(n=20, start_iteration=1)
        Config.from_dict(copy.deepcopy(raw))
        raw["training"]["members"] = 2
        with self.assertRaisesRegex(ValueError, "idle_points"):
            Config.from_dict(raw)


def training_set(x):
    from types import SimpleNamespace

    from dataset.dataset import TrainingDataset

    return TrainingDataset(x, -.5 * np.sum(x * x, axis=1), SimpleNamespace(param_names=['x', 'y']), 10, 7.)


def normal_chain(n_steps=400, n_walkers=32, seed=1):
    chain = np.random.default_rng(seed).normal(size=(n_steps, n_walkers, 2))
    return chain, -.5 * np.sum(chain * chain, axis=2) / 7.


class TemperedExtras(unittest.TestCase):
    """select_points(extra=): the batch is the one it was; the extras come from the pool points it did not take, where
    the training set lacks points."""

    def select(self, data, extra, extra_rng=None):
        from dataset.acquisition import select_points

        chain, logposts = normal_chain()
        return select_points(data, chain, logposts, 40, 7., 6, rng=np.random.default_rng(3), extra=extra,
                             extra_rng=extra_rng)

    def test_the_batch_is_unchanged(self):
        data = training_set(np.random.default_rng(0).normal(size=(300, 2)))
        plain, info = self.select(data, 0)
        self.assertNotIn('extra', info)
        batch, info = self.select(data, 80, np.random.default_rng(5))
        np.testing.assert_array_equal(plain, batch)
        extra = info['extra']
        self.assertEqual(extra.shape, (80, 2))
        chain, _ = normal_chain()
        states = {row.tobytes() for row in chain.reshape(-1, 2)}
        self.assertTrue(all(row.tobytes() in states for row in extra))               # chain states
        taken = {row.tobytes() for row in batch}
        self.assertFalse(any(row.tobytes() in taken for row in extra))               # none of the batch's
        self.assertEqual(len(np.unique(extra, axis=0)), 80)                          # no point twice

    def test_the_extras_go_where_points_are_missing(self):
        # Training points only at x > 0: the batch and the extras both go mostly to x < 0.
        x = np.random.default_rng(0).normal(size=(2000, 2))
        data = training_set(x[x[:, 0] > 0][:300])
        batch, info = self.select(data, 60, np.random.default_rng(5))
        self.assertGreater(np.mean(batch[:, 0] < 0), 0.8)
        self.assertGreater(np.mean(info['extra'][:, 0] < 0), 0.8)

    def test_a_smaller_batch_from_the_same_pool(self):
        # The extras of the gap took the place of 15 of the 40: the 25 are drawn from the pool a whole batch has,
        # and are the first 25 the whole batch would have taken.
        from dataset.acquisition import select_points

        data = training_set(np.random.default_rng(0).normal(size=(300, 2)))
        chain, logposts = normal_chain()
        whole, _ = select_points(data, chain, logposts, 40, 7., 6, rng=np.random.default_rng(3))
        part, _ = select_points(data, chain, logposts, 25, 7., 6, rng=np.random.default_rng(3),
                                        pool_append=40)
        np.testing.assert_array_equal(part, whole[:25])
        none, _ = select_points(data, chain, logposts, 0, 7., 6, rng=np.random.default_rng(3), pool_append=40,
                                extra=40, extra_rng=np.random.default_rng(5))
        self.assertEqual(len(none), 0)

    def test_no_more_extras_than_the_pool_offers(self):
        data = training_set(np.random.default_rng(0).normal(size=(300, 2)))
        _, info = self.select(data, 10 ** 6, np.random.default_rng(5))
        self.assertLessEqual(len(info['extra']), 6 * 40 - 40)
        self.assertGreater(len(info['extra']), 0)


class BoostExtras(unittest.TestCase):
    """draw_boost(extra=): the boost is the one it was; the extras are more rows of the modes' chains, in the boost's
    shares, clustered as the boost is."""

    @classmethod
    def setUpClass(cls):
        from sampling.modes import posterior_modes
        from tests.test_boost import LOWER, SETTINGS, UPPER, tempered, two_peaks

        cls.target = staticmethod(two_peaks())        # a plain function on the class would be bound to the test
        cls.lower, cls.upper, cls.tempered, cls.settings = LOWER, UPPER, tempered(), SETTINGS
        cls.found = posterior_modes(cls.target, LOWER, UPPER, cls.tempered, 7.0, seed=1, log=lambda *_: None,
                                    **SETTINGS)

    def draw(self, n, extra, clusters=None, size=None, dataset=None, **boost):
        from unittest import mock

        from config.config import BoostConfig
        from dataset.boost import draw_boost

        config = BoostConfig.from_dict(dict(n=n, start_iteration=0, **self.settings, **boost))
        with mock.patch("dataset.boost.posterior_modes", return_value=self.found):
            return draw_boost(self.target, self.lower, self.upper, self.tempered, 7.0, config, seed=1,
                              log=lambda *_: None, clusters=clusters, extra=extra, extra_seed=9,
                              **({} if size is None else {"n": size}), **({} if dataset is None else
                                                                         {"dataset": dataset}))

    def near_the_first_peak(self, n=300):
        """A training set with points around the first peak (the heavier mode) only."""
        from types import SimpleNamespace

        from dataset.dataset import TrainingDataset
        from tests.test_boost import A, SIGMA_A

        x = np.clip(A + SIGMA_A * np.random.default_rng(4).normal(size=(n, len(A))), 0, 1)
        return TrainingDataset(x, np.zeros(n), SimpleNamespace(param_names=list("abcd")), 10, 7.)

    def test_fewer_points_or_none(self):
        points, draw = self.draw(100, 100, size=40)
        self.assertEqual(np.bincount(draw["label"]).tolist(), [20, 20])
        self.assertEqual(len(draw["extra"]["points"]), 100)
        points, draw = self.draw(100, 100, size=0)
        self.assertEqual((len(points), len(draw["predicted"]), len(draw["label"])), (0, 0, 0))
        self.assertEqual(len(draw["modes"]), 2)                                    # the modes all the same
        self.assertTrue(draw["evidence_correction_valid"])
        extra = draw["extra"]
        np.testing.assert_allclose(extra["predicted"], np.asarray(self.target(extra["points"])), rtol=1e-5)

    def test_filtered_extras_go_where_points_are_missing(self):
        # With the density filter the extras come out of it (19 December 2026): the training set has points at the
        # first peak only, so the filtered extras go mostly to the second, where the unfiltered ones split evenly.
        data = self.near_the_first_peak()
        points, draw = self.draw(100, 60, size=0, density_filter=True, dataset=data)
        self.assertEqual(len(points), 0)                            # the gap's extras took the boost's place
        extra = draw["extra"]
        self.assertGreater(len(extra["points"]), 40)
        self.assertLessEqual(len(extra["points"]), 60)
        self.assertGreater(np.mean(extra["label"] == 1), 0.8, np.bincount(extra["label"]))
        self.assertEqual(len(np.unique(extra["points"], axis=0)), len(extra["points"]))     # no state twice
        for k, mode in enumerate(self.found[0]):                    # each a state of its own mode's chain
            rows = {row.tobytes() for row in np.asarray(mode["x"], np.float32)}
            self.assertTrue(all(row.tobytes() in rows for row in extra["points"][extra["label"] == k]))
        np.testing.assert_allclose(extra["predicted"], np.asarray(self.target(extra["points"])), rtol=1e-5)
        _, plain = self.draw(100, 60, size=0)
        self.assertLess(abs(np.mean(plain["extra"]["label"] == 1) - 0.5), 0.1)

    def test_filtered_boost_unchanged_and_extras_not_its_points(self):
        data = self.near_the_first_peak()
        plain, draw = self.draw(60, 0, density_filter=True, dataset=data)
        self.assertNotIn("extra", draw)
        points, draw = self.draw(60, 40, density_filter=True, dataset=data)
        np.testing.assert_array_equal(plain, points)                # the first boost is the control's
        taken = {row.tobytes() for row in np.asarray(points, np.float32)}
        self.assertFalse(any(row.tobytes() in taken for row in draw["extra"]["points"]))
        # A boost the extras of the gap partly covered: drawn from the pool of the whole boost.
        part, _ = self.draw(60, 40, size=20, density_filter=True, dataset=data)
        self.assertLessEqual(len(part), 20)

    def test_the_boost_is_unchanged(self):
        plain, draw = self.draw(101, 0)
        self.assertNotIn("extra", draw)
        points, draw = self.draw(101, 202)
        np.testing.assert_array_equal(plain, points)
        extra = draw["extra"]
        self.assertEqual(len(extra["points"]), 202)
        self.assertEqual(np.bincount(extra["label"]).tolist(), [101, 101])       # the boost's shares
        for k, mode in enumerate(self.found[0]):
            rows = {row.tobytes() for row in np.asarray(mode["x"], np.float32)}
            mine = extra["points"][extra["label"] == k]
            self.assertTrue(all(row.tobytes() in rows for row in mine))           # rows of that mode's chain

    def test_shares_of_a_balance_floor(self):
        _, draw = self.draw(101, 400, balance_floor=0.1)
        counts = np.bincount(draw["label"])
        extra = np.bincount(draw["extra"]["label"])
        self.assertAlmostEqual(extra[1] / extra[0], counts[1] / counts[0], delta=0.05)

    def test_clusters(self):
        clusters = dict(k=4, slow=[0], steps=20)
        plain, _ = self.draw(40, 0, clusters)
        points, draw = self.draw(40, 80, clusters)
        np.testing.assert_array_equal(plain, points)
        extra = draw["extra"]["points"]
        self.assertEqual(len(extra), 80)
        for cluster in extra.reshape(-1, 4, extra.shape[1]):                       # slow coordinate shared
            self.assertTrue(np.all(cluster[:, 0] == cluster[0, 0]))
        np.testing.assert_array_equal(draw["cluster_index"], np.arange(40) // 4)
        np.testing.assert_array_equal(draw["extra"]["cluster_index"], np.arange(80) // 4)
        self.assertNotIn("cluster_index", self.draw(40, 80)[1]["extra"])


class Ranks(unittest.TestCase):
    def test_receivers(self):
        from utils.idle_points import receivers

        def places(hosts):
            return [(host, None) for host in hosts]

        two_nodes = places(["a"] * 4 + ["b"] * 4)
        self.assertEqual(receivers(two_nodes, 2), [2, 3, 4, 5, 6, 7])
        self.assertEqual(receivers(two_nodes, 8), [4, 5, 6, 7])                   # only rank 0's node keeps cores
        self.assertEqual(receivers(places(["a"] * 4), 8), [])
        self.assertEqual(receivers(places(["a", "b", "a", "b"]), 2), [1, 3])     # ranks spread over the nodes

    def test_receivers_by_socket(self):
        from utils.idle_points import receivers

        node = [("a", (0,))] * 20 + [("a", (1,))] * 20                            # --map-by core --bind-to socket
        self.assertEqual(receivers(node, "socket"), list(range(20, 40)))
        other = node + [("b", (0,))] * 20 + [("b", (1,))] * 20
        self.assertEqual(receivers(other, "socket"), list(range(20, 80)))         # every rank of the other node
        swapped = [("a", (1,))] + [("a", (0,))] * 3 + [("a", (1,))] * 2
        self.assertEqual(receivers(swapped, "socket"), [1, 2, 3])                 # off rank 0's socket, whichever
        loose_elsewhere = node + [("b", (0, 1))] * 4
        self.assertEqual(receivers(loose_elsewhere, "socket"), list(range(20, 44)))
        for loose in ([("a", (0, 1))] * 4, node[:-1] + [("a", (0, 1))], node[:-1] + [("a", None)]):
            with self.assertRaisesRegex(RuntimeError, "--bind-to socket"):
                receivers(loose, "socket")

    def test_keep_cores(self):
        from unittest import mock

        from utils.idle_points import keep_cores

        self.assertEqual(keep_cores(3), 3)
        self.assertEqual(keep_cores("socket"), "socket")
        with mock.patch.dict("os.environ", {"TF_NUM_INTRAOP_THREADS": "6"}):
            self.assertEqual(keep_cores("auto"), 6)
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(keep_cores("auto"), 8)


class Journal:
    stage = "audit/it3"


class Waiting(unittest.TestCase):
    """IdleWork and the idle wait: the extras are evaluated in place of the sleep, in order, under their own stage."""

    def work(self, n=5, fail=()):
        from utils.idle_points import IdleWork

        journal, stages = Journal(), []

        def evaluate(x):
            stages.append(journal.stage)
            if float(x[0]) in fail:
                raise RuntimeError("CLASS refused")
            return np.array([-float(x[0]), 1.0])

        return IdleWork(np.arange(float(n))[:, None], evaluate, journal, "idle/it2"), journal, stages

    def test_step(self):
        work, journal, stages = self.work(3, fail=(1.0,))
        while work.step():
            pass
        self.assertEqual(stages, ["idle/it2"] * 3)
        self.assertEqual(journal.stage, "audit/it3")                             # restored
        report = work.report()
        self.assertEqual(len(report["points"]), 3)
        np.testing.assert_array_equal(report["values"][0], [-0.0, 1.0])
        self.assertIsNone(report["values"][1])
        self.assertEqual(report["failures"], ["RuntimeError: CLASS refused"])
        self.assertFalse(work.step())

    def wait(self, tests_until_message, work):
        from utils import mpi_utils

        class Request:
            def __init__(self):
                self.tests = 0

            def test(self):
                self.tests += 1
                return (self.tests > tests_until_message, "go")

        class Comm:
            def irecv(self, source, tag):
                return Request()

        mpi_utils.set_idle_work(work)
        try:
            from unittest import mock

            with mock.patch("utils.mpi_utils.time.sleep") as sleep:
                return mpi_utils._idle_wait_for_master(Comm()), sleep.call_count
        finally:
            mpi_utils.set_idle_work(None)

    def test_the_wait_evaluates_in_place_of_sleeping(self):
        work, _, _ = self.work(10)
        payload, sleeps = self.wait(4, work)
        self.assertEqual((payload, sleeps, work.done), ("go", 0, 4))             # one point between two looks
        self.assertEqual(len(work.woken), 1)                                       # it was called during a point
        from utils import mpi_utils

        self.assertEqual(work.woken[0][0], mpi_utils._RELEASES)                    # numbered by the release

    def test_a_gap_waits_for_the_slowest_point_of_each_broadcast(self):
        from utils.idle_points import gap_waits

        # broadcast 7 found two ranks in a point (3 s and 5 s), broadcast 9 one (2 s): rank 0 waited at most 5 + 2 s
        self.assertEqual(gap_waits([(7, 3.0), (9, 2.0), (7, 5.0)]), (2, 5.0, 7.0))
        self.assertEqual(gap_waits([]), (0, 0.0, 0.0))

    def test_out_of_extras_it_sleeps(self):
        work, _, _ = self.work(2)
        payload, sleeps = self.wait(5, work)
        self.assertEqual((payload, work.done, sleeps), ("go", 2, 3))
        self.assertEqual(work.woken, [])                                           # called during a sleep

    def test_without_extras_it_is_the_wait_it_was(self):
        payload, sleeps = self.wait(3, None)
        self.assertEqual((payload, sleeps), ("go", 3))


class Collected(unittest.TestCase):
    """What a collection gives: the whole clusters of every rank's slice, the extras shuffled in whole clusters."""

    def test_whole_clusters(self):
        from utils.idle_points import whole_clusters

        record = dict(group=4, per_rank={3: dict(evaluated=8), 2: dict(evaluated=5), 5: dict(evaluated=0)})
        np.testing.assert_array_equal(whole_clusters(record), [1, 1, 1, 1, 0] + [1] * 8)     # rank by rank
        self.assertEqual(whole_clusters(dict(group=1, per_rank={1: dict(evaluated=3)})).tolist(), [1, 1, 1])

    def test_shuffled(self):
        from utils.idle_points import shuffled

        points = np.arange(42.0)[:, None]
        got = shuffled(points, 4, np.random.default_rng(0))[:, 0]
        clusters = got[:40].reshape(-1, 4)
        np.testing.assert_array_equal(clusters - clusters[:, :1], np.tile(np.arange(4.0), (10, 1)))
        self.assertTrue(np.all(clusters[:, 0] % 4 == 0))                         # whole clusters
        self.assertNotEqual(clusters[:, 0].tolist(), sorted(clusters[:, 0]))      # in another order
        self.assertEqual(got[40:].tolist(), [40.0, 41.0])                         # a shorter last one last


class Likelihood:
    """What count_idle_points and complete_boost_report ask of a likelihood."""

    def __init__(self, names):
        self.param_names, self.ndim, self.n_derived = list(names), len(names), 0

    def split_evaluations(self, values):
        values = np.asarray(values, dtype=float).reshape(-1, 1)
        return values[:, 0], values[:, 1:]


class Counting(unittest.TestCase):
    """client.count_idle_points: the extras of a collection that take the place of batch points."""

    def collection(self, boost):
        points = np.arange(26.0).reshape(13, 2)
        values = [np.array([-float(i)]) for i in range(13)]
        values[1], values[6] = None, np.array([-np.inf])
        record = dict(group=4, boost=boost, handed=16, evaluated=13, failed=1,
                      per_rank={2: dict(evaluated=5), 3: dict(evaluated=8)})
        return points, values, record

    def test_counted(self):
        from client import count_idle_points

        inputs, targets, _, record = count_idle_points(self.collection(True), Likelihood("xy"), True, 100)
        rows = [0, 1, 2, 3] + list(range(5, 13))                                 # rank 2's cut-off cluster is not
        np.testing.assert_array_equal(inputs, np.arange(26.0).reshape(13, 2)[rows])
        self.assertTrue(np.isnan(targets[1]) and np.isneginf(targets[5]))      # failed, and without a finite value
        self.assertEqual((record["counted"], record["cut_off"], record["nonfinite"], record["other_kind"]),
                         (12, 1, 1, False))

    def test_at_most_the_share_in_whole_clusters(self):
        from client import count_idle_points

        inputs, _, _, record = count_idle_points(self.collection(True), Likelihood("xy"), True, 11)
        self.assertEqual((len(inputs), record["counted"]), (8, 8))

    def test_another_kind_counts_for_nothing(self):
        from client import count_idle_points

        inputs, targets, _, record = count_idle_points(self.collection(False), Likelihood("xy"), True, 100)
        self.assertEqual((inputs.shape, len(targets), record["counted"], record["other_kind"]), ((0, 2), 0, 0, True))


class Reports(unittest.TestCase):
    """client.complete_boost_report: a boost's report once more, on its fresh points and the extras of it that came
    back; client.record_idle_points: the record of a gap."""

    def test_completed_with_its_own_extras(self):
        import json
        import tempfile

        from client import complete_boost_report
        from tests.test_boost import LOWER, NDIM, SETTINGS, UPPER, tempered, two_peaks

        target = two_peaks()
        boost = BoostExtras()
        boost.target, boost.lower, boost.upper, boost.tempered, boost.settings = (
            target, LOWER, UPPER, tempered(), SETTINGS)
        from sampling.modes import posterior_modes

        boost.found = posterior_modes(target, LOWER, UPPER, boost.tempered, 7.0, seed=1, log=lambda *_: None,
                                      **SETTINGS)
        points, draw = boost.draw(60, 60, size=20)
        extra = draw.pop("extra")
        draw["idle"] = dict(n=60, older=40, fresh=20, own_extras=0)
        truth = lambda x: np.asarray(target(np.asarray(x, np.float32)), float)          # the network is exact
        pending = dict(iteration=3, draw=draw, inputs=points, targets=truth(points), extra=extra)
        back = np.array([7, 3, 41, 12])                                                   # in any order
        values = [np.array([v]) for v in truth(extra["points"][back])] + [None]
        collected = (np.concatenate([extra["points"][back], extra["points"][[5]]]), values,
                     dict(boost=True, group=1, per_rank={}))
        names = [f"x{i}" for i in range(NDIM)]
        with tempfile.TemporaryDirectory() as directory:
            report = complete_boost_report(pending, collected, Likelihood(names), Path(directory), None,
                                           log=lambda *_: None)
            written = json.loads((Path(directory) / "boost_it_3.json").read_text())
        self.assertEqual((report["n"], written["idle"]["own_extras"], written["idle"]["fresh"]), (24, 4, 20))
        self.assertLess(report["error"]["sd"], 1e-4)
        nothing = (extra["points"][[5]], [None], dict(boost=True, group=1, per_rank={}))
        self.assertIsNone(complete_boost_report(pending, nothing, Likelihood(names), Path("/nonexistent"), None))
        self.assertEqual(report["evidence"]["corrected"]["error_unit"], "point")

    def test_the_extras_keep_their_clusters(self):
        import tempfile
        from unittest import mock

        import client
        from tests.test_boost import LOWER, NDIM, SETTINGS, UPPER, tempered, two_peaks

        target = two_peaks()
        boost = BoostExtras()
        boost.target, boost.lower, boost.upper, boost.tempered, boost.settings = (
            target, LOWER, UPPER, tempered(), SETTINGS)
        from sampling.modes import posterior_modes

        boost.found = posterior_modes(target, LOWER, UPPER, boost.tempered, 7.0, seed=1, log=lambda *_: None,
                                      **SETTINGS)
        points, draw = boost.draw(80, 40, clusters=dict(k=4, slow=[0], steps=20), size=40)
        extra = draw.pop("extra")
        draw["idle"] = dict(n=80, older=40, fresh=40, own_extras=0)
        truth = lambda x: np.asarray(target(np.asarray(x, np.float32)), float)
        pending = dict(iteration=3, draw=draw, inputs=points, targets=truth(points), extra=extra)
        back = np.array([8, 9, 10, 11, 21, 20, 4])                  # a whole cluster, and two cut off by the gap
        collected = (extra["points"][back], [np.array([v]) for v in truth(extra["points"][back])],
                     dict(boost=True, group=4, per_rank={}))
        seen = {}
        with tempfile.TemporaryDirectory() as directory, mock.patch(      # the draw as it is finished
                "dataset.boost.finish_boost", side_effect=lambda d, i, n, combined, *a, **k: seen.update(combined) or {}):
            client.complete_boost_report(pending, collected, Likelihood([f"x{i}" for i in range(NDIM)]), Path(directory),
                                         None, log=lambda *_: None)
        self.assertEqual(len(seen["cluster_index"]), len(seen["points"]))
        self.assertEqual(seen["cluster_index"][:40].tolist(), (np.arange(40) // 4).tolist())
        self.assertEqual(seen["cluster_index"][40:].tolist(), [12, 12, 12, 12, 15, 15, 11])
        for j in np.unique(seen["cluster_index"]):                  # a number, one slow coordinate
            self.assertEqual(len(np.unique(seen["points"][seen["cluster_index"] == j][:, 0])), 1)

    def test_recorded(self):
        import json
        import tempfile

        from client import record_idle_points

        record = dict(handed=6, evaluated=4, failed=1, failures=[], ranks=2, ranks_evaluating=2, counted=4)
        lines = []
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory) / "idle_points"
            record_idle_points(record, directory, 5, 2, handed_out=8, drawing_seconds=0.25, log=lines.append)
            written = json.loads((directory / "idle_it_5.json").read_text())
        self.assertEqual((written["added"], written["drawn_by_network"], written["handing_out"],
                          written["drawing_seconds"]), (2, 4, 8, 0.25))
        self.assertIn("8 extras of network 5 handed out", lines[-1])


class Metrics(unittest.TestCase):
    """metrics.json counts the extras beside the batch's own points, and a file without them still loads."""

    def test_the_extras_are_counted_and_read_back(self):
        import json
        import tempfile

        from run.metrics import MetricsTracker

        with tempfile.TemporaryDirectory() as d:
            tracker = MetricsTracker(results_dir=Path(d))
            tracker.add_acquisition_metrics(0, 10, 10, 1.0, 110)                         # without the setting
            tracker.add_acquisition_metrics(1, 0, 0, 1.0, 120, idle_evaluated=12, idle_added=10)
            tracker.save_all_metrics()
            rows = json.loads((Path(d) / "metrics.json").read_text())["acquisition"]
            self.assertEqual([(r["idle_evaluated"], r["idle_added"]) for r in rows], [(None, None), (12, 10)])
            report = (Path(d) / "metrics.md").read_text()
            self.assertIn("extras added", report)
            again = MetricsTracker(results_dir=Path(d), start_iteration=2)
            self.assertEqual(again.acquisition_metrics[1].idle_added, 10)
            for row in rows:                                                              # a file from before
                row.pop("idle_evaluated"), row.pop("idle_added")
            data = json.loads((Path(d) / "metrics.json").read_text())
            data["acquisition"] = rows
            (Path(d) / "metrics.json").write_text(json.dumps(data))
            old = MetricsTracker(results_dir=Path(d), start_iteration=2)
            self.assertIsNone(old.acquisition_metrics[1].idle_added)


if __name__ == "__main__":
    unittest.main()
