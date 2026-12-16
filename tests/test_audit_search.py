"""acquisition.audit.search_ranks: the climbs of the audit's searches shared among the MPI ranks.

The ranks are stood in for by a communicator that runs each worker's share in this process when
rank 0 asks for its result; tests/mpi_audit_search_smoke.py runs the loop on two real ranks."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tensorflow as tf

from config.config import AuditConfig
from model.network import build_model
from training import audit_search
from training.audit import climb_starts, find_maxima
from training.audit_search import ALL, RankSearch, SEARCH_RESULT_TAG, SEARCH_TAG, climb_share, shares

NDIM = 5
LOWER, UPPER = np.zeros(NDIM), np.ones(NDIM)


def network(seed=3):
    """A small network of the run's own kind, trained on nothing: its maxima are all false ones."""
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(400, NDIM)).astype(np.float32)
    y = (-50.0 * np.sum((x - 0.5) ** 2, axis=1)).astype(np.float32)
    return build_model(inputs=x, targets=y, n_layers=2, n_neurons=32, activation="alsing"), x, y


class Workers:
    """A communicator of `size` ranks whose workers climb in this process, each when asked for its result."""

    def __init__(self, size, break_rank=None):
        self.size, self.tasks, self.break_rank = size, {}, break_rank
        self.announced = 0
        self.served = []

    def Get_size(self):
        return self.size

    def send(self, task, dest, tag):
        assert tag == SEARCH_TAG
        self.tasks[dest] = task

    def Iprobe(self, source, tag):
        return True

    def recv(self, source, tag):
        assert tag == SEARCH_RESULT_TAG
        task = dict(self.tasks.pop(source), rank=source)
        if source == self.break_rank:
            task["model_path"] = task["model_path"] + ".missing"
        self.served.append(source)
        with mock.patch("utils.devices.set_up_tensorflow", return_value="CPU (1 threads)"), \
                mock.patch.object(tf.config.threading, "get_intra_op_parallelism_threads", return_value=1):
            return climb_share(task)

    def announce(self):
        self.announced += 1


class Shares(unittest.TestCase):
    def test_every_start_has_one_rank_and_no_share_is_small(self):
        parts = shares(1000, 48)
        self.assertEqual(len(parts), 1000 // audit_search.MIN_STARTS)        # 7 ranks of 142 or 143 starts, not 48 of 20
        np.testing.assert_array_equal(np.concatenate(parts), np.arange(1000))
        self.assertGreaterEqual(min(len(p) for p in parts), audit_search.MIN_STARTS)
        self.assertEqual(len(shares(12672, 48)), 48)                         # 49 parameters on 48 ranks: 264 each
        self.assertEqual(len(shares(12672, 4)), 4)
        self.assertEqual(len(shares(100, 48)), 1)                            # too few to share: rank 0 alone


class ClimbsInParts(unittest.TestCase):
    def test_a_start_ends_where_it_does_alone(self):
        """The starts climb independently, so parts give the end points of the whole (to rounding)."""
        model, _, _ = network()
        start = np.random.default_rng(0).uniform(size=(300, NDIM)).astype(np.float32)
        whole = climb_starts(model, start, LOWER, UPPER, steps=80)
        parts = np.concatenate([climb_starts(model, start[rows], LOWER, UPPER, steps=80)
                                for rows in np.array_split(np.arange(300), 3)])
        np.testing.assert_allclose(parts, whole, atol=2e-3)
        self.assertLess(np.median(np.abs(parts - whole)), 1e-5)


class SharedSearch(unittest.TestCase):
    def setUp(self):
        self.model, self.x, self.y = network()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "audit" / "search_model_it_3.keras"

    def search(self, comm, **options):
        said = []
        ranks = RankSearch(comm, self.path, comm.announce, log=said.append, **options)
        return ranks, said

    def test_the_maxima_are_those_of_rank_0_alone(self):
        alone = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=80, seed=5)
        comm = Workers(4)
        ranks, said = self.search(comm)
        shared = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=80, seed=5, ascend=ranks)
        self.assertEqual(comm.served, [1, 2, 3])
        self.assertEqual(comm.announced, 1)
        self.assertEqual(ranks.used[0]["ranks"], 4)
        self.assertEqual(ranks.used[0]["starts"], 256 + 256 + 128)
        self.assertEqual(len(shared), len(alone))
        np.testing.assert_allclose([m["excess"] for m in shared], [m["excess"] for m in alone], atol=1e-2)
        np.testing.assert_allclose(shared[0]["x"], alone[0]["x"], atol=1e-3)
        self.assertEqual(sum("shared among the ranks" in line for line in said), 1)
        # the workers' copy of the network exists during the audit and is removed after it
        self.assertTrue(self.path.exists())
        ranks.close()
        self.assertFalse(self.path.exists())

    def test_the_workers_follow_the_weights_of_a_fine_tuned_network(self):
        comm = Workers(3)
        ranks, _ = self.search(comm)
        find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=40, seed=5, ascend=ranks)
        self.model.set_weights([w + 0.05 * np.sign(w) for w in self.model.get_weights()])
        alone = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=40, seed=6)
        shared = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=40, seed=6, ascend=ranks)
        np.testing.assert_allclose(shared[0]["excess"], alone[0]["excess"], atol=1e-2)
        self.assertEqual(ranks.most(), 3)

    def test_a_small_search_stays_on_rank_0(self):
        comm = Workers(4)
        ranks, said = self.search(comm)
        find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=32, steps=20, seed=5, n_top=0, ascend=ranks)
        self.assertEqual((comm.announced, comm.served, ranks.most()), (0, [], 1))
        self.assertFalse(self.path.exists())
        self.assertEqual(said, [])

    def test_the_limit_is_the_most_ranks_that_take_part(self):
        comm = Workers(8)
        ranks, _ = self.search(comm, limit=3)
        find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=512, steps=20, seed=5, ascend=ranks)
        self.assertEqual((comm.served, ranks.most()), ([1, 2], 3))
        self.assertEqual(comm.tasks, {r: None for r in range(3, 8)})         # the others are sent on to wait again

    def test_a_share_that_fails_is_climbed_on_rank_0(self):
        alone = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=40, seed=5)
        comm = Workers(3, break_rank=2)
        ranks, said = self.search(comm)
        shared = find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=40, seed=5, ascend=ranks)
        np.testing.assert_allclose(shared[0]["excess"], alone[0]["excess"], atol=1e-2)
        self.assertEqual(ranks.used[0]["failed"], [2])
        self.assertTrue(any("failed on rank(s) 2" in line for line in said))

    def test_a_failure_on_rank_0_is_raised_after_the_workers_have_been_heard(self):
        comm = Workers(3)
        ranks, _ = self.search(comm)
        climbs = iter([RuntimeError("rank 0's climb failed")])

        def climb(*arguments, **options):
            failure = next(climbs, None)
            if failure is not None:
                raise failure
            return climb_starts(*arguments, **options)

        with mock.patch("training.audit.climb_starts", side_effect=climb):
            with self.assertRaisesRegex(RuntimeError, "rank 0's climb failed"):
                find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=20, seed=5, ascend=ranks)
        self.assertEqual(comm.served, [1, 2])                                # no worker is left with its result unsent

    def test_a_projected_search_without_the_region_s_file_stays_on_rank_0(self):
        comm = Workers(4)
        ranks, _ = self.search(comm)
        find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=20, seed=5, ascend=ranks,
                    project=lambda u: 0.5 + 0.2 * (u - 0.5))
        self.assertEqual((comm.announced, ranks.most()), (0, 1))

    def test_a_rank_whose_tensorflow_has_other_threads_is_reported(self):
        comm = Workers(3)
        ranks, said = self.search(comm, worker=lambda rank: dict(device="cpu", threads=2))
        find_maxima(self.model, LOWER, UPPER, self.x, self.y, starts=256, steps=20, seed=5, ascend=ranks)
        self.assertTrue(any("WARNING" in line and "1 (1 threads)" in line for line in said), said)


class Configuration(unittest.TestCase):
    def test_off_unless_asked(self):
        self.assertEqual(AuditConfig.from_dict({}).search_ranks, 0)
        self.assertEqual(AuditConfig.from_dict({"search_ranks": False}).search_ranks, 0)

    def test_all_ranks_or_a_number(self):
        self.assertEqual(AuditConfig.from_dict({"search_ranks": "all"}).search_ranks, ALL)
        self.assertEqual(AuditConfig.from_dict({"search_ranks": True}).search_ranks, ALL)
        self.assertEqual(AuditConfig.from_dict({"search_ranks": 12}).search_ranks, 12)
        for wrong in (-2, 1.5, "some"):
            with self.assertRaises(ValueError):
                AuditConfig.from_dict({"search_ranks": wrong})


if __name__ == "__main__":
    unittest.main()
