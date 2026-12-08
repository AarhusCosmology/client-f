"""select_points on a chain with few distinct states (the dimension-scaling run twist_d80_f3, 8 December 2026).

In that run's boost phase the boost found no mode, so the iteration acquired as an ordinary one from the boost's
region-confined chain. The chain barely moved (acceptance 0.0029): 74 544 distinct states carried weight, fewer than
the pool of pool_factor x n_append = 100 000. The pool took them all, left none for the reference sample, and
select_points stopped the run. The pool now leaves the reference min(training points, half the states) when the
requested pool would leave it no more than n_neighbors; every other call is the one it was.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from dataset.acquisition import _deduplicate, select_points
from dataset.dataset import TrainingDataset

N_NEIGHBORS = 10


def training_set(n, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, 2))
    return TrainingDataset(x, -.5 * np.sum(x * x, axis=1), SimpleNamespace(param_names=['x', 'y']),
                           N_NEIGHBORS, 7.)


def stuck_chain(n_steps, n_walkers, moves, seed=1):
    """A chain whose walkers each take `moves` distinct positions in `n_steps` steps."""
    rng = np.random.default_rng(seed)
    chain = np.empty((n_steps, n_walkers, 2))
    for walker in range(n_walkers):
        starts = np.r_[0, np.sort(rng.choice(np.arange(1, n_steps), moves - 1, replace=False))]
        positions = rng.normal(size=(moves, 2))
        chain[:, walker, :] = positions[np.searchsorted(starts, np.arange(n_steps), side='right') - 1]
    return chain, -.5 * np.sum(chain * chain, axis=2)


class ScarceChainTests(unittest.TestCase):
    def test_a_chain_with_fewer_states_than_the_pool_leaves_a_reference(self):
        # 64 walkers with 10 positions each: 640 distinct states for a pool of 20 x 50 = 1000 and
        # 1200 training points. Before the fix the pool took all 640 and select_points raised.
        data = training_set(1200)
        chain, logposts = stuck_chain(600, 64, 10)
        self.assertEqual(len(_deduplicate(chain, logposts)[0]), 640)
        points, info = select_points(data, chain, logposts, 50, 7., 20, rng=np.random.default_rng(3))
        self.assertEqual(info['n_reference'], 320)
        self.assertEqual((info['pool_size'], info['pool_size_requested']), (320, 1000))
        self.assertEqual(len(points), 50)
        self.assertEqual(len(np.unique(points, axis=0)), 50)
        states = {row.tobytes() for row in chain.reshape(-1, 2)}
        self.assertTrue(all(row.tobytes() in states for row in points))

    def test_a_small_training_set_keeps_all_of_it_as_reference(self):
        # Fewer training points than half the states: the reference is the training set's size, as
        # it is when the chain is long, and the pool takes the rest.
        data = training_set(100)
        chain, logposts = stuck_chain(600, 64, 10)
        points, info = select_points(data, chain, logposts, 50, 7., 20, rng=np.random.default_rng(3))
        self.assertEqual((info['n_reference'], info['pool_size']), (100, 540))
        self.assertGreater(len(points), 0)

    def test_a_pool_that_leaves_a_reference_is_the_one_it_was(self):
        # 640 states, a pool of 20 x 31 = 620: 20 are left for the reference, more than n_neighbors,
        # so the split is the old one and the record has no new keys.
        data = training_set(1200)
        chain, logposts = stuck_chain(600, 64, 10)
        points, info = select_points(data, chain, logposts, 31, 7., 20, rng=np.random.default_rng(3))
        self.assertEqual(info['n_reference'], 20)
        self.assertNotIn('pool_size', info)
        self.assertNotIn('pool_size_requested', info)
        self.assertGreater(len(points), 0)

    def test_too_few_states_or_training_points_still_raise(self):
        # Half of 20 states is n_neighbors: no reference of more than n_neighbors exists.
        chain, logposts = stuck_chain(600, 4, 5)
        with self.assertRaises(ValueError):
            select_points(training_set(1200), chain, logposts, 50, 7., 20, rng=np.random.default_rng(3))
        # A training set of n_neighbors points cannot be matched by a larger reference.
        chain, logposts = stuck_chain(600, 64, 10)
        with self.assertRaises(ValueError):
            select_points(training_set(N_NEIGHBORS), chain, logposts, 50, 7., 20, rng=np.random.default_rng(3))


if __name__ == '__main__':
    unittest.main()
