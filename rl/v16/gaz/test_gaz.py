import unittest
from multiprocessing import Pipe
from threading import Thread
from types import SimpleNamespace

import numpy as np

from .inference import serve_inference
from .search import search


class Battle:
    def __init__(self, ids=(101, 20, 99, 15)):
        self.obs = {"active_action_ids": np.array(ids)}
        self.root = self.obs
        self.length = 0
        self.ended = False
        self.speculating = False
        self.actions = []

    def checkpoint(self):
        assert not self.speculating
        self.speculating = True
        return self.root

    def restore(self, root):
        assert self.speculating and root is self.root
        self.obs = root
        self.length = 0
        self.ended = False

    def finish_rollout(self, root):
        self.restore(root)
        self.speculating = False

    def step(self, action):
        assert not self.ended and action in self.obs["active_action_ids"]
        self.actions.append(action)
        self.length += 1
        self.obs = {"active_action_ids": np.array([7]), "source": action}
        self.ended = action in (101, 99)
        return self.obs, {101: 1, 20: 0, 99: -1}[action], action == 101, action == 99, {}


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_rewinds_terminal_and_truncated_branches_and_bootstraps_live_children(self):
        env = Battle()
        calls = []

        def values(observations):
            calls.append([obs["source"] for obs in observations])
            self.assertFalse(env.speculating)
            return [4]

        result = search(env, [0.3, 0.2, 0.1, 0], values, self.rng,
                        budget=3, discount=0.5, gumbel_scale=0)
        self.assertEqual(env.actions, [101, 20, 99])
        self.assertEqual(env.length, 0)
        self.assertFalse(env.ended)
        self.assertIs(env.obs, env.root)
        self.assertEqual(calls, [[20]])
        self.assertEqual(result.action, 20)
        self.assertEqual(result.evaluated_actions, 3)
        np.testing.assert_array_equal(result.action_ids, [101, 20, 99, 15])
        self.assertEqual(np.argmax(result.action_weights), 1)
        self.assertAlmostEqual(result.action_weights.sum(), 1)
        self.assertGreater(result.action_weights[-1], 0)

    def test_gumbel_candidates_use_root_ids_not_flat_slots(self):
        env = Battle()
        rng = SimpleNamespace(gumbel=lambda size: np.array([0, 5, 0, 0]))
        result = search(env, [3, 0, 1, 0], lambda obs: [0], rng, budget=1, discount=0.5)
        self.assertEqual(env.actions, [20])
        self.assertEqual(result.action, 20)

    def test_only_action_needs_no_simulation_or_inference(self):
        env = Battle((20,))
        result = search(env, [0], None, self.rng, budget=8, discount=0.5)
        self.assertEqual(result.action, 20)
        self.assertEqual(result.evaluated_actions, 0)
        self.assertEqual(env.actions, [])
        np.testing.assert_array_equal(result.action_weights, [1])

    def test_restores_on_step_error(self):
        env = Battle()
        # Battle.step will raise for the out-of-fixture action after mutating state.
        with self.assertRaises(KeyError):
            search(env, [0, 0, 0, 1], None, self.rng, budget=1, discount=0.5, gumbel_scale=0)
        self.assertFalse(env.speculating)
        self.assertIs(env.obs, env.root)
        self.assertEqual(env.length, 0)


class BatchingTest(unittest.TestCase):
    def test_batches_value_requests_across_workers_and_routes_results(self):
        def worker(pipe):
            with pipe:
                pipe.send(("done", pipe.recv()))

        def predict(kind, batch):
            calls.append((kind, batch))
            return [s.upper() for s in batch]

        calls = []
        workers = {}
        threads = []
        for name in "ab":
            parent, child = Pipe()
            child.send(("value", [f"{name}0", f"{name}1"]))
            threads.append(Thread(target=worker, args=(child,), daemon=True))
            workers[parent] = None
        for thread in threads:
            thread.start()
        try:
            summaries, stats = serve_inference(workers, predict, max_batch=3, batch_wait=1)
        finally:
            for thread in threads:
                thread.join(timeout=1)
            for parent in workers:
                parent.close()
        self.assertCountEqual(summaries, [["A0", "A1"], ["B0", "B1"]])
        self.assertEqual([len(batch) for _, batch in calls], [3, 1])
        self.assertEqual((stats["value"].batches, stats["value"].graphs), (2, 4))
        self.assertEqual(stats["policy"].batches, 0)


if __name__ == "__main__":
    unittest.main()
