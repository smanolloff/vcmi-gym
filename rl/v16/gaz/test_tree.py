import unittest
from types import SimpleNamespace

import numpy as np

from .actors import label_game
from .tree import SearchConfig, make_node, simulate, tree_search


class Session:
    def __init__(self, positions):
        self.positions = positions
        self.actions = []
        self.id = 0
        self.active = False
        self.publish("root")

    def publish(self, position):
        self.position = position
        self.id += 1
        player, edges = self.positions[position]
        self.decision = SimpleNamespace(
            id=self.id,
            player=player,
            observation={"active_action_ids": np.array(list(edges), dtype=np.int64)},
            terminal=player is None,
            winner=None if player is not None else int(position),
        )
        return self.decision

    def checkpoint(self):
        assert not self.active
        self.active = True
        return self.position

    def restore(self, position):
        assert self.active
        return self.publish(position)

    def end_search(self, position):
        decision = self.restore(position)
        self.active = False
        return decision

    def step(self, decision_id, action):
        assert decision_id == self.id, (decision_id, self.id)
        self.actions.append(action)
        return self.publish(self.positions[self.position][1][action])


def winner(decision, depth):
    return decision.winner


def evaluate(obs):
    return np.zeros(len(obs["active_action_ids"])), 0.0


class TreeTest(unittest.TestCase):
    def test_search_runs_deeper_and_rewinds_from_terminal(self):
        battle = Session(
            {
                "root": (0, {51: "same", 33: "other"}),
                "same": (0, {9: "0"}),
                "other": (1, {9: "1"}),
                "0": (None, {}),
                "1": (None, {}),
            }
        )
        start_id = battle.decision.id
        config = SearchConfig(simulations=8, max_considered_actions=2, gumbel_scale=0)
        found = tree_search(battle, evaluate, winner, None, config)

        self.assertEqual(found.action, 51)
        self.assertEqual(found.depth_reached, 2)
        self.assertEqual(found.root_visits.tolist(), [4, 4])
        self.assertGreater(found.action_weights[0], 0.9)
        self.assertEqual(battle.position, "root")
        self.assertGreater(battle.decision.id, start_id)
        self.assertFalse(battle.active)
        self.assertFalse(battle.step(battle.decision.id, found.action).terminal)

    def test_halving_reallocates_budget_to_survivors_but_weights_all_legal_actions(self):
        battle = Session(
            {
                "root": (0, {53: "0", 101: "1", 3: "0", 9: "1", 41: "-1"}),
                "0": (None, {}),
                "1": (None, {}),
                "-1": (None, {}),
            }
        )
        config = SearchConfig(simulations=8, max_considered_actions=4, gumbel_scale=0)
        found = tree_search(battle, evaluate, winner, None, config)
        self.assertEqual(found.action, 53)
        self.assertEqual(found.root_visits.tolist(), [3, 1, 3, 1, 0])
        self.assertGreater(found.action_weights[-1], 0)
        self.assertAlmostEqual(found.action_weights.sum(), 1)

    def test_root_noise_changes_selection_but_not_policy_target(self):
        battle = Session({"root": (0, {12: "-1", 51: "-1"}), "-1": (None, {})})
        rng = SimpleNamespace(gumbel=lambda size: np.array([0.0, 2.0]))
        config = SearchConfig(simulations=1)
        found = tree_search(battle, lambda obs: (np.array([1.0, 0.0]), 0.0), winner, rng, config)
        self.assertEqual(found.action, 51)
        self.assertEqual(found.root_visits.tolist(), [0, 1])
        self.assertGreater(found.action_weights[0], found.action_weights[1])

    def test_leaf_backup_changes_sign_only_when_player_changes(self):
        for next_player, expected in ((0, 0.75), (1, -0.75)):
            with self.subTest(next_player=next_player):
                battle = Session({"root": (0, {12: "child"}), "child": (next_player, {7: "0"}), "0": (None, {})})
                root = make_node(battle.decision, evaluate)
                leaf = lambda obs: (np.zeros(1), 0.75)
                depth = simulate(battle, battle.decision, root, 0, leaf, winner, SearchConfig())
                self.assertEqual(depth, 1)
                self.assertAlmostEqual(root.value_sums[0], expected)

    def test_depth_cap_and_fresh_ids(self):
        battle = Session({"root": (0, {12: "child", 15: "child"}), "child": (1, {7: "0"}), "0": (None, {})})
        found = tree_search(battle, evaluate, winner, None, SearchConfig(6, 2, 1, 0))
        self.assertEqual(found.depth_reached, 1)
        self.assertNotIn(7, battle.actions)

    def test_only_action_has_one_hot_target_without_search(self):
        battle = Session({"root": (0, {12: "0"}), "0": (None, {})})
        found = tree_search(battle, None, winner, None, SearchConfig())
        self.assertEqual(found.action, 12)
        self.assertEqual(found.action_weights.tolist(), [1.0])
        self.assertEqual(found.root_visits.tolist(), [0])
        self.assertFalse(battle.active)

    def test_game_targets_use_player_not_move_parity(self):
        rows = [(dict(), player, np.ones(1)) for player in (1, 1, 0, 1)]
        self.assertEqual([s.value for s in label_game(rows, 1)], [1, 1, -1, 1])
        self.assertEqual([s.value for s in label_game(rows, -1)], [0, 0, 0, 0])


class ModelStateTest(unittest.TestCase):
    def test_loads_bare_and_wrapped_state_dicts(self):
        from torch import nn, testing

        from .model import load_model_state

        source = nn.Linear(2, 1)
        wrapper = nn.Module()
        wrapper.model = source
        for state in (source.state_dict(), wrapper.state_dict()):
            target = nn.Linear(2, 1)
            load_model_state(target, state)
            testing.assert_close(target.state_dict(), source.state_dict())

    def test_rejects_separate_policy_and_value_state_dicts(self):
        from torch import nn

        from .model import load_model_state

        wrapper = nn.Module()
        wrapper.model_policy = nn.Linear(2, 1)
        wrapper.model_value = nn.Linear(2, 1)
        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            load_model_state(nn.Linear(2, 1), wrapper.state_dict())


class LearnerTest(unittest.TestCase):
    def test_ragged_policy_loss_matches_independent_log_softmax(self):
        import torch

        from .learning import policy_loss

        logits = torch.tensor([1000.0, -1000.0, 7.0, 8.0, 9.0, 300.0], requires_grad=True)
        graph_index = torch.tensor([0, 0, 1, 1, 1, 2])
        weights = torch.tensor([0.75, 0.25, 0.0, 0.6, 0.4, 1.0])
        expected = torch.stack(
            [-(logits[sl].log_softmax(0) * weights[sl]).sum() for sl in (slice(0, 2), slice(2, 5), slice(5, 6))]
        ).mean()
        loss = policy_loss(logits, graph_index, weights, 3)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
