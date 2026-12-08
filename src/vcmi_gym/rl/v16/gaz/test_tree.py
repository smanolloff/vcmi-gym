"""Test checkpointed tree search, model checkpoints, and losses."""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING, NamedTuple, cast
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from .actors import Sample, TargetStats, army_efficiency, label_game, summarize_targets
from .rollouts import Branch, RolloutPair, TeacherBranch, compare_rollouts, summarize_rollouts, summarize_teacher
from .test_gaz import FixedNoise
from .train import LearningRateSchedule, scheduled_learning_rate
from .tree import LeafPrediction, SearchConfig, SearchProfile, make_node, simulate, tree_search

if TYPE_CHECKING:
    from ..gnn_model import GNNModel, Observation


class _Decision(NamedTuple):
    id: int
    player: int | None
    observation: Observation
    terminal: bool
    score: float | None


class Session:
    """A deterministic tree that returns a fresh ID each time it publishes a decision."""

    def __init__(self, positions: dict[str, tuple[int | None, dict[int, str]]]) -> None:
        self.positions: dict[str, tuple[int | None, dict[int, str]]] = positions
        self.actions: list[int] = []
        self.id: int = 0
        self.active: bool = False
        self.position: str = "root"
        self.decision: _Decision = self.publish(self.position)

    def publish(self, position: str) -> _Decision:
        """Replace the fixture's visible decision and advance its ID."""
        self.position = position
        self.id += 1
        player, edges = self.positions[position]
        self.decision = _Decision(
            id=self.id,
            player=player,
            observation={"active_action_ids": np.array(list(edges), dtype=np.int64)},
            terminal=player is None,
            score=None if player is not None else float(position),
        )
        return self.decision

    def checkpoint(self) -> str:
        """Save the current fixture position, even during search."""
        assert not self.decision.terminal
        self.active = True
        return self.position

    def restore(self, position: str) -> _Decision:
        """Publish a fresh decision for the saved position."""
        assert self.active
        return self.publish(position)

    def end_search(self, position: str) -> _Decision:
        """Restore the root and clear the in-progress search flag."""
        decision = self.restore(position)
        self.active = False
        return decision

    def step(self, decision_id: int, action: int) -> _Decision:
        """Follow the specified edge in the fixture tree."""
        assert decision_id == self.id, (decision_id, self.id)
        self.actions.append(action)
        return self.publish(self.positions[self.position][1][action])


def terminal_value(decision: _Decision, _depth: int) -> float | None:
    """Return the fixture's terminal score for side 0, if any."""
    return decision.score


def evaluate(obs: Observation) -> tuple[NDArray[np.float64], float]:
    """Assign a uniform prior and neutral value to every fixture position."""
    return np.zeros(cast(NDArray[np.int64], obs["active_action_ids"]).size), 0.0


class TreeTest(unittest.TestCase):
    """Check tree search statistics and checkpoint branching."""

    def test_paired_rollouts_share_the_root_and_leave_real_play_untouched(self) -> None:
        """Compare a cutoff with a full continuation, then commit a real move."""
        battle = Session(
            {
                "root": (0, {51: "left", 33: "right"}),
                "left": (1, {7: "deeper"}),
                "deeper": (0, {7: "-0.1"}),
                "right": (1, {7: "0.2"}),
                "0.2": (None, {}),
                "-0.1": (None, {}),
            }
        )

        def finish(decision: _Decision, depth: int) -> tuple[float, bool, bool | None] | None:
            if decision.score is not None:
                return decision.score, False, True
            return (-0.3, True, None) if depth == 2 else None

        pair = compare_rollouts(battle, 51, 33, lambda _: 7, finish, max_plies=2)
        self.assertEqual(pair, RolloutPair(Branch(-0.3, True, 2), Branch(0.2, False, 2, True)))
        self.assertEqual(battle.actions, [51, 7, 33, 7])
        self.assertFalse(battle.active)
        self.assertEqual(battle.position, "root")
        _ = battle.step(battle.decision.id, 33)
        self.assertEqual(battle.position, "right")
        summary = summarize_rollouts([pair, RolloutPair(Branch(-0.1, False, 3), Branch(0.2, False, 2))])
        self.assertEqual(summary["complete_pairs"], 1)
        self.assertEqual(summary["greedy_cutoffs"], 1)
        self.assertAlmostEqual(summary["mean_search_minus_greedy"], 0.3)

    def test_teacher_rollout_only_plays_a_distinct_action(self) -> None:
        """Reuse a matching branch and restore the root before a distinct third move."""
        for search_action, teacher_action, expected in ((2, 2, [1, 2]), (2, 3, [1, 2, 3]), (1, 3, [1, 3])):
            with self.subTest(search_action=search_action, teacher_action=teacher_action):
                battle = Session(
                    {"root": (0, {1: "0", 2: "0.2", 3: "0.4"}), "0": (None, {}), "0.2": (None, {}), "0.4": (None, {})}
                )

                def finish(decision: _Decision, _depth: int) -> tuple[float, bool, bool]:
                    assert decision.score is not None
                    return decision.score, False, decision.score > 0.2

                pair = compare_rollouts(
                    battle, 1, search_action, lambda _: 0, finish, max_plies=1, teacher_action=teacher_action
                )
                self.assertEqual(battle.actions, expected)
                self.assertEqual(
                    pair.teacher,
                    TeacherBranch(
                        teacher_action, Branch(0.2 if teacher_action == 2 else 0.4, False, 1, teacher_action == 3)
                    ),
                )
                self.assertFalse(battle.active)
                self.assertEqual(battle.position, "root")
                summary = summarize_teacher([[pair]], against_greedy=False)
                expected_gain = {1: 0.4, 2: 0.2}[search_action] if teacher_action == 3 else 0
                self.assertEqual(summary["mean_teacher_minus_reference"], expected_gain)
                self.assertEqual(summary["mean_teacher_minus_reference_win_rate"], int(teacher_action == 3))

    def test_search_expands_each_edge_once_and_restores_root(self) -> None:
        """Jump to saved inner positions rather than replaying their root moves."""
        battle = Session(
            {
                "root": (0, {51: "same", 33: "other"}),
                "same": (0, {9: "0.6"}),
                "other": (1, {9: "0.2"}),
                "0.6": (None, {}),
                "0.2": (None, {}),
            }
        )
        start_id = battle.decision.id
        config = SearchConfig(simulations=8, max_considered_actions=2, gumbel_scale=0)
        profile = SearchProfile()
        found = tree_search(battle, evaluate, terminal_value, None, config, profile=profile)

        self.assertEqual(battle.actions, [51, 33, 9, 9])
        self.assertEqual(profile.checkpoints, 3)
        self.assertEqual(profile.restores, 4)
        self.assertEqual(profile.speculative_steps, 4)
        self.assertEqual(found.action, 51)
        self.assertEqual(found.depth_reached, 2)
        self.assertEqual(found.root_visits.tolist(), [4, 4])
        self.assertGreater(found.action_weights.item(0), 0.9)
        self.assertEqual(battle.position, "root")
        self.assertGreater(battle.decision.id, start_id)
        self.assertFalse(battle.active)
        self.assertFalse(battle.step(battle.decision.id, found.action).terminal)

    def test_root_only_replays_prefixes_without_changing_the_search_result(self) -> None:
        """Use one snapshot and count repeated edges separately from expansions."""
        positions: dict[str, tuple[int | None, dict[int, str]]] = {
            "root": (0, {51: "same", 33: "other"}),
            "same": (0, {9: "0.6"}),
            "other": (1, {9: "0.2"}),
            "0.6": (None, {}),
            "0.2": (None, {}),
        }
        normal = tree_search(Session(positions), evaluate, terminal_value, None, SearchConfig(8, 2, 4, 0))
        battle = Session(positions)
        profile = SearchProfile()
        config = SearchConfig(8, 2, 4, 0, root_only_checkpointing=True)
        replay = tree_search(battle, evaluate, terminal_value, None, config, profile=profile)
        self.assertEqual(battle.actions, [51, 33, 51, 9, 33, 9])
        self.assertEqual(profile.checkpoints, 1)
        self.assertEqual((profile.speculative_steps, profile.replayed_steps), (6, 2))
        self.assertEqual((replay.action, replay.depth_reached), (normal.action, normal.depth_reached))
        np.testing.assert_array_equal(replay.root_visits, normal.root_visits)
        np.testing.assert_array_equal(replay.action_weights, normal.action_weights)

    def test_batches_only_playable_first_wave_leaves_without_changing_search(self) -> None:
        """Check ragged result routing, a terminal candidate, and both checkpoint modes."""
        positions: dict[str, tuple[int | None, dict[int, str]]] = {
            "root": (0, {15: "own", 20: "opponent", 30: "0.1"}),
            "own": (0, {3: "0.6"}),
            "opponent": (1, {4: "0.2", 5: "-0.2"}),
            "0.6": (None, {}),
            "0.2": (None, {}),
            "-0.2": (None, {}),
            "0.1": (None, {}),
        }

        def predict(obs: Observation) -> tuple[NDArray[np.float64], float]:
            logits, _ = evaluate(obs)
            return logits, 0.1 * len(logits)

        calls: list[list[int]] = []

        def evaluate_batch(observations: list[Observation]) -> list[LeafPrediction]:
            predictions = [predict(obs) for obs in observations]
            calls.append([len(logits) for logits, _ in predictions])
            return list(predictions)

        for root_only in (False, True):
            with self.subTest(root_only=root_only):
                calls.clear()
                batched = Session(positions)
                serial = Session(positions)
                config = SearchConfig(12, 3, 4, 0, root_only_checkpointing=root_only)
                single_config = SearchConfig(12, 3, 4, 0, root_only_checkpointing=root_only, root_batching=False)
                want = tree_search(serial, predict, terminal_value, None, single_config, evaluate_batch=evaluate_batch)
                got = tree_search(batched, predict, terminal_value, None, config, evaluate_batch=evaluate_batch)
                self.assertEqual(calls, [[1, 2]])
                self.assertEqual(batched.actions, serial.actions)
                self.assertEqual(batched.position, "root")
                self.assertEqual((got.action, got.depth_reached), (want.action, want.depth_reached))
                np.testing.assert_array_equal(got.root_visits, want.root_visits)
                np.testing.assert_array_equal(got.action_weights, want.action_weights)

    def test_halving_reallocates_budget_to_survivors_but_weights_all_legal_actions(self) -> None:
        """Stop sampling eliminated actions without removing them from the target."""
        battle = Session(
            {
                "root": (0, {53: "1", 101: "-1", 3: "1", 9: "-1", 41: "0"}),
                "0": (None, {}),
                "1": (None, {}),
                "-1": (None, {}),
            }
        )
        config = SearchConfig(simulations=8, max_considered_actions=4, gumbel_scale=0)
        found = tree_search(battle, evaluate, terminal_value, None, config)
        self.assertEqual(found.action, 53)
        self.assertEqual(found.root_visits.tolist(), [3, 1, 3, 1, 0])
        self.assertGreater(found.action_weights.item(-1), 0)
        self.assertAlmostEqual(found.action_weights.sum(), 1)

    def test_tiny_q_span_does_not_make_a_decisive_target(self) -> None:
        """Keep the target near the prior when the Q gap is negligible."""
        positions: dict[str, tuple[int | None, dict[int, str]]] = {
            "root": (0, {0: "0", 1: "0.000000001"}),
            "0": (None, {}),
            "0.000000001": (None, {}),
        }
        config = SearchConfig(2, 2, 1, 0)
        found = tree_search(Session(positions), evaluate, terminal_value, None, config)
        np.testing.assert_allclose(found.action_weights, [0.5, 0.5], atol=1e-7)
        self.assertEqual(found.action, 1)

    def test_unpaired_budget_does_not_change_the_target_after_selection(self) -> None:
        """Exclude the unmatched third visit even if it would flip the ranking."""
        positions: dict[str, tuple[int | None, dict[int, str]]] = {
            "root": (0, {0: "promising", 1: "safe"}),
            "promising": (0, {2: "-1"}),
            "safe": (0, {3: "0.5"}),
            "-1": (None, {}),
            "0.5": (None, {}),
        }

        def predict(obs: Observation) -> tuple[NDArray[np.float64], float]:
            logits, _ = evaluate(obs)
            ids = cast(NDArray[np.int64], obs["active_action_ids"])
            return logits, {2: 0.6, 3: 0.5}[ids.item()] if ids.size == 1 else 0.0

        found = tree_search(Session(positions), predict, terminal_value, None, SearchConfig(3, 2, 2, 0))
        self.assertEqual(found.root_visits.tolist(), [1, 1])
        self.assertEqual(found.action, int(np.argmax(found.action_weights)))
        self.assertEqual((found.first_comparison_visits, found.first_comparison_depth), (1, 1))
        legacy = tree_search(
            Session(positions), predict, terminal_value, None, SearchConfig(3, 2, 2, 0, legacy_root_schedule=True)
        )
        self.assertEqual(legacy.root_visits.tolist(), [2, 1])
        self.assertEqual(legacy.action, 0)
        self.assertGreater(legacy.action_weights.item(1), 0.99)

    def test_short_budget_funds_a_smaller_comparison_instead_of_one_action(self) -> None:
        """Use the remaining budget to compare four of the original twelve candidates."""
        battle = Session({"root": (0, dict.fromkeys(range(12), "0")), "0": (None, {})})
        found = tree_search(battle, evaluate, terminal_value, None, SearchConfig(16, 12, 1, 0))
        self.assertEqual(found.root_visits.tolist(), [2] * 4 + [1] * 8)

    def test_remaining_value_backup_at_same_player_and_opponent_turns(self) -> None:
        """Add accrued material change once, in the correct player's units."""
        for child_player in (0, 1):
            with self.subTest(child_player=child_player):
                battle = Session({"root": (0, {12: "child"}), "child": (child_player, {7: "0.5"}), "0.5": (None, {})})

                def accrued(decision: _Decision) -> float:
                    ids = cast(NDArray[np.int64], decision.observation["active_action_ids"])
                    return 0.2 if ids.item() == 12 else 0.4

                root = make_node(battle.decision, evaluate(battle.decision.observation), battle.checkpoint(), accrued)

                def leaf(obs: Observation, player: int = child_player) -> LeafPrediction:
                    return evaluate(obs)[0], 0.15 if player == 0 else -0.15

                config = SearchConfig()
                _, current = simulate(battle, root, root, 0, leaf, terminal_value, config, accrued_score=accrued)
                assert current is not None
                self.assertAlmostEqual(root.value_sums.item(0), 0.5)  # .2 gained en route, .3 remaining at the child.
                simulate(battle, current, root, 0, leaf, terminal_value, config, accrued_score=accrued)
                self.assertAlmostEqual(root.value_sums.item(0), 0.8)  # Terminal .5 minus the root's .2 on visit 2.
                self.assertAlmostEqual(current.value_sums.item(0), 0.1 if child_player == 0 else -0.1)

    def test_root_noise_changes_selection_but_not_policy_target(self) -> None:
        """Use noise to choose a move, not as part of the training target."""
        battle = Session({"root": (0, {12: "-1", 51: "-1"}), "-1": (None, {})})
        rng = FixedNoise([0.0, 2.0])
        config = SearchConfig(simulations=1)
        found = tree_search(battle, lambda obs: (np.array([1.0, 0.0]), 0.0), terminal_value, rng, config)
        self.assertEqual(found.action, 51)
        self.assertEqual(found.root_visits.tolist(), [0, 1])
        self.assertGreater(found.action_weights.item(0), found.action_weights.item(1))

        targets = TargetStats()
        policy = found.action_weights.astype(np.float32)
        targets.record(found, policy)
        summary = summarize_targets([targets, TargetStats(positions=9)])
        self.assertEqual(summary["changed_move_rate"], 0.1)
        self.assertEqual(summary["target_top_matches_played_rate_on_changed"], 0.0)
        self.assertEqual(summary["mean_target_prob_played_on_changed"], policy.item(1))
        self.assertEqual(summary["mean_target_prob_greedy_on_changed"], policy.item(0))
        self.assertNotIn("mean_target_prob_played_on_changed", summarize_targets([TargetStats(positions=1)]))

    def test_leaf_backup_changes_sign_only_when_player_changes(self) -> None:
        """Back up the same value for consecutive decisions by one player."""
        for next_player, expected in ((0, 0.75), (1, -0.75)):
            with self.subTest(next_player=next_player):
                battle = Session({"root": (0, {12: "child"}), "child": (next_player, {7: "0"}), "0": (None, {})})
                root = make_node(battle.decision, evaluate(battle.decision.observation), battle.checkpoint())

                def leaf(_obs: Observation) -> tuple[NDArray[np.float64], float]:
                    return np.zeros(1), 0.75

                depth, _ = simulate(battle, root, root, 0, leaf, terminal_value, SearchConfig())
                self.assertEqual(depth, 1)
                self.assertAlmostEqual(root.value_sums.item(0), expected)

    def test_depth_cap_and_fresh_ids(self) -> None:
        """Reuse depth-capped evaluations without capturing unusable checkpoints."""
        battle = Session({"root": (0, {12: "child", 15: "child"}), "child": (1, {7: "0"}), "0": (None, {})})
        profile = SearchProfile()
        found = tree_search(battle, evaluate, terminal_value, None, SearchConfig(6, 2, 1, 0), profile=profile)
        self.assertEqual(found.depth_reached, 1)
        self.assertEqual(battle.actions, [12, 15])
        self.assertEqual(profile.checkpoints, 1)

    def test_rejects_a_changed_final_root_before_returning_an_action(self) -> None:
        """A failed final rewind must not pass a cached action to the caller."""
        battle = Session({"root": (0, {12: "0", 15: "0"}), "0": (None, {})})
        finish = battle.end_search

        def wrong_player(position: str) -> _Decision:
            return finish(position)._replace(player=1)

        with (
            patch.object(battle, "end_search", side_effect=wrong_player),
            self.assertRaisesRegex(AssertionError, "Restored checkpoint changed the player or legal actions"),
        ):
            tree_search(battle, evaluate, terminal_value, None, SearchConfig(2, 2, 2, 0))

    def test_only_action_has_one_hot_target_without_search(self) -> None:
        """Skip simulation for a forced move."""
        battle = Session({"root": (0, {12: "0"}), "0": (None, {})})
        found = tree_search(battle, None, terminal_value, None, SearchConfig())
        self.assertEqual(found.action, 12)
        self.assertEqual(found.action_weights.tolist(), [1.0])
        self.assertEqual(found.root_visits.tolist(), [0])
        self.assertFalse(battle.active)

    def test_game_targets_use_player_not_move_parity(self) -> None:
        """Label stored observations by the actual player, not the step index."""
        rows: list[tuple[Observation, int, NDArray[np.float64], float]] = [
            ({}, player, np.ones(1), accrued) for player, accrued in ((1, 0), (1, 0.2), (0, 0.2), (1, -0.2))
        ]
        score = army_efficiency((700, 300), (200, 0))
        self.assertEqual(score, -0.2)
        self.assertEqual([s.value for s in label_game(rows, score)], [0.2, 0.2, -0.2, 0.2])
        self.assertEqual([s.value for s in label_game(rows, score, remaining=True)], [0.1, 0.2, -0.2, 0.0])
        self.assertEqual(army_efficiency((700, 300), (600, 0)), 0.2)
        self.assertEqual(army_efficiency((300, 700), (0, 600)), -0.2)

    def test_terminal_score_is_backed_up_from_side_zero(self) -> None:
        """Convert the terminal score even when the last actor is side 1."""
        battle = Session({"root": (1, {12: "0.4"}), "0.4": (None, {})})
        root = make_node(battle.decision, evaluate(battle.decision.observation), battle.checkpoint())
        simulate(battle, root, root, 0, evaluate, terminal_value, SearchConfig())
        self.assertAlmostEqual(root.value_sums.item(0), -0.4)


class ModelStateTest(unittest.TestCase):
    """Check checkpoint loading for a single shared network."""

    def test_loads_bare_and_wrapped_state_dicts(self) -> None:
        """Accept state dicts with or without the wrapper prefix."""
        from torch import nn, testing

        from .model import load_model_state

        source = nn.Linear(2, 1)
        wrapper = nn.Module()
        wrapper.model = source
        for state in (source.state_dict(), wrapper.state_dict()):
            target = nn.Linear(2, 1)
            load_model_state(target, state)
            testing.assert_close(target.state_dict(), source.state_dict())

    def test_rejects_separate_policy_and_value_state_dicts(self) -> None:
        """Reject incompatible checkpoints containing two networks."""
        from torch import nn

        from .model import load_model_state

        wrapper = nn.Module()
        wrapper.model_policy = nn.Linear(2, 1)
        wrapper.model_value = nn.Linear(2, 1)
        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            load_model_state(nn.Linear(2, 1), wrapper.state_dict())


class LearnerTest(unittest.TestCase):
    """Check the learner's ragged policy objective."""

    def test_learning_rate_decay_uses_absolute_iterations_and_holds_final_rate(self) -> None:
        """Continue a schedule from its original start when resuming later."""
        schedule: LearningRateSchedule = {"initial": 0.001, "final": 0.0001, "first_iteration": 8, "iterations": 3}
        self.assertEqual(scheduled_learning_rate(schedule, 8), 0.001)
        self.assertAlmostEqual(scheduled_learning_rate(schedule, 9), 0.00055)
        self.assertEqual(scheduled_learning_rate(schedule, 10), 0.0001)
        self.assertEqual(scheduled_learning_rate(schedule, 11), 0.0001)

    def test_value_warmup_updates_only_the_value_head(self) -> None:
        """Preserve the policy and shared features even with decoupled weight decay."""
        import torch

        from . import learning
        from .inference import GNNInference

        class Toy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk: torch.nn.Linear = torch.nn.Linear(1, 1)
                self.value_head: torch.nn.Linear = torch.nn.Linear(1, 1)
                self.policy_head: torch.nn.Linear = torch.nn.Linear(1, 1)

            def forward_value(self, batch: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, self.value_head(self.trunk(batch)))

        model = Toy()
        gnn = cast("GNNModel", cast(object, model))
        inference = GNNInference(gnn, "cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        with patch.object(learning, "graph_batch", return_value=torch.ones((1, 1))):
            learning.learn(
                gnn,
                inference,
                optimizer,
                [Sample({}, 0, np.ones(1), 1.0)],
                np.random.default_rng(1),
                updates=1,
                batch_size=1,
                value_only=True,
            )
        self.assertFalse(torch.equal(before["value_head.bias"], model.value_head.bias))
        for name, parameter in model.named_parameters():
            if not name.startswith("value_head."):
                torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)

    def test_ragged_policy_loss_matches_independent_log_softmax(self) -> None:
        """Normalize the policy loss per graph with finite gradients."""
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
        torch.autograd.backward(loss)
        grad = logits.grad
        assert grad is not None
        self.assertTrue(torch.isfinite(grad).all())


if __name__ == "__main__":
    unittest.main()
