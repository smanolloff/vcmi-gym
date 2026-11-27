"""Exercise v16 decisions and checkpointing with two external players."""

import argparse
import os
import random
import traceback
from collections.abc import Mapping
from typing import cast

from vcmi_gym.envs.v16 import BattleSession
from vcmi_gym.envs.v16._types import GraphObservation
from vcmi_gym.envs.v16.battle_session import BattleDecision
from vcmi_gym.envs.v16.pyconnector import ACTION_TYPES
from vcmi_gym.envs.v16.vcmi_env import Action
from vcmi_gym.tools.checkpoint_smoke_v16 import assert_observation


class Policy:
    """A seeded controller that prefers defend so replays can check RNG state."""

    def __init__(self, seed: int) -> None:
        self.rng: random.Random = random.Random(seed)
        self.turns: int = 0

    def checkpoint(self) -> tuple[int, tuple[object, ...]]:
        """Save the turn counter and random generator state."""
        return self.turns, cast(tuple[object, ...], self.rng.getstate())

    def restore(self, checkpoint: object) -> None:
        """Restore the saved turn counter and random generator state."""
        self.turns, rng = cast(tuple[int, tuple[object, ...]], checkpoint)
        self.rng.setstate(rng)

    def act(self, observation: GraphObservation) -> int:
        """Select a legal action from the current observation."""
        self.turns += 1
        ids = observation["active_action_ids"]
        rows = Action.decode_many(observation["nodes"]["Action"][ids])
        legal = cast(list[int], ids.tolist())
        defend = [id_ for id_, row in zip(legal, rows, strict=True) if row.ACTION_TYPE == ACTION_TYPES["DEFEND"]]
        return self.rng.choice(defend or legal)


def _act(policies: Mapping[int, Policy], decision: BattleDecision) -> int:
    assert decision.player is not None, decision.id
    return policies[decision.player].act(decision.observation)


def play_to_terminal(session: BattleSession, policies: Mapping[int, Policy]) -> None:
    """Play decisions until the session publishes a terminal observation."""
    for _ in range(600):
        decision = session.decision
        if decision.terminal:
            assert decision.player is None
            return
        session.step(decision.id, _act(policies, decision))
    raise AssertionError("No terminal observation after 600 decisions")


def run(mapname: str) -> None:
    """Test replay across players, stale IDs, controller state, and battle resets."""
    policies = {0: Policy(10), 1: Policy(20)}
    session = BattleSession(
        controllers=policies,
        mapname=mapname,
        seed=1,
        vcmi_timeout=8,
        boot_timeout=12,
        user_timeout=20,
    )
    initial = session.reset()
    rendered = session.render()
    assert rendered.strip() and session.render() == rendered
    root = session.checkpoint()
    root_policies = {player: policy.checkpoint() for player, policy in policies.items()}
    assert initial.player is not None
    first_action = _act(policies, initial)
    first_next = session.step(initial.id, first_action)

    assert first_next.id > initial.id
    saw_same = first_next.player == initial.player
    other = first_next
    for _ in range(16):
        if other.player != initial.player:
            break
        decision = other
        other = session.step(decision.id, _act(policies, decision))
        saw_same |= other.player == decision.player
    assert other.player == 1 - initial.player
    other_checkpoint = session.checkpoint()
    other_policies = {player: policy.checkpoint() for player, policy in policies.items()}
    other_next = session.step(other.id, _act(policies, other))
    saw_same |= other_next.player == other.player
    if not saw_same:
        for _ in range(32):
            decision = session.decision
            next_ = session.step(decision.id, _act(policies, decision))
            if decision.player == next_.player:
                saw_same = True
                break
    assert saw_same, "Map must produce consecutive decisions by the same player"

    from_other = session.restore(other_checkpoint)
    assert from_other.player == other.player
    assert session.render().strip()
    assert {player: policy.checkpoint() for player, policy in policies.items()} == other_policies
    assert_observation(from_other.observation, other.observation)
    repeated = session.step(from_other.id, _act(policies, from_other))
    assert repeated.player == other_next.player
    assert_observation(repeated.observation, other_next.observation)

    session.restore(other_checkpoint)
    restored = session.restore(root)
    assert restored.player == initial.player and restored.id > other.id
    assert {player: policy.checkpoint() for player, policy in policies.items()} == root_policies
    assert_observation(restored.observation, initial.observation)
    try:
        session.step(initial.id, first_action)
    except Exception as error:
        assert "Stale battle decision ID" in str(error), error
    else:
        raise AssertionError("Accepted an action from a discarded decision")
    assert _act(policies, restored) == first_action
    assert_observation(session.step(restored.id, first_action).observation, first_next.observation)

    play_to_terminal(session, policies)
    assert session.render().strip()
    assert_observation(session.restore(root).observation, initial.observation)
    committed = session.end_search(root)
    assert_observation(session.step(committed.id, first_action).observation, first_next.observation)
    play_to_terminal(session, policies)
    assert session.render().strip()
    assert not session.reset().terminal

    turns_before = {player: policy.turns for player, policy in policies.items()}
    session.checkpoint()
    play_to_terminal(session, policies)
    assert not session.reset().terminal
    assert {player: policy.turns for player, policy in policies.items()} == turns_before
    print("Two-player battle session smoke test passed", flush=True)
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="gym/ml-mini.vmap")
    args = parser.parse_args()
    try:
        run(cast(str, args.map))
    except Exception:
        traceback.print_exc()
        os._exit(1)
