"""Run a headless checkpoint regression in a fresh VCMI process."""

import argparse
import os
import traceback
from typing import cast

import numpy as np

from vcmi_gym.envs.v16._types import GraphObservation
from vcmi_gym.envs.v16.battle_session import BattleDecision, BattleSession
from vcmi_gym.envs.v16.vcmi_env import BattleInfo, Global, Player, VcmiEnv

type StepResult = tuple[GraphObservation, float, bool, bool, BattleInfo]


def assert_observation(actual: GraphObservation, expected: GraphObservation) -> None:
    """Compare graph attributes, edges, and legal action IDs after a rewind."""
    for key, nodes in expected["nodes"].items():
        np.testing.assert_array_equal(actual["nodes"][key], nodes, err_msg=key)
    for key, edge in expected["edges"].items():
        actual_edge = actual["edges"][key]
        np.testing.assert_array_equal(actual_edge["index"], edge["index"], err_msg=str(key))
        np.testing.assert_array_equal(actual_edge["attrs"], edge["attrs"], err_msg=str(key))
    np.testing.assert_array_equal(actual["active_action_ids"], expected["active_action_ids"])


def assert_decision(actual: BattleDecision, expected: BattleDecision, context: str) -> None:
    """Compare two-sided decisions without comparing their freshly assigned IDs."""
    assert actual[1:4] == expected[1:4], (context, actual[1:4], expected[1:4])
    try:
        assert_observation(actual.observation, expected.observation)
    except AssertionError as exc:
        raise AssertionError(f"{context}: {exc}") from exc


def terminal_summary(decision: BattleDecision) -> tuple[int, float, float]:
    """Read the side-independent outcome and army values from a terminal graph."""
    assert decision.terminal
    nodes = decision.observation["nodes"]
    battle = Global.decode_one(cast(np.typing.NDArray[np.float32], nodes["Global"][0]))
    left, right = Player.decode_many(nodes["Player"])
    assert (left.BATTLE_SIDE, right.BATTLE_SIDE) == (0, 1)
    return battle.BATTLE_WINNER, left.ARMY_VALUE_NOW_REL0, right.ARMY_VALUE_NOW_REL0


def run_selfplay(mapname: str) -> None:
    """Check two-sided restores and replay with native-terrain stat bonuses."""
    units = "core:pikeman,core:archer,core:griffin,core:swordsman,core:monk,core:cavalier,core:angel"
    seed = 23
    session = BattleSession(
        mapname=mapname,
        seed=seed,
        random_armies=True,
        random_army_value_min=1000,
        random_army_value_max=10000,
        whitelist=units,
        opponent_whitelist=units,
        random_terrain_chance=100,
        battlefield_pattern="^core:grass_hills$",
    )
    rng = np.random.default_rng(seed)
    for game in range(3):
        if game:
            session.reset()
        for ply in range(60):
            root = session.decision
            if root.terminal:
                break
            root_checkpoint = session.checkpoint()
            decision = root
            path: list[tuple[int, BattleDecision]] = []
            for _ in range(4):
                if decision.terminal:
                    break
                action = int(rng.choice(decision.observation["active_action_ids"]))
                decision = session.step(decision.id, action)
                path.append((action, decision))

            context = f"seed={seed}, game={game}, ply={ply}, actions={[a for a, _ in path]}"
            decision = session.restore(root_checkpoint)
            for action, expected in path:
                if expected.terminal:
                    break
                decision = session.step(decision.id, action)
                if decision.player != root.player:
                    nested_checkpoint = session.checkpoint()
                    assert_decision(session.restore(nested_checkpoint), expected, f"{context}: nested restore")
                    break

            for _ in range(3):
                decision = session.restore(root_checkpoint)
                assert_decision(decision, root, f"{context}: root restore")
                for depth, (action, expected) in enumerate(path, 1):
                    decision = session.step(decision.id, action)
                    assert_decision(decision, expected, f"{context}: step {depth} after restore")

            decision = session.end_search(root_checkpoint)
            assert_decision(decision, root, f"{context}: final rewind")
            first_action, expected = path[0]
            committed = session.step(decision.id, first_action)
            if expected.terminal:
                # Either controller may deliver the terminal notification outside a rollout.
                assert terminal_summary(committed) == terminal_summary(expected), f"{context}: committed outcome"
            else:
                assert_decision(committed, expected, f"{context}: committed action")
    print("Two-sided native checkpoint regression passed", flush=True)
    # VCMI owns process-global state and threads.
    os._exit(0)


def assert_step(actual: StepResult, expected: StepResult) -> None:
    """Compare the replayed decision and its reward and end flags."""
    assert_observation(actual[0], expected[0])
    assert actual[1:4] == expected[1:4], (actual[1:4], expected[1:4])


def play_to_terminal(env: VcmiEnv) -> None:
    """Defend until the opponent wins the battle."""
    for _ in range(300):
        _, _, terminal, truncated, _ = env.step(env.defend_action())
        if terminal:
            return
        assert not truncated, "expected a terminal observation before truncation"
    raise AssertionError("no terminal observation after 300 decisions")


def run(mapname: str, model: str | None) -> None:
    """Check nested checkpoints, terminal rewinds, and resets in a native battle."""
    env = VcmiEnv(
        mapname=mapname,
        opponent="MMAI_MODEL" if model else "BattleAI",
        opponent_model=model,
        seed=1,
        vcmi_timeout=8,
        boot_timeout=12,
        user_timeout=20,
    )
    root_obs = env.obs
    root = env.checkpoint()
    action = root_obs["active_action_ids"].item(0)
    first = env.step(action)
    assert not any(first[2:4]), "the first action must leave another decision"

    middle_obs = env.obs
    middle = env.checkpoint()
    second_action = middle_obs["active_action_ids"].item(0)
    second = env.step(second_action)
    assert_observation(env.restore(middle), middle_obs)
    assert_step(env.step(second_action), second)

    assert_observation(env.restore(root), root_obs)
    play_to_terminal(env)
    assert_observation(env.restore(root), root_obs)
    assert not env.terminated and env.steps_this_episode == 0
    assert_step(env.step(action), first)

    assert_observation(env.end_search(root), root_obs)
    assert_step(env.step(action), first)
    play_to_terminal(env)
    env.reset()

    env.checkpoint()
    env.step(env.obs["active_action_ids"].item(0))
    env.reset()
    assert not env.terminated and not env.truncated and env.steps_this_episode == 0

    env.checkpoint()
    play_to_terminal(env)
    obs, _ = env.reset()
    assert not env.terminated and not env.truncated and env.steps_this_episode == 0
    assert len(obs["active_action_ids"]) > 0, "reset must return a playable decision"
    print(f"Checkpoint smoke test passed against {model or 'BattleAI'}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="gym/ml-mini.vmap")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", help="VCMI resource path to a v16 ONNX opponent")
    mode.add_argument("--self-play", action="store_true", help="verify two-sided rewind and deterministic transitions")
    args = parser.parse_args()
    try:
        mapname = cast(str, args.map)
        if cast(bool, args.self_play):
            run_selfplay(mapname)
        else:
            run(mapname, cast(str | None, args.model))
    except Exception:
        traceback.print_exc()
        os._exit(1)
