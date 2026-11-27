"""Run a headless checkpoint regression in a fresh VCMI process."""

import argparse
import os
import traceback
from typing import cast

import numpy as np

from vcmi_gym.envs.v16._types import GraphObservation
from vcmi_gym.envs.v16.vcmi_env import BattleInfo, VcmiEnv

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
    # Run as a standalone process; VCMI owns process-global state and threads.
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="gym/ml-mini.vmap")
    parser.add_argument("--model", help="VCMI resource path to a v16 ONNX opponent")
    args = parser.parse_args()
    try:
        run(cast(str, args.map), cast(str | None, args.model))
    except Exception:
        traceback.print_exc()
        os._exit(1)
