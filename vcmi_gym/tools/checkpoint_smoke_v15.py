"""Run a headless checkpoint regression in a fresh VCMI process."""

import argparse
import os
import traceback

import numpy as np

from vcmi_gym.envs.v15.vcmi_env import VcmiEnv


def assert_observation(actual, expected):
    for key, nodes in expected["nodes"].items():
        np.testing.assert_array_equal(actual["nodes"][key], nodes, err_msg=key)
    for key, edges in expected["edges"].items():
        for field, values in edges.items():
            np.testing.assert_array_equal(actual["edges"][key][field], values, err_msg=str(key))
    np.testing.assert_array_equal(actual["active_action_ids"], expected["active_action_ids"])


def assert_step(actual, expected):
    assert_observation(actual[0], expected[0])
    assert actual[1:4] == expected[1:4], (actual[1:4], expected[1:4])


def play_to_terminal(env):
    for _ in range(300):
        _, _, terminal, truncated, _ = env.step(int(env.defend_action()))
        if terminal:
            return
        assert not truncated, "expected a terminal observation before truncation"
    raise AssertionError("no terminal observation after 300 decisions")


def run(mapname, model):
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
    action = int(root_obs["active_action_ids"][0])
    first = env.step(action)
    assert not any(first[2:4]), "the first action must leave another decision"

    middle_obs = env.obs
    middle = env.checkpoint()
    second_action = int(middle_obs["active_action_ids"][0])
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
    env.step(int(env.obs["active_action_ids"][0]))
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
    parser.add_argument("--model", help="VCMI resource path to a v15 ONNX opponent")
    args = parser.parse_args()
    try:
        run(args.map, args.model)
    except Exception:
        traceback.print_exc()
        os._exit(1)
