# =============================================================================
# Copyright 2024 Simeon Manolov <s.manolloff@gmail.com>.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

import argparse
import json
import os
import time
from datetime import datetime

import torch

from vcmi_gym.envs.v15.vcmi_env import VcmiEnv
from vcmi_gym.rl.v15.dual_vec_env import DualVecEnv, EnvMeta
from vcmi_gym.rl.v15.gnn_model import GNNModel
from vcmi_gym.rl.v15.ppo_gnn import (
    PPOModel,
    ModelLoader,
    eval_model,
)

OLD_TO_NEW_EDGE_MODULE_NAMES = {
    "<Global___Has___Action>": "<Global___To___Action>",
    "<Unit___By___Action>": "<Unit___Has___Action>",
}


# For eval_model
class DummyLogger:
    def debug(self):
        pass


def main(model, venv, num_vsteps, num_reports, player, opponent, dual_venv_kwargs):
    assert num_vsteps % num_reports == 0
    report_vsteps = num_vsteps // num_reports
    winrates = []
    efficiency_sum = 0.0
    resets = []
    times = []

    print("0%...")
    for i in range(num_reports):
        t0 = time.time()
        stats = eval_model(DummyLogger(), model, venv, report_vsteps, reset=False)
        s = time.time() - t0
        times.append(s)
        resets.append(stats.num_episodes)
        if stats.num_episodes > 0:
            winrates.append(stats.ep_is_success_mean)
            efficiency_sum += stats.ep_value_mean * stats.num_episodes / 1000.0

        print(
            "%d%%... vstep=%d step=%d episode=%d resets: %d steps/s: %-6.0f resets/s: %-6.2f winrate=(%.0f%%)"
            % (
                (100 // num_reports) * (i + 1),
                report_vsteps + report_vsteps * i,
                venv.num_envs * (report_vsteps + report_vsteps * i),
                sum(resets),
                stats.num_episodes,
                venv.num_envs * report_vsteps / s,
                stats.num_episodes / s,
                100 * stats.ep_is_success_mean,
            )
        )

    print("")
    print("*** Player: %s" % player)
    print("*** Opponent: %s" % opponent)
    print("*** %s" % dual_venv_kwargs)
    print("")
    print("* Total time: %.2f seconds" % sum(times))
    print("* Total steps: %d" % (num_vsteps * venv.num_envs))
    print("* Total resets: %d (%.2f resets/s)" % (sum(resets), sum(resets) / sum(times)))
    print(
        "* Average vsteps/s: %.0f (%.0f steps/s)" % (num_vsteps / sum(times), venv.num_envs * num_vsteps / sum(times))
    )
    print("* Average winrate: %.2f%%" % (100 * sum(winrates) / len(winrates)))
    print("* Mean terminal army efficiency: %+.2f%%" % (100 * efficiency_sum / sum(resets)))

    with open("arena.out", "a") as f:
        f.write(
            "-- %s: %.0f%% | %s <> %s | episodes=%d %s\n"
            % (
                datetime.strftime(datetime.now(), "%F %T"),
                (100 * sum(winrates) / len(winrates)),
                os.path.basename(player or ""),
                os.path.basename(opponent or ""),
                sum(resets),
                " ".join(f"{k}={v}" for k, v in dual_venv_kwargs["env_kwargs"].items()),
            )
        )


def parse_kv(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("Expected format key=value")
    key, value = text.split("=", 1)

    try:
        value = int(value)
    except ValueError:
        try:
            value = float(value)
        except ValueError:
            # string
            if value == "True":
                value = True
            elif value == "False":
                value = False
            else:
                pass
    return key, value


def v15_env_kwargs(config):
    train_config = config["train"]
    if "env" in train_config:
        return train_config["env"]["kwargs"]
    return train_config["env_metas"][0]["kwargs"]


def migrate_edge_key_typos(state_dict):
    migrated = {}

    for key, value in state_dict.items():
        new_key = key
        for old, new in OLD_TO_NEW_EDGE_MODULE_NAMES.items():
            new_key = new_key.replace(old, new)

        assert new_key not in migrated, f"Checkpoint migration collision: both old and new keys map to {new_key}"
        migrated[new_key] = value

    return migrated


def load_model(player_cfg, weights):
    # NOTE: `make edge-typos` must be reverted (so VCMI reports correct keys)
    # the `migrate` fn below will allow loading old weights into the fixed model
    # => the arena can work with both old and new models
    w = migrate_edge_key_typos(weights)
    player_env_kwargs = v15_env_kwargs(player_cfg)
    model = PPOModel(
        node_types=VcmiEnv.node_types(),
        edge_types=VcmiEnv.filtered_edge_types(player_env_kwargs["ignored_edges"]),
        config=player_cfg["model"],
        device=DEVICE,
    )

    if any(name.startswith("model.") for name in w):
        # weights are from PPOModel
        model.load_state_dict(w, strict=True)
    else:
        # weights are from GNNModel
        model.model.load_state_dict(w, strict=True)

    model.eval()
    return model



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", metavar="MODEL", default="rng", help="rng | <MODEL>")
    parser.add_argument("--player-cfg", metavar="MODEL", help="path to ppo-gnn json config")
    parser.add_argument("--player-role", metavar="ROLE", default="auto", help="auto | attacker | defender")
    parser.add_argument(
        "--map", metavar="MAPNAME", default="maps/gym/ml-eval.vmap", help="run id to use (incompatible with -f)"
    )
    parser.add_argument(
        "--opponent", metavar="OPPONENT", default="BattleAI", help="StupidAI | BattleAI | VIPBot | HARBot | <MODEL>"
    )  # model may be .onnx or .pt
    parser.add_argument("--rng-role", metavar="ROLE", default="defender", help="attacker | defender")
    parser.add_argument("--num-envs", metavar="INT", type=int, default=10)
    parser.add_argument("--num-vsteps", metavar="INT", type=int, default=1000)
    parser.add_argument("--num-reports", metavar="INT", type=int, default=10)
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    parser.add_argument(
        "--envarg", action="append", type=parse_kv, metavar="KEY=VALUE", help="Env kwarg in key=value format"
    )

    args = parser.parse_args()

    DEVICE = torch.device("cpu")
    if torch.cuda.is_available() and not args.cpu:
        DEVICE = torch.device("cuda")

    mapname = args.map.removeprefix("maps/")
    print(f"-- mapname: {mapname}")
    assert os.path.isfile(f"maps/{mapname}"), args.map

    assert os.path.isfile(args.player), args.player
    if args.player_cfg:
        player_cfgfile = args.player_cfg
    else:
        player_cfgfile = "-".join(args.player.split("-", 2)[:2] + ["config.json"])
    print(f"-- cfgfile: {player_cfgfile}")
    assert os.path.isfile(player_cfgfile), player_cfgfile

    with open(player_cfgfile, "r") as f:
        player_cfg = json.load(f)

    pw = torch.load(args.player, weights_only=True, map_location=DEVICE.type)

    env_kwargs = dict(
        mapname=mapname,
        random_heroes=1,
        random_obstacles=1,
        # random_stack_chance=0,
        random_terrain_chance=100,
        warmachine_chance=0,
        town_chance=0,
    )

    env_kwargs.update(args.envarg or {})
    dual_venv_kwargs = dict(env_kwargs=env_kwargs)

    is_player = False
    is_bot = False

    player_env_kwargs = v15_env_kwargs(player_cfg)
    dual_venv_kwargs["env_kwargs"]["ignored_edges"] = player_env_kwargs["ignored_edges"]

    player_model = load_model(player_cfg, pw)
    is_player = True

    if args.player_role == "auto":
        if is_player:
            player_role = v15_env_kwargs(player_cfg)["role"]
        else:
            player_role = player_cfg["train"]["env"]["kwargs"]["role"]
    else:
        assert args.player_role in ["attacker", "defender"]
        player_role = args.player_role

    print(f"-- Player role: {player_role}")

    env_kwargs["role"] = player_role

    bot_loader = None

    if args.opponent in ["StupidAI", "BattleAI", "VIPBot", "HARBot"]:
        dual_venv_kwargs[f"envs_{args.opponent.lower()}"] = dict(num=args.num_envs, kwargs={})
    elif args.opponent.endswith(".onnx"):
        # opponent=MMAI_ONNX is ultimately mapped to opponent=MMAI_MODEL for VcmiEnv
        # but since we have another "model" here (the torch model)
        # => use MMAI_ONNX to avoid confusion
        dual_venv_kwargs["envs_mmai_onnx"] = dict(num=args.num_envs, kwargs={})
        dual_venv_kwargs["onnx_model"] = args.opponent
    else:
        assert args.opponent.endswith(".pt")

        bot_weights = args.opponent
        bot_cfgfile = "-".join(bot_weights.split("-", 2)[:2] + ["config.json"])

        assert os.path.isfile(bot_weights), bot_weights
        assert os.path.isfile(bot_cfgfile), bot_cfgfile

        with open(bot_cfgfile, "r") as f:
            bot_cfg = json.load(f)

        if player_role == "auto":
            bot_role = bot_cfg["train"]["env"]["kwargs"]["role"]
        else:
            bot_role = "defender" if player_role == "attacker" else "attacker"

        assert bot_role != player_role

        bw = torch.load(bot_weights, weights_only=True, map_location=DEVICE.type)

        is_bot = True
        print("[bot] Using v15 (PPO) model loader")

        bot_loader = ModelLoader(device_type=DEVICE.type, role=bot_role)

        if bot_loader and is_bot != is_player:
            raise Exception(f"can't mix v15 and non-v15 models: is_player={is_player} and is_bot={is_bot}")

        bot_loader.configure(bot_cfgfile if is_bot else bot_cfg)
        bot_loader.load(bot_weights)
        dual_venv_kwargs["envs_model"] = dict(num=args.num_envs, kwargs={})
        dual_venv_kwargs["model_loader"] = bot_loader

    if is_player:
        # use VIPBot or HARBot instead
        assert args.opponent != "MMAI_BATTLEAI", f"DualVecEnv (v15) does not support opponent={args.opponent}"
        kwargs = dict(env_kwargs)
        seed = kwargs.pop("seed", 0)
        if args.opponent in ["StupidAI", "BattleAI", "VIPBot", "HARBot"]:
            env_meta = EnvMeta(type=args.opponent, num=args.num_envs, kwargs=kwargs)
        elif args.opponent.endswith(".onnx"):
            env_meta = EnvMeta(
                type="onnx_model",
                num=args.num_envs,
                kwargs=dict(kwargs, opponent_model=args.opponent),
            )
        else:
            env_meta = EnvMeta(
                type="torch_model",
                num=args.num_envs,
                kwargs=kwargs,
                model_loader=bot_loader,
            )
        venv_kwargs = dict(seed=seed, env_metas=[env_meta])
    else:
        # use MMAI_BATTLEAI instead
        assert args.opponent not in ["VIPBot", "HARBot"], (
            f"DualVecEnv (legacy) does not support opponent={args.opponent}"
        )  # v14 uses MMAI_BATTLEAI instead
        venv_kwargs = dual_venv_kwargs

    print(venv_kwargs)
    venv = DualVecEnv(**venv_kwargs)

    if args.player == "rng":
        player_model.venv = venv

    with torch.inference_mode():
        main(player_model, venv, args.num_vsteps, args.num_reports, args.player, args.opponent, dual_venv_kwargs)
