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

import json
import time

import torch

from vcmi_gym.envs.v15.vcmi_env import VcmiEnv
from vcmi_gym.rl.v15.dual_vec_env import DualVecEnv, EnvMeta
from vcmi_gym.rl.v15.gnn_model import GNNModel


def main():
    def model_factory():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open("export/pdpspars-202610132318-config.json", "r") as f:
            cfg = json.load(f)
        weights = torch.load("pdpspars-202610132318-model-ppo.pt", weights_only=True, map_location="cpu")
        model = GNNModel(
            node_types=VcmiEnv.node_types(),
            edge_types=VcmiEnv.filtered_edge_types(cfg["train"]["env_metas"][0]["kwargs"]["ignored_edges"]),
            config=cfg["model"],
        ).eval()
        model.to(device)
        model.load_state_dict(weights, strict=True)
        return model

    NUM_ENVS = 10
    env_meta_dict = {
        "type": "BattleAI",
        "num": NUM_ENVS,
        "kwargs": {
            "mapname": "gym/ml-mini.vmap",
            "role": "defender",
        },
    }

    print(env_meta_dict)
    print("")

    venv = DualVecEnv(seed=42, env_metas=[EnvMeta(**env_meta_dict)])

    total_vsteps = 1000

    vsteps = 0
    resets = 0
    tmpvsteps = 0
    tmpresets = 0
    tstart = time.time()
    t0 = time.time()
    update_every = total_vsteps // 100  # 100 updates total (every 1%)
    report_every = 10  # every 10%

    try:
        while vsteps < total_vsteps:
            venv.step(venv.call("random_action"))

            vsteps += 1
            tmpvsteps += 1

            if vsteps % update_every == 0:
                percentage = (vsteps / total_vsteps) * 100
                print("\r%d%%..." % percentage, end="", flush=True)

                if vsteps % (update_every * report_every) == 0:
                    s = time.time() - t0
                    print(
                        " steps/s: %-6.0f vsteps/s: %-6.0f resets/s: %-6.2f"
                        % (tmpvsteps * NUM_ENVS / s, tmpvsteps / s, tmpresets / s)
                    )
                    tmpvsteps = 0
                    tmpresets = 0
                    t0 = time.time()
                    # avoid hiding the percent
                    if percentage < 100:
                        print("\r%d%%..." % percentage, end="", flush=True)

        s = time.time() - tstart
        print("")
        print(
            "Average: steps/s: %-6.0f vsteps/s: %-6.0f resets/s: %-6.2f"
            % (vsteps * NUM_ENVS / s, vsteps / s, resets / s)
        )
        print("")
        print("* Total time: %.2f seconds" % s)
        print("* Total steps: %d" % (vsteps * NUM_ENVS))
        print("* Total vsteps: %d" % vsteps)
        print("* Total resets: %d" % resets)
        print("* Total envs: %d" % NUM_ENVS)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
