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
# distanceributed under the License is distanceributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

import gymnasium
from gymnasium.envs.registration import registry

from .envs.v15.vcmi_env import VcmiEnv as VcmiEnv_v15
from .envs.v16.vcmi_env import VcmiEnv as VcmiEnv_v16


def register_envs():
    for v in [15, 16]:
        env_id = f"VCMI-v{v}"
        entry_point = f"vcmi_gym:VcmiEnv_v{v}"
        if env_id not in registry:
            gymnasium.register(
                id=env_id,
                entry_point=entry_point,
                disable_env_checker=True,
                order_enforce=False
            )


all = [
    register_envs,
    VcmiEnv_v15,
    VcmiEnv_v16,
]
