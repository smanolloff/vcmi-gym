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

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Sequence
from logging import Logger
from typing import ClassVar, NamedTuple, Protocol, cast, override

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ..util import log
from ._types import EdgeKey, FeatureSchema, GraphObservation
from .decode import DecodedNode, make_node_namedtuple_class
from .pyconnector import ACTION_TYPES, COMBAT_RESULTS, EDGE_TYPES, MAX_ROUNDS, NODE_TYPES, PyConnector, tracelog


class _GlobalNode(DecodedNode, Protocol):
    BATTLE_WINNER: int
    BATTLE_ROUND: int


class _PlayerNode(DecodedNode, Protocol):
    BATTLE_SIDE: int
    IS_ACTIVE: int
    ARMY_VALUE_NOW_REL0: int
    ARMY_VALUE_NOW_REL: int
    ARMY_HP_NOW_REL: int
    VALUE_LOST_NOW_REL: int
    DMG_RECEIVED_NOW_REL: int


class _ActionNode(DecodedNode, Protocol):
    ACTION_TYPE: int


Global = cast(type[_GlobalNode], make_node_namedtuple_class("Global", NODE_TYPES["Global"]))
Player = cast(type[_PlayerNode], make_node_namedtuple_class("Player", NODE_TYPES["Player"]))
Unit = make_node_namedtuple_class("Unit", NODE_TYPES["Unit"])
Hex = make_node_namedtuple_class("Hex", NODE_TYPES["Hex"])
Action = cast(type[_ActionNode], make_node_namedtuple_class("Action", NODE_TYPES["Action"]))

_NODE_DECODERS: dict[str, type[DecodedNode]] = {
    "Global": Global,
    "Player": Player,
    "Unit": Unit,
    "Hex": Hex,
    "Action": Action,
}
type BattleInfo = dict[str, int | float | bool]


# NOTE:
# Typical episode returns for step_fixed=0, dmg_mult=0, term_mult=0 (no errors):
# (-60, 60)
# * -/+ 60 if dmg_mult=1
# * -/+ 50 if term_mult=1
#
class RewardConfig(NamedTuple):
    """Weights and round-penalty parameters for battle rewards."""

    err_exclusive: float
    step_fixed: float
    term_fixed: float
    dmg_mult: float
    term_mult: float
    relval_mult: float

    powermod_attacks: float
    powermod_scale: float
    powermod_cap: float

    # Progressive rewards is a per-step penalty which increases each round
    # until it reaches a specific value (cap), after which it stops growing.
    #
    # Visualize on https://www.desmos.com/calculator
    #
    #       Equation:
    #           \min\left(a\left(\max\left(\operatorname{floor}\left(x\right),b\right)-b\right)^{c},d\right)
    #
    #       Then add sliders for a, b & c
    #       NOTE: Actual rewards use the negative value of this result
    #
    # For example, with {a=0.1 b=9 c=2 d=15}, reward is:
    #
    # round <=9: 0
    # round 10: -0.1
    # round 11: -0.4
    # round 12: -0.9
    # round 13: -1.6
    # round 14: -2.5
    # round 15: -3.6
    # round 17: -4.9
    # round 17: -6.4
    # round 18: -8.1
    # round 19: -10.0
    # round 20: -12.1
    # round 21: -14.4
    # round >=22: -15
    # ...
    #
    # Cap=15 above is suitable in conjunction with reward_term_mult=0.01
    # (i.e. even if net_value_lost=500‰, net_dmg_received=500‰ + some acc value)
    #   totals to 1500‰ * reward_term_mult = 15
    # => cap our prog to 15 as well
    prog_base: float  # a
    prog_trigger: float  # b
    prog_exponent: float  # c
    prog_limit: float  # d


class RewardValues(NamedTuple):
    """Per-step reward contributions, also used for episode totals."""

    step_fixed: float = 0.0
    prog: float = 0.0
    dmg_mult: float = 0.0
    term_mult: float = 0.0
    relval_mult: float = 0.0


class EdgeIndexSpace(gym.spaces.Space[NDArray[np.int64]]):
    """Variable-length source and target index arrays."""

    def __init__(self, num_nodes: int) -> None:
        super().__init__(shape=None, dtype=np.int64)
        assert num_nodes > 0, num_nodes
        self.max_index: int = num_nodes - 1

    @override
    def sample(self, mask: None = None, probability: None = None, *, num_edges: int = 10) -> NDArray[np.int64]:
        """Sample test edge endpoints without a mask."""
        assert mask is None and probability is None
        return np.random.uniform(low=0, high=self.max_index, size=(2, num_edges)).astype(np.int64)


# class EdgeAttrsSpace(gym.spaces.Space):
#     def __init__(self, attrs_space):
#         super().__init__(shape=None, dtype=attrs_space.dtype)
#         self.attrs_space = attrs_space

#     def sample(self, num_edges=10):
#         return np.stack([self.attrs_space.sample() for _ in range(num_edges)])


class AttrsSpace(gym.spaces.Space[NDArray[np.float32]]):
    """Variable-length rows drawn from a fixed-width feature space."""

    def __init__(self, attrs_space: gym.spaces.Box) -> None:
        super().__init__(shape=None, dtype=attrs_space.dtype)
        self.attrs_space: gym.spaces.Box = attrs_space

    @override
    def sample(self, mask: None = None, probability: None = None, *, num_edges: int = 10) -> NDArray[np.float32]:
        """Sample feature rows without a mask."""
        assert mask is None and probability is None
        return cast(NDArray[np.float32], np.stack([self.attrs_space.sample() for _ in range(num_edges)]))


class BattleCheckpoint(NamedTuple):
    """Native rewind token together with the Python-side episode counters."""

    engine: object
    episode: dict[str, object]


class VcmiEnv(gym.Env[GraphObservation, int | np.int64]):
    """Run one side of a VCMI battle with graph observations."""

    metadata: dict[str, object] = {"render_modes": ["ansi", "rgb_array"], "render_fps": 30}  # noqa: RUF012

    VCMI_LOGLEVELS: ClassVar[tuple[str, ...]] = ("trace", "debug", "info", "warn", "error")
    ROLES: ClassVar[tuple[str, ...]] = ("attacker", "defender")
    OPPONENTS: ClassVar[tuple[str, ...]] = (
        "StupidAI",
        "BattleAI",
        "VIPBot",
        "HARBot",
        "MMAI_MODEL",
        "MMAI_RANDOM",
        "OTHER_ENV",
    )

    # Number of actions in v17 varies per observation => use large enough number
    ACTION_SPACE: ClassVar[gym.spaces.Discrete[np.int64]] = gym.spaces.Discrete(9999)
    ENV_VERSION: ClassVar[int] = 17

    Global: ClassVar[type[_GlobalNode]] = Global
    Player: ClassVar[type[_PlayerNode]] = Player
    Unit: ClassVar[type[DecodedNode]] = Unit
    Hex: ClassVar[type[DecodedNode]] = Hex
    Action: ClassVar[type[_ActionNode]] = Action

    @staticmethod
    def node_types() -> dict[str, FeatureSchema]:
        """Return the node feature schema for the native connector."""
        return NODE_TYPES

    @staticmethod
    def filtered_edge_types(ignored_edges: Sequence[Sequence[str]]) -> dict[EdgeKey, FeatureSchema]:
        """Return the edge schema after excluding configured relations."""
        ignored_keys = {tuple(key) for key in ignored_edges}
        assert ignored_keys <= EDGE_TYPES.keys(), ignored_keys - EDGE_TYPES.keys()
        return {key: value for key, value in EDGE_TYPES.items() if key not in ignored_keys}

    @staticmethod
    def filtered_observation_space(ignored_edges: Sequence[Sequence[str]]) -> gym.spaces.Dict:
        """Describe node and edge feature spaces for the selected graph schema."""
        return gym.spaces.Dict(
            {
                "nodes": gym.spaces.Dict(
                    {
                        name: AttrsSpace(
                            attrs_space=gym.spaces.Box(low=-1, high=1, shape=(typeinfo["size"],), dtype=np.float32)
                        )
                        for name, typeinfo in VcmiEnv.node_types().items()
                    }
                ),
                "edges": gym.spaces.Dict(
                    {  # pyright: ignore[reportArgumentType] - Gymnasium accepts tuple keys at runtime.
                        name: gym.spaces.Dict(
                            {
                                "index": EdgeIndexSpace(num_nodes=5),
                                "attrs": AttrsSpace(
                                    attrs_space=gym.spaces.Box(
                                        low=-1, high=1, shape=(typeinfo["size"],), dtype=np.float32
                                    )
                                ),
                            }
                        )
                        for name, typeinfo in VcmiEnv.filtered_edge_types(ignored_edges).items()
                    }
                ),
            }
        )

    def __init__(
        self,
        mapname: str = "gym/ml-mini.vmap",
        seed: int | None = None,
        render_mode: str = "ansi",
        max_steps: int = 500,
        render_each_step: bool = False,
        vcmi_loglevel_global: str = "error",
        vcmi_loglevel_ai: str = "error",
        vcmi_loglevel_network: str = "error",
        vcmi_loglevel_stats: str = "error",
        vcmienv_loglevel: str = "WARN",
        vcmienv_logtag: str = "VcmiEnv-v17",
        role: str = "attacker",
        opponent: str = "StupidAI",
        opponent_model: str | None = None,
        vcmi_stats_mode: str = "disabled",
        vcmi_stats_storage: str = "-",
        vcmi_stats_persist_freq: int = 100,
        allow_invalid_actions: bool = False,
        user_timeout: int = 0,
        vcmi_timeout: int = 0,
        boot_timeout: int = 0,
        random_heroes: int = 0,
        random_obstacles: int = 0,
        town_chance: int = 0,
        warmachine_chance: int = 0,
        random_terrain_chance: int = 0,
        use_creature_spells: bool = False,
        mirror_armies: bool = False,
        random_armies: bool = False,
        random_army_value_min: int = 5000,
        random_army_value_max: int = 5_000_000,
        random_army_target_var: int = 30,
        target_mod: float = 1.0,
        opponent_target_mod: float = 1.0,
        uniform_chance: int = 0,
        opponent_uniform_chance: int = 0,
        whitelist: str = "",
        opponent_whitelist: str = "",
        tight_formation_chance: int = 0,
        creature_bank_chance: int = 0,
        battlefield_pattern: str = "",
        mana_min: int = 0,
        mana_max: int = 0,
        random_primary_skills: int = 0,
        swap_sides: int = 0,
        allow_retreat: bool = False,
        reward_err_exclusive: float = -10,
        # Applied on every step:
        reward_step_fixed: float = -1,  # reward = value
        reward_term_fixed: float = 1,
        # These require BATTLE_ROUND in obs (to add in future env version)
        # See RewardConfig for more info
        reward_prog_base: float = 0.1,
        reward_prog_trigger: int = 9,
        reward_prog_exponent: float = 2,
        reward_prog_limit: float = 15,
        reward_dmg_mult: float = 1,
        reward_term_mult: float = 1,
        reward_relval_mult: float = 1,
        reward_powermod_attacks: float = 4.552823,
        reward_powermod_scale: float = 1.0,
        reward_powermod_cap: float = 50,
        ignored_edges: Sequence[Sequence[str]] = (),
        # If this is a secondary env in a dual-env scenario,
        # the "main" env is to be provided here.
        main_env: VcmiEnv | None = None,
    ) -> None:
        """
        In a dual-env setup, env.connect() must be called manually for each env after init.

        Example:
            def env1_loop(env0, cond):
                env1 = VcmiEnv(opponent="OTHER_ENV", other_env=env0)
                env1.connect()
                # env1 can now be used as a regular env
                env1.reset()
                obs, rew, term, trunc, info = env1.step(env1.random_action())
                # ...

            def main():
                env0 = VcmiEnv(opponent="OTHER_ENV")
                env1_thread = Thread(target=env1_loop, args=(env0, cond), daemon=True)
                env1_thread.start()
                env0.connect()
                # env0 can now be used as a regular env
                env0.reset()
                obs, rew, term, trunc, info = env0.step(env0.random_action())
                # ...
        """
        assert vcmi_loglevel_global in self.__class__.VCMI_LOGLEVELS, vcmi_loglevel_global
        assert vcmi_loglevel_ai in self.__class__.VCMI_LOGLEVELS, vcmi_loglevel_ai
        assert role in self.__class__.ROLES, role
        assert opponent in self.__class__.OPPONENTS, f"{opponent} in {self.__class__.OPPONENTS}"

        self.action_space: gym.spaces.Space[int | np.int64] = cast(
            gym.spaces.Space[int | np.int64], VcmiEnv.ACTION_SPACE
        )
        space = VcmiEnv.filtered_observation_space(ignored_edges)
        self.observation_space: gym.spaces.Space[GraphObservation] = cast(
            gym.spaces.Space[GraphObservation], cast(object, space)
        )
        self._obs: GraphObservation | None = None
        self.last_action: int | None = None
        self.steps_this_episode: int = 0
        self.reward: float = 0.0
        self.reward_total: float = 0.0
        self.rewvals: RewardValues = RewardValues()
        self.rewvals_total: RewardValues = RewardValues()
        self.reward_clip_abs_total: float = 0.0
        self.reward_clip_abs_max: float = 0.0
        self.reward_powermod_start: float = 0.0
        self.terminated: bool = False
        self.truncated: bool = False
        self.gnode_start: _GlobalNode | None = None
        self.pnodes_start: list[_PlayerNode] = []
        self.side: int = 0 if role == "attacker" else 1

        # <params>
        self.render_mode: str | None = render_mode
        self.allow_invalid_actions: bool = allow_invalid_actions
        self.max_steps: int = max_steps
        self.render_each_step: bool = render_each_step
        self.mapname: str = mapname
        self.role: str = role
        self.opponent: str = opponent
        self.opponent_model: str | None = opponent_model
        self.allow_retreat: bool = allow_retreat
        self.ignored_edges: set[tuple[str, ...]] = {tuple(key) for key in ignored_edges}
        # </params>

        # accessed externally for vector env creation
        self.vcmienv_loglevel: str = vcmienv_loglevel
        self.vcmienv_logtag: str = vcmienv_logtag

        self.reward_cfg: RewardConfig = RewardConfig(
            err_exclusive=float(reward_err_exclusive),
            step_fixed=float(reward_step_fixed),
            term_fixed=float(reward_term_fixed),
            prog_base=float(reward_prog_base),
            prog_trigger=float(reward_prog_trigger),
            prog_exponent=float(reward_prog_exponent),
            prog_limit=float(reward_prog_limit),
            dmg_mult=float(reward_dmg_mult),
            term_mult=float(reward_term_mult),
            relval_mult=float(reward_relval_mult),
            powermod_attacks=float(reward_powermod_attacks),
            powermod_scale=float(reward_powermod_scale),
            powermod_cap=float(reward_powermod_cap),
        )

        self.logger: Logger = log.get_logger(vcmienv_logtag, vcmienv_loglevel)
        self.logger.debug("Initializing...")
        self.main_env: VcmiEnv | None = main_env

        # VIP and HAR are automatic based on the opponent
        # For player, they are always False (no need to make configurable atm)
        vip = False  # if needed, expose VIP option for p
        har = False
        opponent_vip = opponent == "VIPBot"
        opponent_har = opponent == "HARBot"

        if opponent == "OTHER_ENV":
            opp = "MMAI_USER"
        else:
            opp = opponent

        if role == "attacker":
            attacker = "MMAI_USER"
            defender = opp
            attacker_vip = vip
            defender_vip = opponent_vip
            attacker_har = har
            defender_har = opponent_har
            attacker_uniform_chance = uniform_chance
            attacker_whitelist = whitelist
            defender_uniform_chance = opponent_uniform_chance
            defender_whitelist = opponent_whitelist
            attacker_target_mod = target_mod
            defender_target_mod = opponent_target_mod
        else:
            attacker = opp
            defender = "MMAI_USER"
            attacker_vip = opponent_vip
            defender_vip = vip
            attacker_har = opponent_har
            defender_har = har
            attacker_uniform_chance = opponent_uniform_chance
            attacker_whitelist = opponent_whitelist
            defender_uniform_chance = uniform_chance
            defender_whitelist = whitelist
            attacker_target_mod = opponent_target_mod
            defender_target_mod = target_mod

        if attacker == "MMAI_MODEL":
            attacker_model = opponent_model
            defender_model = ""
        elif defender == "MMAI_MODEL":
            attacker_model = ""
            defender_model = opponent_model
        else:
            attacker_model = ""
            defender_model = ""

        if main_env is not None:
            self.opponent = "OTHER_ENV"
            self.role = "defender" if main_env.role == "attacker" else "attacker"

        self.connector: PyConnector = PyConnector(
            loglevel=vcmienv_loglevel,
            logtag=vcmienv_logtag,
            maxlogs=100,
            user_timeout=user_timeout,
            vcmi_timeout=vcmi_timeout,
            boot_timeout=boot_timeout,
        )

        self.connector.start(
            main_connector=main_env.connector if main_env else None,
            mapname=mapname,
            seed=(seed or 0),
            randomHeroes=random_heroes,
            randomObstacles=random_obstacles,
            townChance=town_chance,
            warmachineChance=warmachine_chance,
            useCreatureSpells=use_creature_spells,
            mirrorArmies=mirror_armies,
            randomArmies=random_armies,
            randomArmyValueMin=random_army_value_min,
            randomArmyValueMax=random_army_value_max,
            randomArmyTargetVar=random_army_target_var,
            leftTargetMod=attacker_target_mod,
            rightTargetMod=defender_target_mod,
            leftUniformChance=attacker_uniform_chance,
            rightUniformChance=defender_uniform_chance,
            leftWhitelist=attacker_whitelist,
            rightWhitelist=defender_whitelist,
            tightFormationChance=tight_formation_chance,
            creatureBankChance=creature_bank_chance,
            randomTerrainChance=random_terrain_chance,
            leftVip=attacker_vip,
            rightVip=defender_vip,
            leftHar=attacker_har,
            rightHar=defender_har,
            battlefieldPattern=battlefield_pattern,
            manaMin=mana_min,
            manaMax=mana_max,
            randomPrimarySkills=random_primary_skills,
            swapSides=swap_sides,
            loglevelGlobal=vcmi_loglevel_global,
            loglevelAI=vcmi_loglevel_ai,
            loglevelNetwork=vcmi_loglevel_network,
            loglevelStats=vcmi_loglevel_stats,
            red=attacker,
            blue=defender,
            redModel=attacker_model,
            blueModel=defender_model,
            statsMode=vcmi_stats_mode,
            statsStorage=vcmi_stats_storage,
            statsPersistFreq=vcmi_stats_persist_freq,
        )

        if opponent == "OTHER_ENV":
            self.logger.info("Dual-env setup detected -- will NOT connect automatically.")
        else:
            self.connector.connect_as(role)
            self.reset()  # needed to init vars

    @property
    def obs(self) -> GraphObservation:
        """Return the current observation after connecting and resetting."""
        assert self._obs is not None, "No player observation before reset"
        return self._obs

    @tracelog
    def connect(self) -> None:
        """Connect and reset this side of a dual environment."""
        assert self.opponent == "OTHER_ENV"
        self.connector.connect_as(self.role)
        self.reset()  # needed to init vars

    @override
    @tracelog
    def step(self, action: int | np.int64) -> tuple[GraphObservation, float, bool, bool, BattleInfo]:
        """Apply a local action and compute the next observation and reward."""
        if (self.terminated or self.truncated) and action != -1:
            raise Exception("Reset needed")

        local_action = int(action)
        obs = self.filter_obs(self.connector.step(local_action))
        gnode = Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0]))
        term = gnode.BATTLE_WINNER != COMBAT_RESULTS["NONE"]
        trunc = gnode.BATTLE_ROUND >= MAX_ROUNDS  # vcmi should have retreated
        rewvals = VcmiEnv.calc_reward(term, trunc, obs, self.pnodes_start, self.reward_powermod_start, self.reward_cfg)
        rew = sum(rewvals)

        self._update_vars_after_step(local_action, obs, rew, term, trunc, rewvals)
        self._maybe_render()

        info = self.__class__.build_info(
            obs, term, trunc, self.side, self.pnodes_start, self.steps_this_episode, self.rewvals_total
        )

        return obs, rew, term, trunc, info

    def checkpoint(self) -> BattleCheckpoint:
        """Save the current decision and start a search session if none is active."""
        engine = self.connector.checkpoint()
        fields = (
            "last_action",
            "steps_this_episode",
            "reward",
            "reward_total",
            "rewvals",
            "rewvals_total",
            "reward_clip_abs_total",
            "reward_clip_abs_max",
            "terminated",
            "truncated",
        )
        return BattleCheckpoint(engine, {field: cast(object, getattr(self, field)) for field in fields})

    def restore(self, checkpoint: BattleCheckpoint, *, finish: bool = False) -> GraphObservation:
        """Rewind to a saved decision. With finish=True, resume normal finalization."""
        obs = self.filter_obs(self.connector.restore(checkpoint.engine, finish=finish))
        for field, value in checkpoint.episode.items():
            setattr(self, field, value)
        self._obs = obs
        return obs

    def end_search(self, root: BattleCheckpoint) -> GraphObservation:
        """Rewind to the root and end the search session without playing an action."""
        return self.restore(root, finish=True)

    def finish_rollout(self, root: BattleCheckpoint) -> GraphObservation:
        """Restore the root decision at the end of a rollout."""
        return self.end_search(root)

    @override
    @tracelog
    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[GraphObservation, BattleInfo]:
        """Reset episode counters and return the first filtered decision."""
        super().reset(seed=seed, options=options)

        obs = self.filter_obs(self.connector.reset())

        self._reset_vars(obs)
        if self.render_each_step:
            print(self.render())

        info: BattleInfo = {
            "side": self.side,
            "round": Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0])).BATTLE_ROUND,
        }

        return obs, info

    @override
    @tracelog
    def render(self) -> str | None:
        """Render the current battle and episode counters as text."""
        if self.render_mode == "ansi":
            return (
                "%s\nStep:          %-5s\nReward:        %-5s (total: %s)\n"
                # "Net value (%%): %-5s (total: %s)"
            ) % (
                self.connector.render(),
                self.steps_this_episode,
                round(self.reward, 2),
                round(self.reward_total, 2),
                # self.bf.enemy_stats.VALUE_LOST_NOW_REL.v - self.bf.my_stats.VALUE_LOST_NOW_REL.v,
                # self.bf.enemy_stats.VALUE_LOST_ACC_REL0.v - self.bf.my_stats.VALUE_LOST_ACC_REL0.v
            )
        elif self.render_mode == "rgb_array":
            warnings.warn("Rendering RGB arrays is not implemented", stacklevel=2)
        elif self.render_mode is None:
            warnings.warn("Cannot render with no render mode set", stacklevel=2)
        return None

    @override
    @tracelog
    def close(self) -> None:
        """Close the connector and release the environment's math.log handlers."""
        self.logger.info("Closing env...")

        self.connector.shutdown()
        self.logger.info("Env closed")
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()

    # @staticmethod
    # def action_text(action, obs=None, bf=None):
    #     if action == -1:
    #         return ""

    #     if bf is None:
    #         bf = VcmiEnv.decode_obs(obs)

    #     res = "Action %d: " % action
    #     if action < 2:
    #         res += "Wait" if action else "Retreat"
    #     else:
    #         hex = bf.get_hex((action - 2) // len(HEX_ACT_MAP))

    #         act = list(HEX_ACT_MAP)[(action - 2) % len(HEX_ACT_MAP)]

    #         if hex.stack and hex.stack.QUEUE.v[0] == 1 and act == "MOVE" and not hex.IS_REAR.v:
    #             act = "Defend"

    #         res += "%s (y=%s x=%s)" % (act, hex.Y_COORD.v, hex.X_COORD.v)
    #     return res

    def __del__(self) -> None:
        if hasattr(self, "connector"):
            self.close()

    def filter_obs(self, obs: GraphObservation) -> GraphObservation:
        """Remove ignored relations without modifying the connector's observation."""
        return {**obs, "edges": {key: edge for key, edge in obs["edges"].items() if key not in self.ignored_edges}}

    def decode(self) -> dict[str, list[DecodedNode]]:
        """Decode every node in the current observation."""
        return self.__class__.decode_obs(self.obs)

    def defend_action(self) -> int:
        """Return the local ID of the current legal defend action."""
        active_ids = self.obs["active_action_ids"]
        active_actions = Action.decode_many(self.obs["nodes"]["Action"][active_ids])
        return next(
            action_id
            for action_id, action in zip(cast(list[int], active_ids.tolist()), active_actions, strict=True)
            if action.ACTION_TYPE == ACTION_TYPES["DEFEND"]
        )

    np.set_printoptions(linewidth=10_000)

    def random_action(self) -> int | None:
        """Sample a legal local action unless the episode has ended."""
        if self.terminated or self.truncated:
            return None

        ids = self.obs["active_action_ids"]
        return ids.item(random.randrange(ids.size))

    @staticmethod
    def decode_obs(state: GraphObservation) -> dict[str, list[DecodedNode]]:
        """Decode node arrays using the schema exported for this connector."""
        return {name: decoder.decode_many(state["nodes"][name]) for name, decoder in _NODE_DECODERS.items()}

    #
    # private
    #

    def _update_vars_after_step(
        self, action: int, obs: GraphObservation, rew: float, term: bool, trunc: bool, rewvals: RewardValues
    ) -> None:
        self.last_action = action
        self.steps_this_episode += 1
        self._obs = obs
        self.reward = rew
        self.reward_total += rew
        self.rewvals = rewvals
        self.rewvals_total = RewardValues(
            *(old + new for old, new in zip(self.rewvals_total, rewvals, strict=True))
        )  # element-wise sum
        self.terminated = term
        self.truncated = trunc

    def _reset_vars(self, obs: GraphObservation) -> None:
        gnode = Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0]))
        pnodes = Player.decode_many(obs["nodes"]["Player"])

        assert pnodes[0].BATTLE_SIDE == 0, "player node are not ordered by battle side"

        self.gnode_start = gnode
        self.pnodes_start = pnodes
        self.side = int(pnodes[1].IS_ACTIVE)
        self.last_action = None
        self.steps_this_episode = 0
        self._obs = obs
        self.reward = 0
        self.reward_total = 0
        self.rewvals = RewardValues()
        self.rewvals_total = RewardValues()
        self.reward_clip_abs_total = 0
        self.reward_clip_abs_max = 0
        self.reward_powermod_start = VcmiEnv.calc_reward_powermod(self.pnodes_start, self.reward_cfg)
        self.terminated = False
        self.truncated = False

    def _maybe_render(self) -> None:
        if self.render_each_step:
            self.render()

    #
    # NOTE:
    # info is read only after env termination
    # One-time values will be lost, put only only cumulatives/totals/etc.
    #
    @staticmethod
    def build_info(
        obs: GraphObservation,
        term: bool,
        trunc: bool,
        side: int,
        pnodes_start: Sequence[_PlayerNode],
        steps_this_episode: int,
        rewvals_total: RewardValues,
    ) -> BattleInfo:
        """Report step metadata and final episode statistics when the battle ends."""
        gnode = Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0]))

        # Performance optimization
        if not (term or trunc):
            return {"side": side, "round": gnode.BATTLE_ROUND, "step": steps_this_episode}

        pnodes = Player.decode_many(obs["nodes"]["Player"])

        if pnodes[0].IS_ACTIVE:
            me, enemy = pnodes
            me0, enemy0 = pnodes_start
        else:
            enemy, me = pnodes
            enemy0, me0 = pnodes_start

        my_rel0_diff = me0.ARMY_VALUE_NOW_REL0 - me.ARMY_VALUE_NOW_REL0
        enemy_rel0_diff = enemy0.ARMY_VALUE_NOW_REL0 - enemy.ARMY_VALUE_NOW_REL0
        efficiency = enemy_rel0_diff - my_rel0_diff

        return {
            "side": side,
            "round": gnode.BATTLE_ROUND,
            "step": steps_this_episode,
            "net_value": efficiency,
            "is_success": gnode.BATTLE_WINNER == side,
            "reward_step_fixed": rewvals_total.step_fixed,
            "reward_prog": rewvals_total.prog,
            "reward_dmg_mult": rewvals_total.dmg_mult,
            "reward_term_mult": rewvals_total.term_mult,
            "reward_relval_mult": rewvals_total.relval_mult,
        }

    @staticmethod
    def calc_power_ratio(a: int, b: int) -> float:
        """
        Calculate the relative combat strength of two armies `a` and `b`.

        Unlike a simple army value ratio, the power ratio measures the
        expected combat outcome in terms of casualties sustained by the
        winning army.

        The calculation assumes that both armies consist of the same
        representative unit type and fight continuously and simultaneously.
        Each army's damage output is proportional to its remaining strength.

        Under this model (Lanchester's square law), the surviving strength
        of the winning army is:

            survivors = sqrt(winner**2 - loser**2)

        The power ratio is defined as the winning army's initial strength
        divided by its casualties, inverted when army B wins.

        The model is scale-independent and symmetric:

            calc_power_ratio(a, b) == 1 / calc_power_ratio(b, a)

        It ignores discrete attacks, first-attacker advantage, retaliation,
        individual creature statistics and special abilities.

        Args:
            a: Positive initial strength of army A.
            b: Positive initial strength of army B.

        Returns:
            > 1.0: A wins. A's initial strength divided by its casualties.
            < 1.0: B wins. B's casualties divided by its initial strength.
            = 1.0: Equal armies, resulting in mutual destruction.

        Examples:
            | A    | B    | Survivors | Value ratio | Power ratio |
            | ---- | ---- | --------- | ----------- | ----------- |
            | 1000 | 500  | (A) 866   | 2.0         | 7.46        |
            | 500  | 1000 | (B) 866   | 0.5         | 0.13        |
            | 1000 | 800  | (A) 600   | 1.25        | 2.5         |
            | 1000 | 1000 |           | 1.0         | 1.0         |
            | 1000 | 100  | (A) 995   | 10.0        | 199.5       |
        """
        assert a > 0 and b > 0, (a, b)
        r = min(a, b) / max(a, b)
        loss_frac = r**2 / (1 + math.sqrt(1 - r**2))
        return 1 / loss_frac if a >= b else loss_frac

    @staticmethod
    def calc_reward_powermod(
        pnodes_start: Sequence[_PlayerNode],
        reward_cfg: RewardConfig,
    ) -> float:
        """
        Return the multiplier applied to enemy losses above or below the predicted baseline.

        For starting army values `a` (own) and `b` (enemy), the base
        modifier is `(a / b) / calc_power_ratio(a, b)`. This is the ratio
        of the predicted own-to-enemy casualties.
        The base modifier is then scaled and capped.

        Examples with `powermod_scale=1` and `powermod_cap=4`:

            | A value | B value | Power ratio | reward_mod | Note   |
            | ------- | ------- | ----------- | ---------- | ------ |
            |    1000 |     500 |      7.4641 | 0.2679     |        |
            |     500 |    1000 |      0.1340 | 3.7321     |        |
            |    1000 |     800 |      2.5000 | 0.5000     |        |
            |    1000 |    1000 |      1.0000 | 1.0000     |        |
            |    1000 |     100 |    199.4987 | 0.2500     | capped |
        """
        scale = reward_cfg.powermod_scale
        cap = reward_cfg.powermod_cap

        assert scale > 0, scale
        assert cap > 1, cap

        if pnodes_start[0].IS_ACTIVE:
            a, b = pnodes_start[0].ARMY_VALUE_NOW_REL0, pnodes_start[1].ARMY_VALUE_NOW_REL0
        else:
            a, b = pnodes_start[1].ARMY_VALUE_NOW_REL0, pnodes_start[0].ARMY_VALUE_NOW_REL0

        ratio = VcmiEnv.calc_power_ratio(a, b)
        base_mod = (a / b) / ratio
        scaled = math.pow(base_mod, scale)
        capped = min(cap, max(1 / cap, scaled))

        return capped

    @staticmethod
    def calc_reward(
        term: bool,
        trunc: bool,
        obs: GraphObservation,
        pnodes_start: Sequence[_PlayerNode],
        powermod_start: float,
        cfg: RewardConfig
    ) -> RewardValues:
        """Evaluate reward components for the acting player's latest transition."""
        gnode = Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0]))
        pnodes = Player.decode_many(obs["nodes"]["Player"])

        if pnodes[0].IS_ACTIVE:
            me, enemy = pnodes
            me0, enemy0 = pnodes_start
        else:
            enemy, me = pnodes
            enemy0, me0 = pnodes_start

        my_dmg_received = me.DMG_RECEIVED_NOW_REL
        my_value_lost = me.VALUE_LOST_NOW_REL
        if trunc:
            # Trunc is bad: means model runs away forever
            # => punish as if entire army was lost
            my_dmg_received += me.ARMY_HP_NOW_REL
            my_value_lost += me.ARMY_VALUE_NOW_REL

        net_dmg = enemy.DMG_RECEIVED_NOW_REL - my_dmg_received
        net_value = enemy.VALUE_LOST_NOW_REL - my_value_lost

        # See note in RewardConfig
        a = cfg.prog_base
        b = cfg.prog_trigger
        c = cfg.prog_exponent
        d = cfg.prog_limit
        x = gnode.BATTLE_ROUND
        prog = -min(a * math.pow(max(0, x - b), c), d)

        term_reward = 0.0
        if term or trunc:
            if (gnode.BATTLE_WINNER == 0 and me == pnodes[0]) or (gnode.BATTLE_WINNER == 1 and me == pnodes[1]):
                term_fixed = cfg.term_fixed
            else:
                term_fixed = -cfg.term_fixed

            my_start = me0.ARMY_VALUE_NOW_REL0
            enemy_start = enemy0.ARMY_VALUE_NOW_REL0
            ratio = VcmiEnv.calc_power_ratio(my_start, enemy_start)
            # The loser is wiped out; the ratio encodes the winner's loss fraction.
            expected_my_loss = my_start / max(1.0, ratio)
            expected_enemy_loss = enemy_start * min(1.0, ratio)

            my_loss = my_start if trunc else my_start - me.ARMY_VALUE_NOW_REL0
            enemy_loss = enemy_start - enemy.ARMY_VALUE_NOW_REL0
            efficiency = powermod_start * (enemy_loss - expected_enemy_loss) - (my_loss - expected_my_loss)
            term_reward = term_fixed + cfg.term_mult * efficiency

        return RewardValues(
            step_fixed=cfg.step_fixed,
            prog=prog,
            dmg_mult=net_dmg * cfg.dmg_mult,
            term_mult=term_reward,
            relval_mult=net_value * cfg.relval_mult,
        )
