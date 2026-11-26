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

import numpy as np
import gymnasium as gym
import os
from typing import Optional, NamedTuple

from ..util import log
from .decoder.decoder import Decoder, Battlefield
from .decoder.other import HexAction

from .pyconnector import (
    PyConnector,
    STATE_VALUE_NA,
    STATE_SIZE,
    STATE_SIZE_HEXES,
    STATE_SIZE_GLOBAL,
    STATE_SIZE_ONE_PLAYER,
    N_ACTIONS,
    MAX_ROUNDS,
    HEX_ACT_MAP,
    LINK_TYPES
)

TRACE = os.getenv("VCMIGYM_DEBUG", "0") == "1"


def tracelog(func, maxlen=80):
    if not TRACE:
        return func

    def wrapper(*args, **kwargs):
        this = args[0]
        this.logger.debug("Begin: %s (args=%s, kwargs=%s)" % (func.__name__, args[1:], log.trunc(repr(kwargs), maxlen)))
        result = func(*args, **kwargs)
        this.logger.debug("End: %s (return %s)" % (func.__name__, log.trunc(repr(result), maxlen)))
        return result

    return wrapper


# NOTE:
# Typical episode returns for step_fixed=0, dmg_mult=0, term_mult=0 (no errors):
# (-60, 60)
# * -/+ 60 if dmg_mult=1
# * -/+ 50 if term_mult=1
#
class RewardConfig(NamedTuple):
    err_exclusive: float
    step_fixed: float
    dmg_mult: float
    term_mult: float
    relval_mult: float

    # Progressive rewards is a per-step penalty which increases each round
    # until it reaches a specific value (cap), after which it stops growing.
    #
    # Use https://www.desmos.com/calculator to visualize:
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
    # round 16: -4.9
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
    prog_base: float        # a
    prog_trigger: int       # b
    prog_exponent: float    # c
    prog_limit: int         # d


class RewardValues(NamedTuple):
    step_fixed: float = 0.0
    prog: float = 0.0
    dmg_mult: float = 0.0
    term_mult: float = 0.0
    relval_mult: float = 0.0


class EdgeIndexSpace(gym.spaces.Space):
    def __init__(self, num_nodes):
        super().__init__(shape=None, dtype=np.int64)
        assert num_nodes > 0
        self.max_index = num_nodes - 1

    def sample(self, num_edges=10):
        return np.random.uniform(low=0, high=self.max_index, size=(2, num_edges)).astype(np.int64)


class EdgeAttrsSpace(gym.spaces.Space):
    def __init__(self, attrs_space):
        super().__init__(shape=None, dtype=attrs_space.dtype)
        self.attrs_space = attrs_space

    def sample(self, num_edges=10):
        return np.stack([self.attrs_space.sample() for _ in range(num_edges)])


class VcmiEnv(gym.Env):
    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 30}

    VCMI_LOGLEVELS = ["trace", "debug", "info", "warn", "error"]
    ROLES = ["attacker", "defender"]
    OPPONENTS = ["StupidAI", "BattleAI", "VIPBot", "HARBot", "MMAI_MODEL", "MMAI_RANDOM", "OTHER_ENV"]

    STATE_SIZE = STATE_SIZE
    STATE_SIZE_HEXES = STATE_SIZE_HEXES
    STATE_SIZE_GLOBAL = STATE_SIZE_GLOBAL
    STATE_SIZE_ONE_PLAYER = STATE_SIZE_ONE_PLAYER

    ACTION_SPACE = gym.spaces.Discrete(N_ACTIONS)
    REWARD_SPACE = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(), dtype=np.float32)

    obs_space = gym.spaces.Box(low=STATE_VALUE_NA, high=1, shape=(STATE_SIZE,), dtype=np.float32)
    actmask_space = gym.spaces.Box(low=0, high=1, shape=(N_ACTIONS,), dtype=bool)
    links_space = gym.spaces.Dict({
        k: gym.spaces.Dict({
            "index": EdgeIndexSpace(num_nodes=165),
            "attrs": EdgeAttrsSpace(attrs_space=gym.spaces.Box(low=0, high=2, shape=(1,), dtype=np.float32))
        })
        for k in LINK_TYPES.keys()
    })

    OBSERVATION_SPACE = gym.spaces.Dict({
        "observation": obs_space,
        "action_mask": actmask_space,
        "links": links_space
    })

    ENV_VERSION = 13

    def __init__(
        self,
        mapname: str = "gym/A1.vmap",
        seed: Optional[int] = None,
        render_mode: str = "ansi",
        max_steps: int = 500,
        render_each_step: bool = False,
        vcmi_loglevel_global: str = "error",
        vcmi_loglevel_ai: str = "error",
        vcmi_loglevel_network: str = "error",
        vcmi_loglevel_stats: str = "error",
        vcmienv_loglevel: str = "WARN",
        vcmienv_logtag: str = "VcmiEnv-v13",
        role: str = "attacker",
        opponent: str = "StupidAI",
        opponent_model: Optional[str] = None,
        opponent_allow_mlbot: bool = True,      # only if opponent is MMAI_MODEL or OTHER_ENV (i.e. MMAI_USER)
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
        left_uniform_chance: int = 0,
        right_uniform_chance: int = 0,
        left_whitelist: str = "",
        right_whitelist: str = "",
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
        reward_step_fixed: float = -1,          # reward = value

        # These requires BATTLE_ROUND in obs (to add in future env version)
        # See RewardConfig for more info
        reward_prog_base: float = 0.1,
        reward_prog_trigger: int = 9,
        reward_prog_exponent: float = 2,
        reward_prog_limit: float = 15,

        reward_dmg_mult: float = 1,
        reward_term_mult: float = 1,
        reward_relval_mult: float = 1,

        # If this is a secondary env in a dual-env scenario,
        # the "main" env is to be provided here.
        main_env: Optional["VcmiEnv"] = None
    ):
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

        self.action_space = self.__class__.ACTION_SPACE
        self.observation_space = self.__class__.OBSERVATION_SPACE

        # <params>
        self.render_mode = render_mode
        self.allow_invalid_actions = allow_invalid_actions
        self.max_steps = max_steps
        self.render_each_step = render_each_step
        self.mapname = mapname
        self.role = role
        self.opponent = opponent
        self.opponent_model = opponent_model
        self.allow_retreat = allow_retreat
        # </params>

        # accessed externally for vector env creation
        self.vcmienv_loglevel = vcmienv_loglevel
        self.vcmienv_logtag = vcmienv_logtag

        self.reward_cfg = RewardConfig(
            err_exclusive=float(reward_err_exclusive),
            step_fixed=float(reward_step_fixed),
            prog_base=float(reward_prog_base),
            prog_trigger=float(reward_prog_trigger),
            prog_exponent=float(reward_prog_exponent),
            prog_limit=float(reward_prog_limit),
            dmg_mult=float(reward_dmg_mult),
            term_mult=float(reward_term_mult),
            relval_mult=float(reward_relval_mult),
        )

        self.logger = log.get_logger(vcmienv_logtag, vcmienv_loglevel)
        self.logger.debug("Initializing...")
        self.main_env = main_env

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
        else:
            attacker = opp
            defender = "MMAI_USER"
            attacker_vip = opponent_vip
            defender_vip = vip
            attacker_har = opponent_har
            defender_har = har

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

        self.connector = PyConnector(
            loglevel=vcmienv_loglevel,
            logtag=vcmienv_logtag,
            maxlogs=100,
            user_timeout=user_timeout,
            vcmi_timeout=vcmi_timeout,
            boot_timeout=boot_timeout,
            allow_retreat=allow_retreat,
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
            leftTargetMod=left_target_mod,
            rightTargetMod=right_target_mod,
            leftUniformChance=left_uniform_chance,
            rightUniformChance=right_uniform_chance,
            leftWhitelist=left_whitelist,
            rightWhitelist=right_whitelist,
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

    @tracelog
    def connect(self):
        assert self.opponent == "OTHER_ENV"
        self.connector.connect_as(self.role)
        self.reset()  # needed to init vars

    @tracelog
    def step(self, action, fallback=False):
        # print(".", end="", flush=True)
        if (self.terminated or self.truncated) and action != -1:
            raise Exception("Reset needed")

        # Prevent VCMI exceptions (mid-battle retreats are not handled)
        if action == 0 and not self.allow_retreat:
            if self.allow_invalid_actions:
                self.logger.warn("Attempted a retreat action (action=%d), but retreat is not allowed" % action)
                defend = self.defend_action()
                self.logger.warn("Falling to defend action=%d)" % defend)
                return self.step(defend, fallback=True)
            else:
                self.logger.error("Attempted a retreat action (action=%d), but retreat is not allowed" % action)

        res = self.connector.step(action)

        # if action in [-1, 0]:
        #     self._reset_vars(res)

        if res.errcode > 0:
            if self.allow_invalid_actions:
                self.logger.warn("Attempted an invalid action (action=%d, errcode=%d)" % (action, res.errcode))
                assert not fallback, "action=%d is a fallback action, but is also invalid (errcode=%d)" % (action, res.errcode)
                defend = self.defend_action()
                print(self.render())
                self.logger.warn("Falling back to defend action=%d" % defend)
                return self.step(defend, fallback=True)
            else:
                self.logger.error("Attempted an invalid action (action=%d, errcode=%d)" % (action, res.errcode))
                print(self.render())
                raise Exception("Invalid action given: %s" % action)

        bf = Decoder.decode(res.state, only_global=True)
        term = bf.global_stats.BATTLE_WINNER.v is not None
        trunc = False
        rewvals = VcmiEnv.calc_reward(res.errcode, term, trunc, bf, self.bf, self.reward_cfg)
        rew = sum(rewvals)
        res.mask[0] = False  # prevent retreats for now
        obs = self.__class__.build_obs(res)

        self._update_vars_after_step(action, obs, res, rew, term, trunc, bf, rewvals)
        self._maybe_render()

        info = self.__class__.build_info(self.side, res, term, trunc, bf, self.steps_this_episode, self.rewvals_total)

        return obs, rew, term, trunc, info

    @tracelog
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        result = self.connector.reset()
        bf = Decoder.decode(result.state, only_global=True)
        result.mask[0] = False  # prevent retreats for now
        obs = self.__class__.build_obs(result)

        self._reset_vars(result, obs, bf)
        if self.render_each_step:
            print(self.render())

        info = {"side": self.side, "round": 0}
        return obs, info

    @tracelog
    def render(self):
        if self.render_mode == "ansi":
            return (
                "%s\n"
                "Step:          %-5s\n"
                "Reward:        %-5s (total: %s)\n"
                "Net value (%%): %-5s (total: %s)"
            ) % (
                self.connector.render(),
                self.steps_this_episode,
                round(self.reward, 2),
                round(self.reward_total, 2),
                self.bf.enemy_stats.VALUE_LOST_NOW_REL.v - self.bf.my_stats.VALUE_LOST_NOW_REL.v,
                self.bf.enemy_stats.VALUE_LOST_ACC_REL0.v - self.bf.my_stats.VALUE_LOST_ACC_REL0.v
            )
        elif self.render_mode == "rgb_array":
            gym.logger.warn("Rendering RGB arrays is not implemented")
        elif self.render_mode is None:
            gym.logger.warn("Cannot render with no render mode set")

    @tracelog
    def close(self):
        self.logger.info("Closing env...")

        self.connector.shutdown()
        self.logger.info("Env closed")
        for handler in self.logger.handlers:
            self.logger.removeHandler(handler)
            handler.close()

    @staticmethod
    def action_text(action, obs=None, bf=None):
        if action == -1:
            return ""

        if bf is None:
            bf = VcmiEnv.decode_obs(obs)

        res = "Action %d: " % action
        if action < 2:
            res += "Wait" if action else "Retreat"
        else:
            hex = bf.get_hex((action - 2) // len(HEX_ACT_MAP))

            act = list(HEX_ACT_MAP)[(action - 2) % len(HEX_ACT_MAP)]

            if hex.stack and hex.stack.QUEUE.v[0] == 1 and act == "MOVE" and not hex.IS_REAR.v:
                act = "Defend"

            res += "%s (y=%s x=%s)" % (act, hex.Y_COORD.v, hex.X_COORD.v)
        return res

    def render_transitions(self, add_regular_render=True):
        def prepare(obs, action, reward):
            import re
            bf = Decoder.decode(obs)
            ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
            rewtxt = "" if reward is None else "Reward: %s" % round(reward, 2)
            render = {}
            render["bf_lines"] = bf.render_battlefield()[0][:-1]
            render["bf_len"] = [len(l) for l in render["bf_lines"]]
            render["bf_printlen"] = [len(ansi_escape.sub('', l)) for l in render["bf_lines"]]
            render["bf_maxlen"] = max(render["bf_len"])
            render["bf_maxprintlen"] = max(render["bf_printlen"])
            render["bf_lines"].insert(0, rewtxt.ljust(render["bf_maxprintlen"]))
            render["bf_printlen"].insert(0, len(render["bf_lines"][0]))
            render["bf_lines"] = [l + " "*(render["bf_maxprintlen"] - pl) for l, pl in zip(render["bf_lines"], render["bf_printlen"])]
            render["bf_lines"].append(VcmiEnv.action_text(action, bf=bf).rjust(render["bf_maxprintlen"]))
            return render["bf_lines"]

        trans = self.obs["transitions"]
        bfields = [prepare(s, a, None) for s, a, r in zip(trans["observations"][:1], trans["actions"][:1], trans["rewards"][:1])]
        bfields += [prepare(s, a, r) for s, a, r in zip(trans["observations"][1:], trans["actions"][1:], trans["rewards"][1:])]

        # for i in range(len(bfields)):
        print("")
        print("\n".join([(" → ".join(rowlines)) for rowlines in zip(*bfields)]))
        print("")

        if add_regular_render:
            print(self.render())

    def __del__(self):
        self.close()

    def decode(self):
        return self.__class__.decode_obs(self.result.state)

    def defend_action(self, bf=None):
        if bf is None:
            bf = Decoder.decode(self.obs["transitions"]["observations"][-1])

        ahex = None
        for hex in [h for row in bf.hexes for h in row]:
            if hex.stack and hex.stack.QUEUE.v[0] == 1 and not hex.IS_REAR.v:
                ahex = hex
                break

        if not ahex:
            raise Exception("Could not find active hex")

        return hex.action(HexAction.MOVE)

    def random_action(self):
        if self.terminated or self.truncated:
            return None
        actions = np.where(self.obs["action_mask"][2:])[0]
        act_remainders = actions % 14
        grouped_actions = []
        for r in range(14):
            inds = actions[act_remainders == r]
            if len(inds):
                grouped_actions.append(inds + 2)

        if self.obs["action_mask"][1]:  # WAIT
            grouped_actions.append([1])

        # Choose a group (MOVE, AMOVE_TL, AMOVE_TR, ... etc)
        chosen_group = np.random.choice(range(len(grouped_actions)))

        # Choose an action from the group
        chosen_action = np.random.choice(grouped_actions[chosen_group])

        return chosen_action

    @staticmethod
    def build_obs(pyresult):
        return {
            "observation": pyresult.state,
            "action_mask": pyresult.mask,
            "links": dict(pyresult.links_dict),
        }

    @staticmethod
    def decode_obs(state):
        return Decoder.decode(state)

    #
    # private
    #

    def _update_vars_after_step(self, action, obs, res, rew, term, trunc, bf, rewvals):
        self.last_action = action
        self.steps_this_episode += 1
        self.obs = obs
        self.result = res
        self.reward = rew
        self.reward_total += rew
        self.rewvals = rewvals
        self.rewvals_total = RewardValues(*map(sum, zip(self.rewvals_total, rewvals)))  # element-wise sum
        self.terminated = term
        self.truncated = trunc
        self.bf = bf

    def _reset_vars(self, res, obs, bf):
        self.side = bf.global_stats.BATTLE_SIDE

        self.last_action = None
        self.steps_this_episode = 0
        self.obs = obs
        self.result = res
        self.reward = 0
        self.reward_total = 0
        self.rewvals = RewardValues()
        self.rewvals_total = RewardValues()
        self.reward_clip_abs_total = 0
        self.reward_clip_abs_max = 0
        self.terminated = False
        self.truncated = False
        self.bf = bf

    def _maybe_render(self):
        if self.render_each_step:
            self.render()

    #
    # NOTE:
    # info is read only after env termination
    # One-time values will be lost, put only only cumulatives/totals/etc.
    #
    @staticmethod
    def build_info(side, res, term, trunc, bf, steps_this_episode, rewvals_total):
        # Performance optimization
        if not (term or trunc):
            return dict(
                side=side,
                round=0,
                step=steps_this_episode
            )

        return dict(
            side=side,
            round=0,
            step=steps_this_episode,

            net_value=bf.enemy_stats.VALUE_LOST_ACC_REL0.v - bf.my_stats.VALUE_LOST_ACC_REL0.v,
            is_success=bf.is_battle_won or False,  # can be None if truncated
            reward_step_fixed=rewvals_total.step_fixed,
            reward_prog=rewvals_total.prog,
            reward_dmg_mult=rewvals_total.dmg_mult,
            reward_term_mult=rewvals_total.term_mult,
            reward_relval_mult=rewvals_total.relval_mult,
        )

    @staticmethod
    def calc_reward(errcode, term, trunc, bf: Battlefield, bf_old: Battlefield, cfg: RewardConfig):
        if errcode > 0:
            return cfg.err_exclusive

        if trunc:
            # Trunc is bad: means model runs away forever
            # => punish as if entire army was lost
            my_dmg_received = bf.my_stats.ARMY_HP_NOW_REL.v
            my_value_lost = bf.my_stats.ARMY_VALUE_NOW_REL.v
            my_value_lost_acc = bf.my_stats.ARMY_VALUE_NOW_REL0.v
        else:
            my_dmg_received = bf.my_stats.DMG_RECEIVED_NOW_REL.v
            my_value_lost = bf.my_stats.VALUE_LOST_NOW_REL.v
            my_value_lost_acc = bf.my_stats.VALUE_LOST_ACC_REL0.v

        net_dmg = bf.enemy_stats.DMG_RECEIVED_NOW_REL.v - my_dmg_received
        net_value = bf.enemy_stats.VALUE_LOST_NOW_REL.v - my_value_lost
        net_value_acc = bf.enemy_stats.VALUE_LOST_ACC_REL0.v - my_value_lost_acc

        # See note in RewardConfig
        a = cfg.prog_base
        b = cfg.prog_trigger
        c = cfg.prog_exponent
        d = cfg.prog_limit
        x = 0  # BATTLE_ROUND not available in v13
        prog = -min(a*(max(b, int(x)) - b)**c, d)

        done = term or trunc

        return RewardValues(
            step_fixed=cfg.step_fixed,
            prog=prog,
            dmg_mult=net_dmg * cfg.dmg_mult,
            term_mult=done * net_value_acc * cfg.term_mult,
            relval_mult=net_value * cfg.relval_mult,
        )
