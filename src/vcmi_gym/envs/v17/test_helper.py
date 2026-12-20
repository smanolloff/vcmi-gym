# =============================================================================
# Copyright 2026 Simeon Manolov <s.manolloff@gmail.com>.  All rights reserved.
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

"""Interactive inspection and action selection for a v17 graph battle."""

from collections.abc import Iterable
from typing import Protocol, cast

from ._types import EdgeKey
from .decode import DecodedNode, dump
from .pyconnector import ACTION_TYPES
from .vcmi_env import Action, BattleInfo, VcmiEnv


class _Hex(DecodedNode, Protocol):
    Y_COORD: int
    X_COORD: int


class TestHelper:
    """Select legal battle actions by type and inspect decoded graph nodes."""

    __test__: bool = False

    def __init__(self, env: VcmiEnv, auto_render: bool = True) -> None:
        self.env: VcmiEnv = env
        self.auto_render: bool = auto_render
        self.battlefield: dict[str, list[DecodedNode]] = {}
        self.term: bool = False
        self.rew: float = 0
        self.info: BattleInfo = {}
        self.reset()

    def render(self) -> None:
        """Print the current battle rendering."""
        print(self.env.render())

    def reset(self) -> None:
        """Start a fresh battle and decode its first observation."""
        _, self.info = self.env.reset()
        self.term, self.rew = False, 0
        self._refresh()

    def _refresh(self) -> None:
        self.battlefield = self.env.decode()
        if self.auto_render:
            self.render()

    def _hex_id(self, y: int, x: int) -> int:
        for i, row in enumerate(self.battlefield["Hex"]):
            node = cast(_Hex, row)
            if (node.Y_COORD + 1, node.X_COORD + 1) == (y, x):
                return i
        raise ValueError(f"No hex at {(y, x)}")

    def _edges(self, key: EdgeKey) -> Iterable[tuple[int, int]]:
        src, dst = cast(list[list[int]], self.env.obs["edges"][key]["index"].tolist())
        return zip(src, dst, strict=True)

    def _play_type(self, kind: str, candidates: set[int] | None = None) -> None:
        obs = self.env.obs
        active = cast(list[int], obs["active_action_ids"].tolist())
        actions = Action.decode_many(obs["nodes"]["Action"][obs["active_action_ids"]])
        matches = [
            action_id
            for action_id, action in zip(active, actions, strict=True)
            if action.ACTION_TYPE == ACTION_TYPES[kind] and (candidates is None or action_id in candidates)
        ]
        assert len(matches) == 1, (kind, matches)
        self.step(matches[0])

    def step(self, action: int) -> None:
        """Play a local action ID and update the decoded battlefield."""
        _, self.rew, terminated, truncated, self.info = self.env.step(action)
        self.term = terminated or truncated
        self._refresh()

    def wait(self) -> None:
        """Play the legal wait action."""
        self._play_type("WAIT")

    def move(self, y: int, x: int) -> None:
        """Move to a one-based battlefield coordinate."""
        hex_id = self._hex_id(y, x)
        self._play_type("MOVE", {action for action, end in self._edges(("Action", "EndsAt", "Hex")) if end == hex_id})

    def shoot(self, y: int, x: int) -> None:
        """Shoot the unit occupying a one-based battlefield coordinate."""
        self._attack("SHOOT", "IsShotBy", y, x)

    def melee(self, y: int, x: int, *, destination: tuple[int, int] | None = None) -> None:
        """Attack a unit, optionally selecting the attacker's destination hex."""
        self._attack("AMOVE", "IsMeleedBy", y, x, destination)

    def amove(self, y: int, x: int, *, destination: tuple[int, int] | None = None) -> None:
        """Play a melee attack with an optional destination hex."""
        self.melee(y, x, destination=destination)

    def _attack(self, kind: str, relation: str, y: int, x: int, destination: tuple[int, int] | None = None) -> None:
        hex_id = self._hex_id(y, x)
        targets = {unit for unit, occupied in self._edges(("Unit", "Occupies", "Hex")) if occupied == hex_id}
        candidates = {action for unit, action in self._edges(("Unit", relation, "Action")) if unit in targets}
        if destination is not None:
            end_id = self._hex_id(*destination)
            candidates &= {action for action, end in self._edges(("Action", "EndsAt", "Hex")) if end == end_id}
        self._play_type(kind, candidates)

    def defend(self) -> None:
        """Defend, or reset if the battle has ended."""
        if self.env.terminated or self.env.truncated:
            self.reset()
        else:
            self.step(self.env.defend_action())

    def random(self) -> None:
        """Play a random legal action, or reset if the battle has ended."""
        action = self.env.random_action()
        if action is None:
            self.reset()
        else:
            self.step(action)

    def dump(self, y: int, x: int) -> None:
        """Print all decoded attributes of one battlefield hex."""
        dump(self.battlefield["Hex"][self._hex_id(y, x)])
