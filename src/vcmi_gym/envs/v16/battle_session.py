from collections.abc import Mapping
from typing import NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ._types import GraphObservation, NativeDecision
from .pyconnector import COMBAT_RESULTS, PyConnector
from .vcmi_env import BattleCheckpoint, Global, VcmiEnv


class ExternalController(Protocol):
    """Save and restore policy memory and RNG for repeatable trial branches."""

    def checkpoint(self) -> object:
        """Save the controller state before trying a move."""
        ...

    def restore(self, checkpoint: object) -> None:
        """Restore controller state after a trial move."""
        ...


class BattleDecision(NamedTuple):
    """A published decision and the graph visible from its perspective."""

    id: int
    player: int | None
    perspective: int
    terminal: bool
    observation: GraphObservation


class SearchCheckpoint(NamedTuple):
    """Native battle state and external controllers saved for one search."""

    session: object
    engine: object
    controllers: tuple[tuple[int, object], ...]


class BattleSession:
    """One coordinator for all decisions in a headless v16 battle."""

    def __init__(self, *, controllers: Mapping[int, ExternalController] | None = None, **env_kwargs: object) -> None:
        self._controllers: dict[int, ExternalController] = dict(controllers or {})
        assert self._controllers.keys() <= {0, 1}, self._controllers.keys()
        self._env: VcmiEnv = VcmiEnv(opponent="OTHER_ENV", **env_kwargs)  # pyright: ignore[reportArgumentType]
        self._connector: PyConnector = self._env.connector
        self._search: object | None = None
        self._root: SearchCheckpoint | None = None
        self._decision: BattleDecision | None = None
        self._publish(self._connector.connect_battle())

    @property
    def decision(self) -> BattleDecision:
        """Return the currently published decision."""
        assert self._decision is not None, "No synchronized decision; restore a checkpoint or reset"
        return self._decision

    def _publish(self, decision: NativeDecision) -> BattleDecision:
        observation = self._env.filter_obs(decision["observation"])
        self._decision = BattleDecision(
            decision["id"], decision["player"], decision["perspective"], decision["terminal"], observation
        )
        return self._decision

    def step(self, decision_id: int, action: int) -> BattleDecision:
        """Play an action and return the next actual decision or a terminal observation."""
        assert self._decision is not None, "No synchronized decision; restore a checkpoint or reset"
        return self._publish(self._connector.step_battle(decision_id, action))

    def checkpoint(self) -> SearchCheckpoint:
        """Save the battle and each external controller at the current decision."""
        decision = self.decision
        assert not decision.terminal, "Cannot checkpoint a terminal decision"
        saved = tuple((player, controller.checkpoint()) for player, controller in self._controllers.items())
        engine = self._connector.checkpoint_battle(decision.id)
        if self._search is None:
            self._search = object()
            self._root = SearchCheckpoint(self._search, engine, saved)
            return self._root
        return SearchCheckpoint(self._search, engine, saved)

    def _restore_controllers(self, checkpoint: SearchCheckpoint) -> None:
        self._decision = None
        for player, saved in checkpoint.controllers:
            self._controllers[player].restore(saved)

    def _rewind(self, checkpoint: SearchCheckpoint, *, finish: bool) -> BattleDecision:
        assert self._search is not None and checkpoint.session is self._search, (
            "Checkpoint is not from the active search"
        )
        self._restore_controllers(checkpoint)
        decision = self._connector.restore_battle(checkpoint.engine, finish=finish)
        if finish:
            self._search = self._root = None
        return self._publish(decision)

    def restore(self, checkpoint: SearchCheckpoint) -> BattleDecision:
        """Restore both controllers and the battle before exposing another decision."""
        return self._rewind(checkpoint, finish=False)

    def end_search(self, root: SearchCheckpoint) -> BattleDecision:
        """Rewind and end the search. Submit the selected action separately."""
        return self._rewind(root, finish=True)

    def reset(self) -> BattleDecision:
        """Discard an active search and start a fresh battle."""
        if self._root is not None:
            self._restore_controllers(self._root)
        decision = self._connector.reset_battle()
        self._search = self._root = None
        return self._publish(decision)

    def render(self) -> str:
        """Return the current battle as ANSI text without consuming the decision."""
        return self._connector.render_battle(self.decision.id)

    def close(self) -> None:
        """Close the session's environment and native connector."""
        self._env.close()


class FixedOpponentSession:
    """Expose a search decision after VCMI has played the native opponent's replies."""

    def __init__(self, **env_kwargs: object) -> None:
        self._env: VcmiEnv = VcmiEnv(**env_kwargs)  # pyright: ignore[reportArgumentType]
        self._decision_id: int = 0
        self.decision: BattleDecision = self._publish(self._env.obs)

    def _publish(self, obs: GraphObservation) -> BattleDecision:
        fields = Global.decode_one(cast(NDArray[np.float32], obs["nodes"]["Global"][0]))
        terminal = fields.BATTLE_WINNER != COMBAT_RESULTS["NONE"]
        side = self._env.side
        self._decision_id += 1
        self.decision = BattleDecision(self._decision_id, None if terminal else side, side, terminal, obs)
        return self.decision

    def step(self, decision_id: int, action: int) -> BattleDecision:
        """Play one candidate decision and let the opponent respond natively."""
        assert decision_id == self.decision.id, (decision_id, self.decision.id)
        obs, _, _, _, _ = self._env.step(action)
        return self._publish(obs)

    def checkpoint(self) -> BattleCheckpoint:
        """Save the battle and the native opponent controller."""
        return self._env.checkpoint()

    def restore(self, checkpoint: BattleCheckpoint) -> BattleDecision:
        """Rewind and publish the saved candidate decision."""
        return self._publish(self._env.restore(checkpoint))

    def end_search(self, checkpoint: BattleCheckpoint) -> BattleDecision:
        """Restore the root and return to real play."""
        return self._publish(self._env.end_search(checkpoint))

    def reset(self) -> BattleDecision:
        """Start the next battle using the same native opponent."""
        obs, _ = self._env.reset()
        return self._publish(obs)
