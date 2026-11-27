"""Gymnasium adapters for legacy actions and irregular graph observations."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, TypedDict, cast, override

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

type DiscreteAction = int | np.int64


class LegacyObservation[Obs](TypedDict):
    """A legacy observation with separate policy inputs and auxiliary data."""

    observation: Obs
    action_mask: NDArray[np.bool_]
    links: object


class LegacyActionSpaceWrapper[Obs](gym.ActionWrapper[Obs, DiscreteAction, DiscreteAction]):
    """Hide retreat (action zero) and shift the remaining actions down by one."""

    def __init__(self, env: gym.Env[Obs, DiscreteAction]) -> None:
        super().__init__(env)
        space = env.action_space
        assert isinstance(space, gym.spaces.Discrete), type(space)
        discrete = cast(gym.spaces.Discrete[np.int64], space)
        self.action_space: gym.spaces.Space[DiscreteAction] = cast(
            gym.spaces.Space[DiscreteAction], gym.spaces.Discrete(n=int(discrete.n) - 1)
        )

    @override
    def action(self, action: DiscreteAction) -> DiscreteAction:
        """Convert a legacy action ID to the wrapped environment's ID."""
        return int(action) + 1

    def action_mask(self) -> NDArray[np.bool_]:
        """Return the wrapped action mask without the retreat entry."""
        mask = cast(Callable[[], NDArray[np.bool_]], self.env.get_wrapper_attr("action_mask"))
        return mask()[1:]


class LegacyObservationSpaceWrapper[Obs, Act](gym.ObservationWrapper[Obs, Act, LegacyObservation[Obs]]):
    """Expose the policy observation and retain its mask and links separately."""

    def __init__(self, env: gym.Env[LegacyObservation[Obs], Act]) -> None:
        super().__init__(env)
        space = env.observation_space
        assert isinstance(space, gym.spaces.Dict), type(space)
        self.observation_space: gym.spaces.Space[Obs] = cast(gym.spaces.Space[Obs], space["observation"])
        self._dict_obs: LegacyObservation[Obs] | None = None

    @override
    def observation(self, observation: LegacyObservation[Obs]) -> Obs:
        """Keep the full observation and return only its policy input."""
        self._dict_obs = observation
        return observation["observation"]

    def action_mask(self) -> NDArray[np.bool_]:
        """Return the legal-action mask from the latest observation."""
        assert self._dict_obs is not None, "Reset the environment before reading its action mask"
        return self._dict_obs["action_mask"]

    def links(self) -> object:
        """Return the auxiliary links from the latest observation."""
        assert self._dict_obs is not None, "Reset the environment before reading its links"
        return self._dict_obs["links"]


class BlankObservationSpaceWrapper[Obs, Act](gym.ObservationWrapper[NDArray[np.float32], Act, Obs]):
    """Give vector environments a fixed-size placeholder for an irregular graph."""

    EMPTY_OBS: ClassVar[NDArray[np.float32]] = np.zeros(1, dtype=np.float32)
    SPACE: ClassVar[gym.spaces.Box] = gym.spaces.Box(low=0, high=0, shape=(1,), dtype=np.float32)

    def __init__(self, env: gym.Env[Obs, Act]) -> None:
        super().__init__(env)
        self.observation_space: gym.spaces.Space[NDArray[np.float32]] = self.SPACE

    @override
    def observation(self, observation: Obs) -> NDArray[np.float32]:
        """Return the fixed-size placeholder instead of the graph."""
        return self.EMPTY_OBS

    def graph_obs(self) -> Obs:
        """Read the environment's current graph, including after a rewind."""
        return cast(Obs, self.env.get_wrapper_attr("obs"))
