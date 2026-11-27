"""Python-side types for values exported by the native v16 connector."""

from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

type EdgeKey = tuple[str, str, str]


class AttributeSchema(TypedDict):
    """Native description of one encoded node or edge attribute."""

    name: str
    encoding: str
    size: int
    vmax: NotRequired[int | float | None]


class FeatureSchema(TypedDict):
    """Native feature width and attribute definitions for one graph element."""

    size: int
    attributes: list[AttributeSchema]


class EdgeObservation(TypedDict):
    """Batched features and endpoint indices for one relation."""

    index: NDArray[np.int64]
    attrs: NDArray[np.float32]


class GraphObservation(TypedDict):
    """Raw graph and ordered legal action IDs for a single decision."""

    nodes: dict[str, NDArray[np.float32]]
    edges: dict[EdgeKey, EdgeObservation]
    active_action_ids: NDArray[np.int64]


class NativeDecision(TypedDict):
    """Decision envelope returned by the native battle-session API."""

    id: int
    player: int | None
    perspective: int
    terminal: bool
    observation: GraphObservation
