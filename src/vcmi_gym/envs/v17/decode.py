"""Decode graph feature rows using the schema exported by VCMI."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple, Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from ._types import EdgeKey, EdgeObservation, FeatureSchema, GraphObservation


class AttributeSpec(NamedTuple):
    """The encoding and width of one named feature."""

    name: str
    encoding: str
    size: int
    vmax: int | float | None = None

    @property
    def encoded_size(self) -> int:
        """Number of columns used by this attribute."""
        if self.encoding == "CATEGORICAL":
            return self.size
        if self.encoding in {"LINNORM", "RAW"}:
            return 1
        raise ValueError(f"Unknown encoding: {self.encoding}")

    def encode(self, v: int | float) -> list[float]:
        """Encode one value into its feature columns."""
        if self.encoding == "CATEGORICAL":
            out = [0.0] * self.size
            out[int(v)] = 1.0
            return out
        if self.encoding == "LINNORM":
            if self.vmax is None or self.vmax == 0:
                raise ValueError(f"Invalid vmax for LINNORM field {self.name}")
            return [float(v) / self.vmax]
        if self.encoding == "RAW":
            return [float(v)]
        raise ValueError(f"Unknown encoding: {self.encoding}")

    def decode(self, xs: NDArray[np.float32]) -> int | float:
        """Recover the value from its feature columns."""
        if self.encoding == "CATEGORICAL":
            return int(np.argmax(xs))
        if self.encoding == "LINNORM":
            if self.vmax is None:
                raise ValueError(f"Missing vmax for LINNORM field {self.name}")
            return round(float(cast(np.float32, xs[0])) * self.vmax)
        if self.encoding == "RAW":
            value = float(cast(np.float32, xs[0]))
            return int(value) if value.is_integer() else value
        raise ValueError(f"Unknown encoding: {self.encoding}")


def _attribute_specs(schema: FeatureSchema) -> tuple[AttributeSpec, ...]:
    return tuple(
        AttributeSpec(attr["name"], attr["encoding"], attr["size"], attr.get("vmax"))
        for attr in schema["attributes"]
    )


def _decode_values(row: NDArray[np.float32], specs: Sequence[AttributeSpec]) -> Iterable[int | float]:
    offset = 0
    for spec in specs:
        end = offset + spec.encoded_size
        yield spec.decode(row[offset:end])
        offset = end


def _dump_table(rows: Sequence[tuple[str, object]]) -> None:
    width = max(len(name) for name, _ in [("Name", "Value"), *rows])
    print(f"{'Name':<{width}} | Value")
    print(f"{'-' * width}-+------")
    for name, value in rows:
        print(f"{name:<{width}} | {value}")


def _node_label(node: DecodedNode) -> str:
    context = node._edge_context
    assert context is not None, f"{type(node).__name__} was decoded without graph edges"
    return f"{type(node).__name__}[{context[1]}]"


class IncidentEdge(NamedTuple):
    """A directed edge as seen from one of its endpoints."""

    other: DecodedNode
    attrs: NDArray[np.float32]
    source: DecodedNode
    target: DecodedNode
    attribute_specs: tuple[AttributeSpec, ...]

    def dump(self) -> None:
        """Print the endpoints and decoded attributes in two columns."""
        rows: list[tuple[str, object]] = [("Source", _node_label(self.source)), ("Target", _node_label(self.target))]
        rows.extend(
            (spec.name, value)
            for spec, value in zip(self.attribute_specs, _decode_values(self.attrs, self.attribute_specs), strict=True)
        )
        _dump_table(rows)


class _GraphContext(NamedTuple):
    nodes: dict[str, list[DecodedNode]]
    edges: dict[EdgeKey, EdgeObservation]
    edge_types: dict[EdgeKey, FeatureSchema]


class DecodedNode(Protocol):
    """Common interface of the generated named tuples."""

    _edge_context: tuple[_GraphContext, int] | None

    @property
    def _fields(self) -> tuple[str, ...]: ...

    def dump(self) -> None:
        """Print all decoded node attributes in two columns."""
        ...

    def edges(self) -> dict[EdgeKey, list[IncidentEdge]]:
        """Return incident edges from the observation this node was decoded from."""
        ...

    @classmethod
    def decode_one(cls, row: NDArray[np.float32]) -> Self:
        """Decode one graph feature row."""
        ...

    @classmethod
    def decode_many(cls, rows: NDArray[np.float32]) -> list[Self]:
        """Decode all feature rows for a node type."""
        ...

    @classmethod
    def decode(cls, rows: NDArray[np.float32]) -> Self | list[Self]:
        """Decode a row or a matrix of rows."""
        ...


def decode_graph(
    observation: GraphObservation,
    decoders: dict[str, type[DecodedNode]],
    edge_types: dict[EdgeKey, FeatureSchema],
) -> dict[str, list[DecodedNode]]:
    """Decode the nodes and link each to the graph from the same observation."""
    nodes = {name: decoder.decode_many(observation["nodes"][name]) for name, decoder in decoders.items()}
    graph = _GraphContext(nodes, observation["edges"], edge_types)
    for group in nodes.values():
        for node_id, node in enumerate(group):
            node._edge_context = (graph, node_id)
    return nodes


def make_node_namedtuple_class(class_name: str, node_type_dict: FeatureSchema) -> type[DecodedNode]:
    """Construct the named tuple and its decoder from the native schema."""
    specs = _attribute_specs(node_type_dict)
    encoded_size = sum(spec.encoded_size for spec in specs)
    fields = [(spec.name, int | float) for spec in specs]
    base = NamedTuple(class_name, fields)

    def decode_one(cls: type[DecodedNode], row: NDArray[np.float32]) -> DecodedNode:
        row = np.asarray(row)
        if row.ndim != 1 or row.shape[0] != encoded_size:
            raise ValueError(f"Expected row of shape ({encoded_size},), got {row.shape}")
        return cls(*_decode_values(row, specs))

    def decode_many(cls: type[DecodedNode], rows: NDArray[np.float32]) -> list[DecodedNode]:
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != encoded_size:
            raise ValueError(f"Expected rows of shape (N, {encoded_size}), got {rows.shape}")
        return [cls.decode_one(row) for row in cast(Iterable[NDArray[np.float32]], rows)]

    def dump_node(self: DecodedNode) -> None:
        _dump_table([(spec.name, getattr(self, spec.name)) for spec in specs])

    def edges(self: DecodedNode) -> dict[EdgeKey, list[IncidentEdge]]:
        context = self._edge_context
        assert context is not None, f"{class_name} was decoded without graph edges"
        graph, node_id = context
        result: dict[EdgeKey, list[IncidentEdge]] = {}
        for key, edge in graph.edges.items():
            src_type, _, dst_type = key
            if class_name not in (src_type, dst_type):
                continue
            src, dst = edge["index"]
            outgoing = (src == node_id) & (src_type == class_name)
            incoming = (dst == node_id) & (dst_type == class_name)
            indices = np.flatnonzero(outgoing | incoming)
            if not indices.size:
                continue
            edge_specs = _attribute_specs(graph.edge_types[key])
            matches = []
            for i in indices:
                source = graph.nodes[src_type][int(src[i])]
                target = graph.nodes[dst_type][int(dst[i])]
                other = target if outgoing[i] else source
                matches.append(IncidentEdge(other, edge["attrs"][i], source, target, edge_specs))
            result[key] = matches
        return result

    def decode(cls: type[DecodedNode], rows: NDArray[np.float32]) -> DecodedNode | list[DecodedNode]:
        rows = np.asarray(rows)
        return cls.decode_one(rows) if rows.ndim == 1 else cls.decode_many(rows)

    return cast(
        type[DecodedNode],
        type(
            class_name,
            (base,),
            {
                "_edge_context": None,
                "edges": edges,
                "dump": dump_node,
                "__attribute_specs__": specs,
                "__encoded_size__": encoded_size,
                "decode_one": classmethod(decode_one),
                "decode_many": classmethod(decode_many),
                "decode": classmethod(decode),
            },
        ),
    )


def dump(namedtuples: DecodedNode | list[DecodedNode]) -> None:
    """Print decoded feature values in schema order."""
    rows = namedtuples if isinstance(namedtuples, list) else [namedtuples]
    node_fields = [(node, node._fields) for node in rows]  # pyright: ignore[reportPrivateUsage]
    field_width = max((len(field) for _, fields in node_fields for field in fields), default=0)
    for i, (node, fields) in enumerate(node_fields):
        title = f"[{i}] {type(node).__name__}"
        header_width = max(1, field_width - len(title) - 1)
        print(f"{'-' * header_width} {title} |-----")
        for field in fields:
            print(f"{field.ljust(field_width)} | {getattr(node, field)}")
