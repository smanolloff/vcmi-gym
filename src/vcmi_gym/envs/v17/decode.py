"""Decode graph feature rows using the schema exported by VCMI."""

from collections.abc import Iterable
from typing import NamedTuple, Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from ._types import FeatureSchema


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


class DecodedNode(Protocol):
    """Common interface of the generated named tuples."""

    @property
    def _fields(self) -> tuple[str, ...]: ...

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


def make_node_namedtuple_class(class_name: str, node_type_dict: FeatureSchema) -> type[DecodedNode]:
    """Construct the named tuple and its decoder from the native schema."""
    specs = [
        AttributeSpec(attr["name"], attr["encoding"], attr["size"], attr.get("vmax"))
        for attr in node_type_dict["attributes"]
    ]
    encoded_size = sum(spec.encoded_size for spec in specs)
    fields = [(spec.name, int | float) for spec in specs]
    base = NamedTuple(class_name, fields)

    def decode_one(cls: type[DecodedNode], row: NDArray[np.float32]) -> DecodedNode:
        row = np.asarray(row)
        if row.ndim != 1 or row.shape[0] != encoded_size:
            raise ValueError(f"Expected row of shape ({encoded_size},), got {row.shape}")
        values: list[int | float] = []
        offset = 0
        for spec in specs:
            end = offset + spec.encoded_size
            values.append(spec.decode(row[offset:end]))
            offset = end
        return cls(*values)

    def decode_many(cls: type[DecodedNode], rows: NDArray[np.float32]) -> list[DecodedNode]:
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != encoded_size:
            raise ValueError(f"Expected rows of shape (N, {encoded_size}), got {rows.shape}")
        return [cls.decode_one(row) for row in cast(Iterable[NDArray[np.float32]], rows)]

    def decode(cls: type[DecodedNode], rows: NDArray[np.float32]) -> DecodedNode | list[DecodedNode]:
        rows = np.asarray(rows)
        return cls.decode_one(rows) if rows.ndim == 1 else cls.decode_many(rows)

    return cast(
        type[DecodedNode],
        type(
            class_name,
            (base,),
            {
                "__slots__": (),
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
