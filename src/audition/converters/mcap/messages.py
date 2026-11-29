# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Schema-independent helpers for decoded MCAP messages.

Decoded Protobuf, ROS 2 and JSON messages have different Python types. The
helpers here turn any of them into plain dicts, lists and scalars, and then
locate the numeric content of a message without knowing its schema.
"""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import numbers
import re
from typing import Any

import numpy as np

from audition.formats import signal_kinds

_NUMERIC_KINDS = "biufc"
_TIME_KEYS = frozenset({"timestamp", "header", "stamp"})
_VECTOR_KEYS = ("x", "y", "z")
_QUATERNION_KEYS = ("x", "y", "z", "w")
_MAX_NAMED_VECTOR = 16
_MAX_LIST_ITEMS = 64
_NANOSECONDS = 1_000_000_000
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclasses.dataclass(frozen=True)
class NumericLeaf:
    """A numeric value found inside a message.

    Attributes:
        path: Keys and list indices that lead to the value.
        value: The value as a float array (scalars have shape `()`).
        names: Component names when the value came from a mapping.
        kind: Structural kind: `pose`, `quaternion` or `other`.
    """

    path: tuple[str | int, ...]
    value: np.ndarray
    names: tuple[str, ...] | None = None
    kind: str = signal_kinds.OTHER


def to_plain(value: Any) -> Any:
    """Converts a decoded message into dicts, lists and scalars.

    Args:
        value: A decoded Protobuf message, ROS 2 message, JSON value or any
            nested part of one.

    Returns:
        The same content built from `dict`, `list`, numbers, strings and
        `bytes`. Byte payloads are returned unchanged.
    """
    if value is None or isinstance(
        value, (str, bytes, bytearray, numbers.Number, np.ndarray)
    ):
        return value
    if isinstance(value, Mapping):
        return {key: to_plain(item) for key, item in value.items()}
    if hasattr(value, "DESCRIPTOR"):
        return {
            field.name: to_plain(getattr(value, field.name))
            for field in value.DESCRIPTOR.fields
        }
    if hasattr(value, "__slots__"):
        return {
            name.lstrip("_"): to_plain(getattr(value, name))
            for name in value.__slots__
        }
    if isinstance(value, Sequence) or hasattr(value, "__iter__"):
        return [to_plain(item) for item in value]
    return {
        key.lstrip("_"): to_plain(item) for key, item in vars(value).items()
    }


def header_stamp_ns(message: Mapping[str, Any]) -> int | None:
    """Returns the sensor timestamp carried in a message, if any.

    Foxglove schemas carry a top-level `timestamp` with `seconds` and
    `nanos`; ROS 2 messages carry `header.stamp` with `sec` and `nanosec`.

    Args:
        message: A message converted with `to_plain`.

    Returns:
        The timestamp in nanoseconds, or None when the message has none.
    """
    stamp = message.get("timestamp")
    if not isinstance(stamp, Mapping):
        header = message.get("header")
        stamp = header.get("stamp") if isinstance(header, Mapping) else None
    if not isinstance(stamp, Mapping):
        return None
    seconds = stamp.get("seconds", stamp.get("sec"))
    nanos = stamp.get("nanos", stamp.get("nanosec"))
    if seconds is None or nanos is None:
        return None
    return int(seconds) * _NANOSECONDS + int(nanos)


def frame_id(message: Mapping[str, Any]) -> str | None:
    """Returns the coordinate frame a message declares, if any."""
    value = message.get("frame_id")
    if not value:
        header = message.get("header")
        value = header.get("frame_id") if isinstance(header, Mapping) else None
    return str(value) if value else None


def safe_name(text: str) -> str:
    """Makes a string usable as a file stem."""
    return _UNSAFE.sub("_", text).strip("_") or "unnamed"


def stream_name(topic: str) -> str:
    """Derives a stream name from a topic by dropping the leading slash."""
    return topic.strip("/") or "root"


def timeline_id(stream: str) -> str:
    """Derives a timeline id, usable as a file stem, from a stream name."""
    return safe_name(stream.replace("/", "."))


def numeric_leaves(
    value: Any, path: tuple[str | int, ...] = ()
) -> Iterator[NumericLeaf]:
    """Finds the numeric content of a plain message.

    Timestamp and header fields are skipped. A mapping of `position` and
    `orientation` becomes one 7-component pose
    `[x, y, z, qx, qy, qz, qw]`; a mapping with exactly `x`, `y`, `z`, `w`
    becomes a quaternion; any other mapping of scalars becomes one vector
    with named components.

    Args:
        value: A message, or part of one, converted with `to_plain`.
        path: Path of `value` inside the message.

    Yields:
        One leaf per numeric scalar, array or recognized structure.
    """
    if isinstance(value, numbers.Number):
        yield NumericLeaf(path, np.asarray(value, dtype=np.float64))
    elif isinstance(value, np.ndarray):
        if value.size and value.dtype.kind in _NUMERIC_KINDS:
            yield NumericLeaf(path, value.astype(np.float64))
    elif isinstance(value, Mapping):
        yield from _mapping_leaves(value, path)
    elif isinstance(value, list):
        yield from _list_leaves(value, path)


def _is_scalar(value: Any) -> bool:
    return isinstance(value, numbers.Number)


def _vector(mapping: Mapping[str, Any], keys: Sequence[str]) -> list[float]:
    return [float(mapping[key]) for key in keys]


def _has_keys(value: Any, keys: Sequence[str]) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == set(keys)
        and all(_is_scalar(value[key]) for key in keys)
    )


def _mapping_leaves(
    mapping: Mapping[str, Any], path: tuple[str | int, ...]
) -> Iterator[NumericLeaf]:
    position = mapping.get("position")
    orientation = mapping.get("orientation")
    if (
        set(mapping) == {"position", "orientation"}
        and _has_keys(position, _VECTOR_KEYS)
        and _has_keys(orientation, _QUATERNION_KEYS)
    ):
        values = _vector(position, _VECTOR_KEYS) + _vector(
            orientation, _QUATERNION_KEYS
        )
        yield NumericLeaf(
            path,
            np.asarray(values, dtype=np.float64),
            names=("x", "y", "z", "qx", "qy", "qz", "qw"),
            kind=signal_kinds.POSE,
        )
        return
    if _has_keys(mapping, _QUATERNION_KEYS):
        yield NumericLeaf(
            path,
            np.asarray(_vector(mapping, _QUATERNION_KEYS), dtype=np.float64),
            names=("qx", "qy", "qz", "qw"),
            kind=signal_kinds.QUATERNION,
        )
        return
    keys = [key for key in mapping if key not in _TIME_KEYS]
    if (
        keys
        and len(keys) <= _MAX_NAMED_VECTOR
        and all(_is_scalar(mapping[key]) for key in keys)
        and len(keys) > 1
    ):
        yield NumericLeaf(
            path,
            np.asarray(_vector(mapping, keys), dtype=np.float64),
            names=tuple(keys),
        )
        return
    for key in keys:
        yield from numeric_leaves(mapping[key], (*path, key))


def _list_leaves(
    items: list[Any], path: tuple[str | int, ...]
) -> Iterator[NumericLeaf]:
    if not items:
        # An empty repeated field carries no evidence of a numeric signal.
        return
    try:
        array = np.asarray(items)
    except ValueError:
        array = None
    if array is not None and array.dtype.kind in _NUMERIC_KINDS:
        yield NumericLeaf(path, array.astype(np.float64))
        return
    for index, item in enumerate(items[:_MAX_LIST_ITEMS]):
        yield from numeric_leaves(item, (*path, index))
