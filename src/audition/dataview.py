# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Storage-independent data access contract.

Defines logical references to the data of an episode (`DataRef`), the
descriptors and values returned for them, and the `DataView` interface that
format adapters implement. The module has no torch or format dependencies.

Availability describes access, never a quality verdict: ``present`` does not
certify values or evidence. Readers preserve defects in the data and return
values that callers can modify without affecting the view.
"""

from collections.abc import Iterator
import dataclasses
from typing import Any, Literal

from audition import status

DATA_VIEW_API_VERSION = "1.0"
DataKind = Literal[
    "signal",
    "timeline",
    "camera",
    "video",
    "annotations",
    "validity",
    "mapping",
    "metadata",
]
DATA_KINDS = frozenset(
    (
        "signal",
        "timeline",
        "camera",
        "video",
        "annotations",
        "validity",
        "mapping",
        "metadata",
    )
)
Availability = Literal[
    "present", "missing", "unbound", "unsupported", "unreadable"
]


@dataclasses.dataclass(frozen=True)
class DataRef:
    """Logical identity of one data object in an episode.

    Attributes:
        kind: Category of the object; one of `DATA_KINDS`.
        name: Non-empty logical name of the object within its kind.
        path: Keys and non-negative indices that address a value nested in
            dicts and lists inside the named object. It never addresses
            files.
    """

    kind: DataKind
    name: str
    path: tuple[str | int, ...] = ()

    def __post_init__(self) -> None:
        """Validates the field values.

        Raises:
            ValueError: If the kind is unknown, the name is empty or not a
                string, or the path holds anything other than string keys
                and non-negative integer indices.
        """
        if self.kind not in DATA_KINDS:
            raise ValueError(f"Unknown data kind: {self.kind}")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("DataRef.name must be a nonempty logical name")
        if not isinstance(self.path, tuple) or any(
            type(part) not in (str, int) or (type(part) is int and part < 0)
            for part in self.path
        ):
            raise ValueError(
                "DataRef.path must contain string keys or nonnegative indices"
            )


@dataclasses.dataclass(frozen=True)
class DataDescriptor:
    """Access state and declared semantics of one data object.

    Attributes:
        ref: Reference the descriptor answers.
        availability: Whether the object can be read: ``present``,
            ``missing`` (declared or expected but absent), ``unbound`` (no
            unambiguous mapping from the logical name to stored data),
            ``unsupported`` (the adapter has no reader for it) or
            ``unreadable`` (it exists but reading fails).
        shape: Shape of the value, or None when unknown or not an array.
        dtype: Element type name of the value, or None when unknown.
        timeline_id: Timeline the leading axis is sampled on, or None when
            none is declared.
        unit: Declared physical unit, or None.
        coordinate_frame: Declared coordinate frame, or None.
        role: Declared role of the object, for example ``state`` or
            ``control``, or None.
        validity: References to the validity masks that apply to the object.
        reason: Explanation of a non-present availability, or None.
        source: Location the value comes from. It is provenance only;
            consumers must not open this location themselves.
    """

    ref: DataRef
    availability: Availability
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    timeline_id: str | None = None
    unit: str | None = None
    coordinate_frame: str | None = None
    role: str | None = None
    validity: tuple[DataRef, ...] = ()
    reason: str | None = None
    source: str | None = None


@dataclasses.dataclass(frozen=True)
class DataObject:
    """A data object read in full.

    Attributes:
        descriptor: Descriptor of the object at the time it was read.
        value: The value itself. Its type depends on the kind of the object.
    """

    descriptor: DataDescriptor
    value: Any


@dataclasses.dataclass(frozen=True)
class DataChunk:
    """A contiguous part of one data object.

    The indices are half-open positions on the leading axis of this object,
    not on a global frame axis. A scalar has the single chunk [0, 1). Chunking
    does not imply bounded on-disk I/O for every adapter.

    Attributes:
        ref: Reference of the object the chunk belongs to.
        start: Index of the first element in the chunk.
        stop: Index one past the last element in the chunk.
        value: Elements in [start, stop). For a video it is a tuple of decoded
            frames.
    """

    ref: DataRef
    start: int
    stop: int
    value: Any


class DataAccessError(status.InfrastructureError):
    """Structured access failure.

    The error reports why an object could not be accessed. Deciding what that
    means for data quality is the responsibility of the caller.

    Attributes:
        ref: Reference of the object that could not be accessed.
        availability: Access state that caused the failure.
    """

    def __init__(
        self, ref: DataRef, availability: Availability, message: str
    ) -> None:
        super().__init__(message)
        self.ref = ref
        self.availability = availability


class DataView:
    """Interface for reading episode data by logical reference.

    Every method has a default that reports ``unsupported``, so a view that
    implements only part of the interface, or none of it, can still be
    constructed and queried.

    `list_data` is exhaustive for the objects the adapter exposes, including
    static and nested numeric leaves. A supported but empty collection
    returns ``()``. Unknown or unsupported collections must not masquerade as
    empty collections.

    Attributes:
        data_api_version: Version of this interface the view implements.
    """

    data_api_version = DATA_VIEW_API_VERSION

    def data_capabilities(self) -> frozenset[str]:
        """Returns the data kinds the adapter can enumerate and read."""
        return frozenset()

    def list_data(self, kind: DataKind) -> tuple[DataRef, ...]:
        """Lists every object of one kind that the adapter exposes.

        Args:
            kind: Data kind to enumerate.

        Returns:
            The references of the exposed objects; empty when the kind is
            supported but has no objects.

        Raises:
            DataAccessError: If the adapter cannot enumerate the kind. The
                default implementation always raises with availability
                ``unsupported``.
        """
        raise DataAccessError(
            DataRef(kind, "*"),
            "unsupported",
            f"Adapter does not enumerate {kind}",
        )

    def describe_data(self, ref: DataRef) -> DataDescriptor:
        """Describes one object without reading its value.

        Args:
            ref: Reference of the object.

        Returns:
            The descriptor of the object. Access problems are reported
            through its availability instead of an exception. The default
            implementation reports ``unsupported``.
        """
        return DataDescriptor(
            ref, "unsupported", reason="Adapter has no reader for this object"
        )

    def read_data(self, ref: DataRef) -> DataObject:
        """Reads one object in full.

        Args:
            ref: Reference of the object.

        Returns:
            The descriptor and value of the object.

        Raises:
            DataAccessError: If the object is not present or cannot be read.
                The default implementation always raises with availability
                ``unsupported``.
        """
        raise DataAccessError(
            ref, "unsupported", "Adapter has no reader for this object"
        )

    def iter_data(
        self,
        ref: DataRef,
        *,
        chunk_size: int = 1024,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[DataChunk]:
        """Reads one object as consecutive chunks along its leading axis.

        Args:
            ref: Reference of the object.
            chunk_size: Maximum number of elements per chunk.
            start: Index of the first element to read.
            stop: Index one past the last element to read; None reads to the
                end of the object.

        Returns:
            An iterator over the chunks in index order.

        Raises:
            DataAccessError: If the object is not present or cannot be read.
                The default implementation always raises with availability
                ``unsupported``.
        """
        raise DataAccessError(
            ref, "unsupported", "Adapter has no chunk reader for this object"
        )

    def describe_requirements(
        self, refs: tuple[DataRef, ...]
    ) -> tuple[DataDescriptor, ...]:
        """Describes the declared inputs of an operator.

        The access states are returned as they are; they are not turned into
        quality verdicts.

        Args:
            refs: References of the declared inputs.

        Returns:
            One descriptor per reference, in the same order.
        """
        return tuple(self.describe_data(ref) for ref in refs)
