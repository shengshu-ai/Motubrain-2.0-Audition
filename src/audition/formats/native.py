# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reusable access mechanics for views that read a source format directly.

`NativeDataView` turns three small hooks into the full logical data interface
of `audition.dataview`: listing, describing, reading and chunked iteration,
with every failure reported as a structured `DataAccessError`. It carries no
quality-check or resampling policy.
"""

from collections.abc import Iterable, Iterator
import copy
from typing import Any

import numpy as np

from audition import dataview

_NUMERIC_DTYPE_KINDS = "biufc"
_INDEXED_TIMELINE_KEYS = ("timestamp_ns", "source_index")


class NativeDataView(dataview.DataView):
    """Base class for logical data access to a source-format episode.

    Subclasses implement `_refs` and `_read`, may override `_semantics`, and
    provide a `uri` attribute that is recorded as the provenance of every
    object.

    Attributes:
        kinds: Data kinds the adapter can read. Requests for any other kind
            are answered with the ``unsupported`` availability.
    """

    kinds = frozenset(("signal", "timeline", "metadata"))

    def data_capabilities(self) -> frozenset[str]:
        """Returns the data kinds this adapter can read."""
        return self.kinds

    def _require_kind(self, ref: dataview.DataRef) -> None:
        """Raises an ``unsupported`` access error for an unreadable kind."""
        if ref.kind not in self.kinds:
            raise dataview.DataAccessError(
                ref, "unsupported", f"No {ref.kind} reader in this adapter"
            )

    def _refs(self, kind: str) -> Iterable[dataview.DataRef]:
        """Lists the logical objects of one kind. Subclasses implement it."""
        raise NotImplementedError

    def _read(self, ref: dataview.DataRef) -> Any:
        """Reads the value of a logical object. Subclasses implement it."""
        raise NotImplementedError

    def _semantics(self, ref: dataview.DataRef) -> dict[str, Any]:
        """Returns extra `DataDescriptor` fields, such as unit or role."""
        return {}

    def list_data(self, kind: str) -> tuple[dataview.DataRef, ...]:
        """Lists every logical object of one kind.

        Args:
            kind: Data kind to enumerate.

        Returns:
            The references of the objects the adapter exposes.

        Raises:
            dataview.DataAccessError: With ``unsupported`` availability if
                the adapter does not read this kind, or ``unreadable`` if
                enumeration fails.
        """
        ref = dataview.DataRef(kind, "*")
        self._require_kind(ref)
        try:
            return tuple(self._refs(kind))
        except dataview.DataAccessError:
            raise
        except Exception as exc:
            raise dataview.DataAccessError(ref, "unreadable", str(exc)) from exc

    def read_data(self, ref: dataview.DataRef) -> dataview.DataObject:
        """Reads one logical object.

        Args:
            ref: Object to read.

        Returns:
            The descriptor and an independent copy of the value. Shape and
            dtype are filled in for numeric values only.

        Raises:
            dataview.DataAccessError: With ``unsupported`` availability for a
                kind the adapter does not read, ``missing`` when the object
                is absent, or ``unreadable`` for any other read failure.
        """
        self._require_kind(ref)
        try:
            value = self._read(ref)
            numeric = isinstance(
                value, (np.ndarray, np.number, int, float, complex, bool)
            )
            descriptor = dataview.DataDescriptor(
                ref,
                "present",
                shape=tuple(np.shape(value)) if numeric else None,
                dtype=str(np.asarray(value).dtype) if numeric else None,
                source=self.uri,
                **self._semantics(ref),
            )
            return dataview.DataObject(descriptor, copy.deepcopy(value))
        except dataview.DataAccessError:
            raise
        except (KeyError, FileNotFoundError) as exc:
            raise dataview.DataAccessError(ref, "missing", str(exc)) from exc
        except Exception as exc:
            raise dataview.DataAccessError(ref, "unreadable", str(exc)) from exc

    def describe_data(self, ref: dataview.DataRef) -> dataview.DataDescriptor:
        """Describes one logical object without raising on access failures.

        Args:
            ref: Object to describe.

        Returns:
            The descriptor of the object. When the object cannot be read, the
            descriptor carries the failed availability and the reason.
        """
        try:
            return self.read_data(ref).descriptor
        except dataview.DataAccessError as exc:
            return dataview.DataDescriptor(
                ref, exc.availability, reason=str(exc)
            )

    def iter_data(
        self,
        ref: dataview.DataRef,
        *,
        chunk_size: int = 1024,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[dataview.DataChunk]:
        """Iterates over a signal or a timeline in chunks.

        Args:
            ref: Object to read. Only signals, validity data and timelines
                have an indexed representation.
            chunk_size: Largest number of leading-axis entries per chunk.
            start: First index to read.
            stop: Index after the last one to read; None reads to the end.

        Yields:
            Chunks with half-open index ranges that hold independent copies
            of the data. A scalar is yielded as the single chunk ``[0, 1)``.

        Raises:
            ValueError: If the arguments are not valid integers or the
                requested range exceeds the object length.
            dataview.DataAccessError: If the object cannot be read or has no
                indexed representation.
        """
        if (
            type(chunk_size) is not int
            or chunk_size <= 0
            or type(start) is not int
            or start < 0
        ):
            raise ValueError(
                "chunk_size must be positive and start nonnegative integers"
            )
        if stop is not None and (type(stop) is not int or stop < start):
            raise ValueError("stop must be an integer >= start")
        value = self.read_data(ref).value
        if ref.kind == "timeline":
            length = len(value["timestamp_ns"])
            if "source_index" in value and len(value["source_index"]) != length:
                raise dataview.DataAccessError(
                    ref, "unreadable", "Timeline indices have different lengths"
                )
        elif ref.kind in ("signal", "validity"):
            value = np.asarray(value)
            if value.dtype.kind not in _NUMERIC_DTYPE_KINDS:
                raise dataview.DataAccessError(
                    ref, "unreadable", "Signal is not a numeric array"
                )
            length = 1 if value.ndim == 0 else len(value)
        else:
            raise dataview.DataAccessError(
                ref, "unsupported", "Object has no indexed chunks"
            )
        end = length if stop is None else stop
        if start > length or end > length:
            raise ValueError("Requested range exceeds object length")
        for low in range(start, end, chunk_size):
            high = min(low + chunk_size, end)
            if ref.kind == "timeline":
                part = {
                    key: copy.deepcopy(
                        item[low:high]
                        if key in _INDEXED_TIMELINE_KEYS
                        else item
                    )
                    for key, item in value.items()
                }
            else:
                part = (value if value.ndim == 0 else value[low:high]).copy()
            yield dataview.DataChunk(ref, low, high, part)
