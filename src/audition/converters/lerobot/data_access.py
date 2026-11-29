# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Logical data access for LeRobot episodes.

Exposes the numeric columns, the timestamp column and the metadata tables of
an episode through the storage-independent `audition.dataview` contract, so
that format-agnostic operators can read a LeRobot episode without conversion.
"""

from typing import Any

import numpy as np

from audition import dataview
from audition.formats import native

_NON_NUMERIC_DTYPES = ("video", "image", "string")
_NUMERIC_KINDS = "biufc"


class LerobotDataAccess(native.NativeDataView):
    """Mixin that implements the logical read interface for `LerobotView`.

    The host class provides `columns()`, `features()`, `read_column()`,
    `read_meta()` and `episode_meta()`. Caller-supplied `data_bindings` may
    rename logical objects to columns and declare units and clocks.
    """

    def _binding(self, ref: dataview.DataRef) -> dict[str, Any]:
        """Returns the binding of a logical object to a column."""
        bindings = getattr(self, "data_bindings", {}).get(ref.kind, {})
        bound = bindings.get(ref.name, ref.name)
        return {"column": bound} if isinstance(bound, str) else dict(bound)

    def _refs(self, kind: str) -> tuple[dataview.DataRef, ...]:
        """Lists the logical objects of one kind."""
        names = set(getattr(self, "data_bindings", {}).get(kind, {}))
        if kind == "metadata":
            names.update(("episode", "info", "tasks"))
        elif kind == "timeline":
            if "timestamp" in self.columns():
                names.add("timestamp")
        else:
            features = self.features()
            names.update(
                column
                for column in self.columns()
                if features.get(column, {}).get("dtype")
                not in _NON_NUMERIC_DTYPES
            )
        return tuple(dataview.DataRef(kind, name) for name in sorted(names))

    def _read(self, ref: dataview.DataRef) -> Any:
        """Reads the value of a logical object."""
        if ref.kind == "metadata":
            return self._read_metadata(ref)
        binding = self._binding(ref)
        value = self.read_column(binding["column"])
        if ref.kind == "timeline":
            return self._timeline(ref, binding, value)
        for part in ref.path:
            value = value[(slice(None), part)]
        if np.asarray(value).dtype.kind not in _NUMERIC_KINDS:
            raise dataview.DataAccessError(
                ref, "unreadable", "Column is not numeric"
            )
        return value

    def _read_metadata(self, ref: dataview.DataRef) -> dict[Any, Any]:
        if ref.name == "episode":
            return self.episode_meta() or {}
        if ref.name in ("info", "tasks"):
            return self.read_meta(ref.name)
        raise dataview.DataAccessError(
            ref, "missing", "Metadata role is not present"
        )

    def _timeline(
        self,
        ref: dataview.DataRef,
        binding: dict[str, Any],
        value: np.ndarray,
    ) -> dict[str, Any]:
        """Builds a timeline payload from a timestamp column.

        The LeRobot `timestamp` column counts seconds on a per-episode
        clock. It is not an attested sensor clock, so the payload says so
        unless the binding declares otherwise.
        """
        default_unit = "s" if binding["column"] == "timestamp" else None
        unit = binding.get("unit", default_unit)
        if unit is None:
            raise dataview.DataAccessError(
                ref, "unbound", "Explicit timestamp unit is required"
            )
        if value.ndim != 1:
            raise dataview.DataAccessError(
                ref, "unreadable", "Timestamp column must be one-dimensional"
            )
        return {
            "timeline_id": ref.name,
            "timestamp_ns": value.tolist(),
            "unit": unit,
            "clock_id": binding.get("clock_id", "lerobot_episode"),
            "is_sensor_timestamp": binding.get("is_sensor_timestamp", False),
            "source_index": list(range(len(value))),
        }

    def _semantics(self, ref: dataview.DataRef) -> dict[str, Any]:
        """Returns the declared semantics of a signal."""
        if ref.kind != "signal":
            return {}
        binding = self._binding(ref)
        default_timeline = (
            "timestamp" if "timestamp" in self.columns() else None
        )
        return {
            "timeline_id": binding.get("timeline_id", default_timeline),
            "unit": binding.get("unit"),
            "coordinate_frame": binding.get("coordinate_frame"),
            "role": binding.get("role"),
        }
