# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Native MCAP data access without resampling or MBDF conversion."""

from collections.abc import Mapping, Sequence
import json
import numbers

import numpy as np

from audition import dataview
from audition.converters.mcap import decode
from audition.formats import native


def _plain(value):
    if (
        isinstance(value, (str, bytes, bytearray, numbers.Number, np.ndarray))
        or value is None
    ):
        return value
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if hasattr(value, "DESCRIPTOR"):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in value.DESCRIPTOR.fields
        }
    if hasattr(value, "__slots__"):
        return {name: _plain(getattr(value, name)) for name in value.__slots__}
    if isinstance(value, Sequence) or hasattr(value, "__iter__"):
        return [_plain(item) for item in value]
    return {key.lstrip("_"): _plain(item) for key, item in vars(value).items()}


def _numeric_paths(value, path=()):
    if isinstance(value, numbers.Number):
        yield path
    elif isinstance(value, (list, np.ndarray)):
        if (isinstance(value, list) and not value) or (
            isinstance(value, np.ndarray) and value.size == 0
        ):
            # An untyped empty repeated field is not numeric evidence.
            return
        try:
            if np.asarray(value).dtype.kind in "biufc":
                yield path
                return
        except ValueError:
            pass
        for index, item in enumerate(value):
            yield from _numeric_paths(item, (*path, index))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _numeric_paths(item, (*path, key))


class McapDataAccess(native.NativeDataView):
    """Logical data access over decoded MCAP topics."""

    def _binding(self, ref):
        bound = (
            getattr(self, "data_bindings", {})
            .get(ref.kind, {})
            .get(ref.name, ref.name)
        )
        binding = {"topic": bound} if isinstance(bound, str) else dict(bound)
        if binding["topic"] not in self.channel_table:
            raise dataview.DataAccessError(
                ref, "missing", f"MCAP topic absent: {binding['topic']}"
            )
        return binding

    def _records(self, topic):
        cache = self.__dict__.setdefault("_native_records", {})
        if topic not in cache:
            wanted = [
                name
                for name, info in self.channel_table.items()
                if name not in cache
                and not any(
                    word in str(info.get("schema_name", "")).lower()
                    for word in ("image", "video")
                )
            ]
            if topic not in wanted:
                wanted.append(topic)
            pending = {name: [] for name in wanted}
            times = {name: [] for name in wanted}
            for message in decode.iter_decoded(
                self.uri, topics=wanted, log_time_order=False
            ):
                name = getattr(message, "topic", topic)
                pending[name].append(_plain(message.message))
                times[name].append(message.log_time_ns)
            # Publish only after the complete scan succeeds.
            cache.update(pending)
            self.__dict__.setdefault("_native_times", {}).update(times)
        return cache[topic]

    def _refs(self, kind):
        bindings = getattr(self, "data_bindings", {}).get(kind, {})
        if kind == "metadata":
            return (dataview.DataRef(kind, "episode"),)
        if kind == "timeline":
            return tuple(
                dataview.DataRef(kind, name)
                for name in sorted(
                    set(self.channel_table)
                    | set(bindings)
                    | set(getattr(self, "_sparse_timelines", {}))
                )
            )
        refs = {dataview.DataRef(kind, name) for name in bindings}
        indices = self.__dict__.setdefault("_field_indices", {})
        ids = self.__dict__.setdefault("_field_timeline_ids", {})
        sparse = self.__dict__.setdefault("_sparse_timelines", {})
        for topic, info in self.channel_table.items():
            # Encoded image bytes are video, not numeric state signals.
            if any(
                word in str(info.get("schema_name", "")).lower()
                for word in ("image", "video")
            ):
                continue
            records = self._records(topic)
            fields = {}
            for index, record in enumerate(records):
                for path in _numeric_paths(record):
                    fields.setdefault(path, []).append(index)
            for path, positions in fields.items():
                refs.add(dataview.DataRef("signal", topic, path))
                indices[topic, path] = positions
                if len(positions) != len(records):
                    timeline_id = (
                        topic
                        + "#"
                        + json.dumps(
                            path, ensure_ascii=False, separators=(",", ":")
                        )
                    )
                    ids[topic, path] = timeline_id
                    sparse[timeline_id] = (topic, positions)
        return tuple(sorted(refs, key=lambda ref: (ref.name, repr(ref.path))))

    def _read(self, ref):
        if ref.kind == "metadata":
            if ref.name != "episode":
                raise dataview.DataAccessError(
                    ref, "missing", "Metadata role is not present"
                )
            return {"topics": self.channel_table}
        if ref.kind == "timeline":
            sparse = getattr(self, "_sparse_timelines", {}).get(ref.name)
            topic = sparse[0] if sparse else self._binding(ref)["topic"]
            cache = self.__dict__.setdefault("_native_times", {})
            if topic not in cache:
                cache[topic] = [
                    message.log_time_ns
                    for message in decode.iter_decoded(
                        self.uri, topics=[topic], log_time_order=False
                    )
                ]
            times = cache[topic]
            positions = sparse[1] if sparse else list(range(len(times)))
            return {
                "timeline_id": ref.name,
                "timestamp_ns": [times[index] for index in positions],
                "unit": "ns",
                "clock_id": "mcap_log_time",
                "is_sensor_timestamp": False,
                "source_index": positions,
            }
        binding = self._binding(ref)
        path = (*binding.get("path", ()), *ref.path)
        if not hasattr(self, "_field_indices"):
            self._refs("signal")
        records = self._records(binding["topic"])
        positions = self._field_indices.get(
            (binding["topic"], path), range(len(records))
        )
        values = []
        for index in positions:
            value = records[index]
            for part in path:
                value = value[part]
            values.append(value)
        result = np.asarray(values)
        if result.dtype.kind not in "biufc":
            raise dataview.DataAccessError(
                ref,
                "unreadable",
                "Select a numeric field in the MCAP message",
            )
        return result

    def _semantics(self, ref):
        if ref.kind != "signal":
            return {}
        binding = self._binding(ref)
        key = (binding["topic"], (*binding.get("path", ()), *ref.path))
        timeline_id = getattr(self, "_field_timeline_ids", {}).get(
            key, binding.get("timeline_id", binding["topic"])
        )
        return {
            "timeline_id": timeline_id,
            "unit": binding.get("unit"),
            "coordinate_frame": binding.get("coordinate_frame"),
            "role": binding.get("role"),
        }
