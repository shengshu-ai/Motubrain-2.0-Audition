# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Chunk boundaries and error reporting shared by native source adapters."""

import numpy as np
import pytest

from audition import dataview
from audition.formats import native


class MemoryView(native.NativeDataView):
    uri = "memory"

    def __init__(self, objects):
        self.objects = objects

    def _refs(self, kind):
        return [ref for ref in self.objects if ref.kind == kind]

    def _read(self, ref):
        return self.objects[ref]


def test_timeline_chunks_keep_sparse_indices_and_independent_metadata():
    ref = dataview.DataRef("timeline", "clock")
    clock = {
        "timestamp_ns": [9, 2, 2, 7, 4],
        "source_index": [0, 2, 3, 6, 8],
        "labels": ["raw"],
    }
    view = MemoryView({ref: clock})
    assert ref.kind in view.data_capabilities()
    assert view.list_data("timeline") == (ref,)
    chunks = list(view.iter_data(ref, start=1, stop=4, chunk_size=2))
    assert [(chunk.start, chunk.stop) for chunk in chunks] == [(1, 3), (3, 4)]
    assert chunks[0].value["timestamp_ns"] == [2, 2]
    assert chunks[1].value["source_index"] == [6]
    chunks[0].value["labels"].clear()
    assert chunks[1].value["labels"] == clock["labels"] == ["raw"]


def test_signal_chunks_copy_data_and_handle_scalar_and_empty_ranges():
    ref = dataview.DataRef("signal", "pose")
    values = np.arange(12).reshape(6, 2)
    view = MemoryView({ref: values})
    chunk = next(view.iter_data(ref, start=2, stop=4))
    np.testing.assert_array_equal(chunk.value, values[2:4])
    chunk.value[:] = -1
    assert values[2, 0] == 4
    assert list(view.iter_data(ref, start=6)) == []
    view.objects[ref] = 3
    (scalar,) = view.iter_data(ref)
    assert (
        scalar.start,
        scalar.stop,
        scalar.value.shape,
        scalar.value.item(),
    ) == (0, 1, (), 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"start": True},
        {"stop": False},
        {"start": 1, "stop": 0},
        {"stop": 4},
    ],
)
def test_invalid_chunk_ranges(kwargs):
    ref = dataview.DataRef("signal", "pose")
    with pytest.raises(ValueError):
        list(MemoryView({ref: [1, 2]}).iter_data(ref, **kwargs))


@pytest.mark.parametrize(
    ("kind", "value", "availability"),
    [
        (
            "timeline",
            {"timestamp_ns": [1, 2], "source_index": [0]},
            "unreadable",
        ),
        ("signal", ["text"], "unreadable"),
        ("metadata", {"name": "test"}, "unsupported"),
    ],
)
def test_non_indexable_values_report_structured_errors(
    kind, value, availability
):
    ref = dataview.DataRef(kind, "test")
    with pytest.raises(dataview.DataAccessError) as caught:
        list(MemoryView({ref: value}).iter_data(ref))
    assert (caught.value.ref, caught.value.availability) == (ref, availability)


def test_missing_and_unsupported_descriptors():
    view = MemoryView({})
    assert (
        view.describe_data(dataview.DataRef("signal", "absent")).availability
        == "missing"
    )
    assert (
        view.describe_data(dataview.DataRef("video", "cam")).availability
        == "unsupported"
    )


def test_adapter_io_errors_retain_context(monkeypatch):
    view = MemoryView({})
    ref = dataview.DataRef("signal", "pose")

    def unreadable(*args):
        raise OSError("truncated source")

    monkeypatch.setattr(view, "_refs", unreadable)
    monkeypatch.setattr(view, "_read", unreadable)
    with pytest.raises(
        dataview.DataAccessError, match="truncated source"
    ) as caught:
        view.list_data("signal")
    assert caught.value.ref == dataview.DataRef("signal", "*")
    assert caught.value.availability == "unreadable"
    with pytest.raises(
        dataview.DataAccessError, match="truncated source"
    ) as caught:
        view.read_data(ref)
    assert caught.value.ref == ref
    assert caught.value.availability == "unreadable"
