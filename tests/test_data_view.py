# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the format-independent data access contract on MBDF episodes."""

import json
import pathlib

import pytest
import torch

import audition
from audition import dataview
from audition import protocols
from audition.formats.mbdf import view as view_lib
from audition.tools import testing
from tests.fixtures import media


@pytest.fixture
def view(tmp_path: pathlib.Path) -> view_lib.MbdfView:
    """Returns a view of an episode with irregular signals and timelines."""
    episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=5)
    state = {
        "fast": torch.tensor(
            [
                [1.0, 2.0],
                [float("nan"), 3.0],
                [4.0, 5.0],
                [6.0, 7.0],
                [8.0, 9.0],
            ]
        ),
        "slow": torch.tensor([10.0, 20.0]),
        "bias": torch.tensor(float("inf")),
        "fast__valid__": torch.tensor([True, False, True, True, True]),
        "tree": {"part": [torch.tensor([7.0, 8.0])]},
        "tree/part/0": torch.tensor([99.0]),
    }
    torch.save(state, episode_dir / "state.pt")
    meta = json.loads((episode_dir / "meta.json").read_text())
    meta["signals"] = ["fast", "slow", "absent"]
    meta["signal_specs"] = {
        "fast": {
            "unit": "m",
            "frame": "world",
            "role": "state",
            "timeline_id": "fast-clock",
        }
    }
    (episode_dir / "meta.json").write_text(json.dumps(meta))
    (episode_dir / "timestamps").mkdir()
    timestamps = {
        "timeline_id": "fast-clock",
        "clock_id": "device",
        "unit": "ns",
        "timestamp_ns": [9, 7, 7, 20, 40],
        "source_index": [0, 1, 2, 4, 5],
        "is_sensor_timestamp": True,
    }
    (episode_dir / "timestamps" / "fast-clock.json").write_text(
        json.dumps(timestamps)
    )
    (episode_dir / "instructions.json").write_text(
        json.dumps({"segments": [{"text": "Pick up"}]})
    )
    (episode_dir / "mappings").mkdir()
    (episode_dir / "mappings" / "fast-to-slow.json").write_text(
        json.dumps(
            {
                "source_axis": "fast-clock",
                "target_axis": "slow",
                "coverage_gaps": [[1, 1]],
            }
        )
    )
    return view_lib.MbdfView(str(episode_dir), "ep")


def test_views_without_readers_default_to_unsupported_not_missing() -> None:
    bare_view = protocols.EpisodeView()
    ref = dataview.DataRef("signal", "x")
    assert bare_view.data_capabilities() == frozenset()
    assert bare_view.describe_data(ref).availability == "unsupported"
    with pytest.raises(dataview.DataAccessError) as exc:
        bare_view.read_data(ref)
    assert exc.value.availability == "unsupported"


def test_numeric_inventory_preserves_nested_static_and_distinct_paths(
    view: view_lib.MbdfView,
) -> None:
    refs = set(view.list_data("signal"))
    assert {
        dataview.DataRef("signal", "bias"),
        dataview.DataRef("signal", "tree", ("part", 0)),
        dataview.DataRef("signal", "tree/part/0"),
        dataview.DataRef("signal", "absent"),
    } <= refs
    assert view.read_data(
        dataview.DataRef("signal", "tree", ("part", 0))
    ).value.tolist() == [7.0, 8.0]
    assert view.read_data(
        dataview.DataRef("signal", "tree/part/0")
    ).value.tolist() == [99.0]
    assert torch.isinf(view.read_data(dataview.DataRef("signal", "bias")).value)


def test_signal_semantics_are_explicit_and_read_is_isolated(
    view: view_lib.MbdfView,
) -> None:
    ref = dataview.DataRef("signal", "fast")
    descriptor = view.describe_data(ref)
    assert (
        descriptor.shape,
        descriptor.dtype,
        descriptor.timeline_id,
        descriptor.unit,
        descriptor.coordinate_frame,
    ) == (
        (5, 2),
        "float32",
        "fast-clock",
        "m",
        "world",
    )
    assert descriptor.validity == (
        dataview.DataRef("validity", "fast__valid__"),
    )
    assert (
        view.describe_data(dataview.DataRef("signal", "slow")).timeline_id
        is None
    )
    first_read = view.read_data(ref).value
    first_read.fill_(0)
    original = view.read_data(ref).value
    assert original[0, 0] == 1 and torch.isnan(original[1, 0])


def test_chunks_cover_tail_and_preserve_nonfinite_values(
    view: view_lib.MbdfView,
) -> None:
    chunks = list(
        view.iter_data(dataview.DataRef("signal", "fast"), chunk_size=2)
    )
    assert [(chunk.start, chunk.stop) for chunk in chunks] == [
        (0, 2),
        (2, 4),
        (4, 5),
    ]
    actual = torch.cat([chunk.value for chunk in chunks])
    torch.testing.assert_close(actual, view.load_signal("fast"), equal_nan=True)
    chunks[0].value.fill_(0)
    assert view.load_signal("fast")[0, 0] == 1
    scalar = list(
        view.iter_data(dataview.DataRef("signal", "bias"), chunk_size=2)
    )
    assert len(scalar) == 1 and (scalar[0].start, scalar[0].stop) == (0, 1)
    assert torch.isinf(scalar[0].value)


def test_slice_is_in_object_indices_not_an_assumed_master_axis(
    view: view_lib.MbdfView,
) -> None:
    ref = dataview.DataRef("signal", "slow")
    chunks = list(view.iter_data(ref, chunk_size=1, start=1, stop=2))
    assert len(chunks) == 1 and chunks[0].value.tolist() == [20.0]
    with pytest.raises(ValueError):
        list(view.iter_data(ref, chunk_size=0))
    with pytest.raises(ValueError):
        list(view.iter_data(ref, start=-1))


def test_missing_unbound_and_corrupt_have_distinct_results(
    view: view_lib.MbdfView,
) -> None:
    assert (
        view.describe_data(dataview.DataRef("signal", "absent")).availability
        == "missing"
    )
    assert (
        view.describe_data(
            dataview.DataRef("annotations", "unknown-role")
        ).availability
        == "unbound"
    )
    assert (
        view.describe_data(dataview.DataRef("timeline", "state")).availability
        == "missing"
    )
    with pytest.raises(dataview.DataAccessError) as exc:
        view.read_data(dataview.DataRef("signal", "absent"))
    assert exc.value.availability == "missing"
    (view._root / "instructions.json").write_text("{broken")
    with pytest.raises(dataview.DataAccessError) as exc:
        view.read_data(dataview.DataRef("annotations", "instructions"))
    assert (
        exc.value.availability == "unreadable"
        and exc.value.__cause__ is not None
    )


def test_structured_objects_are_format_independent_and_preserve_evidence(
    view: view_lib.MbdfView,
) -> None:
    timeline = view.read_data(dataview.DataRef("timeline", "fast-clock")).value
    # The timestamps are neither sorted nor synthesised.
    assert timeline["timestamp_ns"] == [9, 7, 7, 20, 40]
    assert timeline["source_index"] == [0, 1, 2, 4, 5]
    assert (
        view.read_data(dataview.DataRef("annotations", "instructions")).value[
            "segments"
        ][0]["text"]
        == "Pick up"
    )
    assert view.read_data(dataview.DataRef("mapping", "fast-to-slow")).value[
        "coverage_gaps"
    ] == [[1, 1]]
    assert view.read_data(
        dataview.DataRef("validity", "fast__valid__")
    ).value.tolist() == [
        True,
        False,
        True,
        True,
        True,
    ]
    camera_ref = dataview.DataRef("camera", "cam_high")
    camera = view.read_data(camera_ref).value
    camera.intrinsic.fill_(0)
    assert view.read_data(camera_ref).value.intrinsic[0, 0] > 0
    metadata_ref = dataview.DataRef("metadata", "episode")
    meta = view.read_data(metadata_ref).value
    meta["signals"].clear()
    assert view.read_data(metadata_ref).value["signals"]


def test_adapter_bindings_do_not_leak_filenames_to_consumers(
    view: view_lib.MbdfView,
) -> None:
    bound = view_lib.MbdfView(
        view.uri,
        "ep",
        data_bindings={
            "signal": {"position": "fast"},
            "annotations": {"task": "instructions.json"},
        },
    )
    position = dataview.DataRef("signal", "position")
    assert bound.describe_data(position).timeline_id == "fast-clock"
    assert bound.read_data(dataview.DataRef("annotations", "task")).value[
        "segments"
    ]
    assert bound.read_data(position).value.shape == (5, 2)


def test_bindings_cannot_escape_episode_root(view: view_lib.MbdfView) -> None:
    outside = view._root.parent / "external.json"
    outside.write_text("{}")
    bound = view_lib.MbdfView(
        view.uri,
        "ep",
        data_bindings={"annotations": {"task": "../external.json"}},
    )
    with pytest.raises(dataview.DataAccessError):
        bound.read_data(dataview.DataRef("annotations", "task"))


def test_video_chunks_stream_and_preserve_frame_indices(
    view: view_lib.MbdfView,
) -> None:
    media.write_test_video(view._root / "cam_high.mp4", n=5)
    ref = dataview.DataRef("video", "cam_high")
    assert ref in view.list_data("video")
    assert view.describe_data(ref).availability == "present"
    chunks = list(view.iter_data(ref, chunk_size=2, start=1, stop=5))
    assert [
        (chunk.start, chunk.stop, len(chunk.value)) for chunk in chunks
    ] == [
        (1, 3, 2),
        (3, 5, 2),
    ]
    with pytest.raises(ValueError):
        chunks[0].value[0][0, 0, 0] = 0


def test_declared_missing_video_does_not_fall_back_to_another_file(
    view: view_lib.MbdfView,
) -> None:
    media.write_test_video(view._root / "cam_high.mp4", n=2)
    view.meta["quality_context"] = {
        "cameras": {"cam_high": {"video_path": "missing.mp4"}}
    }
    assert (
        view.describe_data(dataview.DataRef("video", "cam_high")).availability
        == "missing"
    )


def test_requirements_probe_preserves_access_states(
    view: view_lib.MbdfView,
) -> None:
    requirements = audition.AssetRequirements(
        objects=(
            audition.DataRef("signal", "fast"),
            audition.DataRef("signal", "absent"),
            audition.DataRef("annotations", "unknown"),
        )
    )
    descriptors = view.describe_requirements(requirements.objects)
    assert [descriptor.availability for descriptor in descriptors] == [
        "present",
        "missing",
        "unbound",
    ]


def test_missing_container_is_not_an_empty_inventory(
    view: view_lib.MbdfView,
) -> None:
    (view._root / "state.pt").unlink()
    assert dataview.DataRef("signal", "absent") in view.list_data("signal")
    view.meta["signals"] = []
    with pytest.raises(dataview.DataAccessError) as exc:
        view.list_data("signal")
    assert exc.value.availability == "missing"


def test_invalid_declared_signal_and_nested_alias_are_visible(
    view: view_lib.MbdfView,
) -> None:
    state = view._load_state()
    state["invalid"] = {"text": "bad numeric data"}
    view.meta["signals"].append("invalid")
    invalid = dataview.DataRef("signal", "invalid")
    assert invalid in view.list_data("signal")
    with pytest.raises(dataview.DataAccessError):
        list(view.iter_data(invalid))
    bound = view_lib.MbdfView(
        view.uri, "ep", data_bindings={"signal": {"joints": "tree"}}
    )
    assert dataview.DataRef("signal", "joints", ("part", 0)) in bound.list_data(
        "signal"
    )


def test_timeline_chunking_keeps_duplicate_disordered_samples(
    view: view_lib.MbdfView,
) -> None:
    ref = dataview.DataRef("timeline", "fast-clock")
    chunks = list(view.iter_data(ref, chunk_size=2))
    assert [
        timestamp
        for chunk in chunks
        for timestamp in chunk.value["timestamp_ns"]
    ] == [9, 7, 7, 20, 40]
    assert [
        index for chunk in chunks for index in chunk.value["source_index"]
    ] == [0, 1, 2, 4, 5]
    (view._root / "timestamps" / "fast-clock.json").write_text(
        json.dumps({"timestamp_ns": [1, 2], "source_index": None})
    )
    with pytest.raises(dataview.DataAccessError) as exc:
        list(view.iter_data(ref))
    assert exc.value.availability == "unreadable"


def test_alias_cannot_hide_an_existing_numeric_object(
    view: view_lib.MbdfView,
) -> None:
    bound = view_lib.MbdfView(
        view.uri, "ep", data_bindings={"signal": {"slow": "fast"}}
    )
    with pytest.raises(dataview.DataAccessError) as exc:
        bound.list_data("signal")
    assert exc.value.availability == "unbound"


def test_ambiguous_video_requires_explicit_binding(
    view: view_lib.MbdfView,
) -> None:
    # No decoding is needed: identity resolution happens before file access.
    (view._root / "cam_high.mp4").write_bytes(b"first")
    (view._root / "raw_video").mkdir(exist_ok=True)
    (view._root / "raw_video" / "cam_high.mp4").write_bytes(b"second")
    ref = dataview.DataRef("video", "cam_high")
    assert view.describe_data(ref).availability == "unbound"
    bound = view_lib.MbdfView(
        view.uri,
        "ep",
        data_bindings={"video": {"cam_high": "raw_video/cam_high.mp4"}},
    )
    assert bound.describe_data(ref).availability == "present"
