# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Native MBDF profile bindings and evidence provenance."""

import json
import pathlib

import pytest
import torch

from audition import dataview
from audition import status
from audition.formats.mbdf import view
from audition.quality import profile
from audition.quality import runner


def test_native_profile_reads_without_materializing(
    tmp_path: pathlib.Path,
) -> None:
    meta = {
        "resolved_config": {
            "camera_calibration": {
                "cameras": {
                    "cam": {
                        "model": "opencv_brown_conrady",
                        "distortion": [0.1],
                    }
                }
            }
        }
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    torch.save(
        {
            "left": torch.tensor([[1.0], [2.0]]),
            "right": torch.tensor([[3.0], [4.0]]),
        },
        tmp_path / "state.pt",
    )
    torch.save({"cam": {"intrinsic": torch.eye(3)}}, tmp_path / "camera.pt")
    settings = {
        "action_channels": ["left", "right"],
        "state_reference": "left",
        "state_fps": 30,
        "intrinsic_model": "pinhole",
    }
    reader = view.MbdfView(str(tmp_path), "example", native=settings)
    assert reader.load_signal("action").tolist() == [[2.0, 4.0], [2.0, 4.0]]
    assert reader.read_data(
        dataview.DataRef("signal", "action")
    ).value.tolist() == [[2.0, 4.0], [2.0, 4.0]]
    assert reader.load_signal("observation.state").tolist() == [
        [1.0, 3.0],
        [2.0, 4.0],
    ]
    assert reader.signal_spec("action").role == "derived"
    assert (
        reader.describe_data(dataview.DataRef("signal", "action")).role
        == "derived"
    )
    axis = reader.load_timestamps("state")
    assert axis["timestamp_ns"] == [0, 33333333]
    assert axis["is_sensor_timestamp"] is False
    assert "source_index" not in axis
    assert reader.read_data(dataview.DataRef("timeline", "state")).value == axis
    assert (
        reader.load_camera("cam").calibration["distortion_model"]
        == "opencv_brown_conrady"
    )
    assert reader.load_camera("cam").calibration["intrinsic_model"] == "pinhole"
    assert reader.list_timelines() == ["state"]
    assert view.MbdfView(str(tmp_path), "example").list_timelines() == []
    assert set(torch.load(tmp_path / "state.pt", weights_only=True)) == {
        "left",
        "right",
    }
    assert not (tmp_path / "timestamps").exists()


def test_bad_native_frame_rate_rejected() -> None:
    plan = runner.Runner(suite="all").plan
    with pytest.raises(status.PlanResolutionError):
        profile.apply_profile(
            plan,
            {"profile_id": "invalid", "native_mbdf": {"state_fps": 0}},
            suite="all",
        )


def test_native_source_checks_detect_broken_frame_axis(
    tmp_path: pathlib.Path,
) -> None:
    from audition import inspect as inspect_data

    (tmp_path / "meta.json").write_text("{}")
    torch.save(
        {"left": torch.zeros(2, 3), "right": torch.zeros(3, 3)},
        tmp_path / "state.pt",
    )
    report = inspect_data(
        str(tmp_path),
        format="mbdf",
        ops=["FMT-006"],
        params={"FMT-006": {"signals": ["left", "right"]}},
    )
    result = report.episodes[0].operators[0]
    assert result.reason_code == "FMT_SHAPE_LENGTH_MISMATCH"
    assert result.verdict == "fail"


def test_native_bindings_preserve_recorded_assets(
    tmp_path: pathlib.Path,
) -> None:
    """A profile supplies fallbacks only for assets absent from disk."""
    (tmp_path / "meta.json").write_text("{}")
    recorded = torch.tensor([[8.0], [9.0]])
    torch.save(
        {"action": recorded, "left": torch.zeros(2, 1)}, tmp_path / "state.pt"
    )
    folder = tmp_path / "timestamps"
    folder.mkdir()
    native_time = {"timestamp_ns": [50, 800], "is_sensor_timestamp": True}
    (folder / "state.json").write_text(json.dumps(native_time))
    reader = view.MbdfView(
        str(tmp_path),
        "episode",
        native={
            "action_channels": ["left"],
            "state_reference": "left",
            "state_fps": 30,
        },
    )
    assert torch.equal(reader.load_signal("action"), recorded)
    assert reader.load_timestamps("state") == native_time
    assert (
        reader.read_data(dataview.DataRef("timeline", "state")).value
        == native_time
    )


def test_missing_declared_signal_is_not_a_present_source(
    tmp_path: pathlib.Path,
) -> None:
    from audition import inspect as inspect_data

    (tmp_path / "meta.json").write_text('{"signals":["left"]}')
    torch.save({}, tmp_path / "state.pt")
    report = inspect_data(
        str(tmp_path),
        ops=["FMT-001"],
        params={"FMT-001": {"required_sources": ["left"]}},
    )
    assert report.episodes[0].operators[0].verdict != "pass"


@pytest.mark.parametrize(
    ("op", "filename", "payload", "reason"),
    [
        ("EXT-050", "annotations.json", b"{", "CONTAINER_CORRUPTED"),
        ("FMT-008", "cam.mp4", b"invalid video", "FMT_VIDEO_PACKET_CORRUPTED"),
    ],
)
def test_native_container_defects(tmp_path, op, filename, payload, reason):
    import audition

    (tmp_path / "meta.json").write_text("{}")
    torch.save({"state": torch.ones(3, 2)}, tmp_path / "state.pt")
    (tmp_path / filename).write_bytes(payload)
    report = audition.inspect(str(tmp_path), ops=[op])
    result = report.episodes[0].operators[0]
    assert (result.verdict, result.reason_code) == ("fail", reason)


def test_video_pts_inventory_and_file_precedence(tmp_path):
    from tests.fixtures import media

    (tmp_path / "meta.json").write_text("{}")
    media.write_test_video(tmp_path / "cam.mp4", n=5, fps=30)
    reader = view.MbdfView(str(tmp_path), "e", native={"video_pts": True})
    ref = dataview.DataRef("timeline", "video_cam")
    assert reader.list_data("timeline") == (ref,)
    assert reader.list_timelines() == ["video_cam"]
    axis = reader.read_data(ref).value
    assert axis["timestamp_ns"] == [0, 33333333, 66666667, 100000000, 133333333]
    assert axis["clock_id"] == "video_presentation"
    assert axis["is_sensor_timestamp"] is False
    axis["timestamp_ns"].clear()
    assert len(reader.load_timestamps(ref.name)["timestamp_ns"]) == 5
    (tmp_path / "timestamps").mkdir()
    recorded = {"timestamp_ns": [12], "is_sensor_timestamp": True}
    (tmp_path / "timestamps/video_cam.json").write_text(json.dumps(recorded))
    assert reader.read_data(ref).value == recorded


@pytest.mark.parametrize("content", [b"", b"broken MP4 header"])
def test_bad_video_pts_reports_unreadable(tmp_path, content):
    (tmp_path / "meta.json").write_text("{}")
    (tmp_path / "cam.mp4").write_bytes(content)
    reader = view.MbdfView(str(tmp_path), "e", native={"video_pts": True})
    with pytest.raises(dataview.DataAccessError) as error:
        reader.load_timestamps("video_cam")
    assert error.value.ref == dataview.DataRef("timeline", "video_cam")
    assert error.value.availability == "unreadable"


def test_gapped_video_pts_in_presentation_order(tmp_path):
    import fractions

    import av
    import numpy as np

    path = tmp_path / "cam.mp4"
    pts = [0, 1, 2, 6, 7, 8, 9, 10]
    (tmp_path / "meta.json").write_text("{}")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height = 32, 24
        stream.options = {"x264-params": "bframes=2:b-adapt=0:scenecut=0"}
        for stamp in pts:
            pixels = np.full((24, 32, 3), stamp * 10, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = stamp
            frame.time_base = fractions.Fraction(1, 10)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    reader = view.MbdfView(str(tmp_path), "e", native={"video_pts": True})
    assert reader.load_timestamps("video_cam")["timestamp_ns"] == [
        t * 100_000_000 for t in pts
    ]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"model": "manifest"}, "manifest"),
        ({"distortion_model": "explicit", "model": "alias"}, "explicit"),
        ({"intrinsic_model": "pinhole"}, "native"),
        ({"D": [0.02], "model": "manifest"}, "manifest"),
    ],
)
def test_manifest_distortion_model_precedence(tmp_path, entry, expected):
    config = {"cameras": {"cam": {"model": "native", "distortion": [0.1]}}}
    (tmp_path / "meta.json").write_text(
        json.dumps({"resolved_config": {"camera_calibration": config}})
    )
    (tmp_path / "quality_manifest.json").write_text(
        json.dumps({"camera_calibration": {"cam": entry}})
    )
    torch.save({"cam": {"intrinsic": torch.eye(3)}}, tmp_path / "camera.pt")
    reader = view.MbdfView(str(tmp_path), "e")
    calibration = reader.load_camera("cam").calibration
    assert calibration["distortion_model"] == expected
    assert calibration["distortion"] == entry.get("D", [0.1])


@pytest.mark.parametrize(
    "settings",
    [
        {"action_channels": []},
        {"action_channels": ["a", "a"]},
        {"action_channels": [""]},
        {"video_pts": "false"},
        {"state_reference": "position"},
        {"state_fps": 30},
    ],
)
def test_invalid_native_settings_rejected_at_entry_points(tmp_path, settings):
    from audition.quality import plan as plan_lib

    plan = plan_lib.plan_from_ops(["FMT-006"])
    plan.profile = {"native_mbdf": settings}
    with pytest.raises(status.PlanResolutionError, match="native_mbdf"):
        runner.Runner(plan=plan)
    with pytest.raises(status.PlanResolutionError, match="native_mbdf"):
        view.MbdfView(str(tmp_path), "e", native=settings)


def test_misaligned_channels_do_not_create_a_packed_signal(tmp_path):
    (tmp_path / "meta.json").write_text("{}")
    torch.save(
        {"a": torch.ones(2, 1), "b": torch.ones(3, 1)}, tmp_path / "state.pt"
    )
    reader = view.MbdfView(
        str(tmp_path), "e", native={"action_channels": ["a", "b"]}
    )
    with pytest.raises(dataview.DataAccessError):
        reader.load_signal("observation.state")


@pytest.mark.parametrize("frames", [[], [None]])
def test_empty_or_untimed_decoder_output_is_unreadable(
    tmp_path, monkeypatch, frames
):
    import contextlib
    import types

    import av

    container = types.SimpleNamespace(
        decode=lambda **_: [
            types.SimpleNamespace(pts=pts, time_base=None) for pts in frames
        ]
    )
    monkeypatch.setattr(
        av, "open", lambda path: contextlib.nullcontext(container)
    )
    (tmp_path / "meta.json").write_text("{}")
    (tmp_path / "cam.mp4").touch()
    reader = view.MbdfView(str(tmp_path), "e", native={"video_pts": True})
    with pytest.raises(dataview.DataAccessError) as error:
        reader.load_timestamps("video_cam")
    assert error.value.availability == "unreadable"


def test_container_check_shares_tensor_reads_with_native_signals_and_cameras(
    tmp_path, monkeypatch
):
    from collections import Counter

    from audition import protocols
    from audition.operators.fmt_structure import mbdf

    (tmp_path / "meta.json").write_text("{}")
    torch.save({"left": torch.ones((2, 1))}, tmp_path / "state.pt")
    torch.save({"cam": {"intrinsic": torch.eye(3)}}, tmp_path / "camera.pt")
    loads = Counter()
    load = torch.load

    def count_load(path, **kwargs):
        loads[path.name] += 1
        assert kwargs["weights_only"]
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", count_load)
    reader = view.MbdfView(
        str(tmp_path), "e", native={"action_channels": ["left"]}
    )
    report = mbdf.ContainerCheck().evaluate(
        protocols.EvaluationContext(params={}, view=reader)
    )
    assert report.verdict == "pass"
    assert reader.load_signal("action").tolist() == [[1.0], [1.0]]
    assert reader.load_camera("cam").intrinsic is not None
    assert loads == {"state.pt": 1, "camera.pt": 1}

    state = reader.load_pt("state.pt")
    assert set(state) == {"left"}
    state["left"].zero_()
    assert reader.load_signal("left").tolist() == [[1.0], [1.0]]


def test_container_check_revalidates_replaced_state_file(tmp_path):
    from audition import protocols
    from audition.operators.fmt_structure import mbdf

    (tmp_path / "meta.json").write_text("{}")
    state_path = tmp_path / "state.pt"
    torch.save({"left": torch.ones((2, 1))}, state_path)
    reader = view.MbdfView(str(tmp_path), "e")
    ctx = protocols.EvaluationContext(params={}, view=reader)
    check = mbdf.ContainerCheck()
    assert check.evaluate(ctx).verdict == "pass"
    replacement = tmp_path / "new.pt"
    torch.save([], replacement)
    replacement.replace(state_path)
    with pytest.raises(status.DataDefectError) as error:
        check.evaluate(ctx)
    assert error.value.reason_code == status.CONTAINER_CORRUPTED


def test_video_eof_check_reuses_complete_pts_decode_for_same_file(
    tmp_path, monkeypatch
):
    from audition import protocols
    from audition.operators.fmt_video import _media
    from audition.operators.fmt_video import fmt023
    from tests.fixtures import media

    (tmp_path / "meta.json").write_text("{}")
    video = tmp_path / "cam.mp4"
    media.write_test_video(video, n=5, fps=30)
    reader = view.MbdfView(str(tmp_path), "e", native={"video_pts": True})
    assert len(reader.load_timestamps("video_cam")["timestamp_ns"]) == 5
    decoded = []
    decode = _media.decode_count

    def trace(path):
        decoded.append(path)
        return decode(path)

    monkeypatch.setattr(_media, "decode_count", trace)
    params = {"cameras": ["cam"]}
    check = fmt023.VideoGraphEofConsistencyAudit(params)
    context = protocols.EvaluationContext(params=params, view=reader)
    assert check.evaluate(context).observed["targets"]["cam"]["decoded"] == 5
    assert decoded == []
    replacement = tmp_path / "replacement.mp4"
    media.write_test_video(replacement, n=3, fps=30)
    replacement.replace(video)
    assert check.evaluate(context).observed["targets"]["cam"]["decoded"] == 3
    assert decoded == [video]
