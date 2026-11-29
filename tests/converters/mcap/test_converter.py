# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic tests for McapConverter matches, conversion and video paths."""

from __future__ import annotations

import json
import pathlib

import pytest

from audition import protocols
from audition import status
from audition.converters import mcap as mcap_pkg
from audition.converters.mcap import converter as converter_lib
from audition.converters.mcap import handlers
from audition.converters.mcap import view as view_lib
from audition.formats import signal_kinds
from tests.converters.mcap import helpers
from tests.fixtures import media


class TestPublicApi:
    def test_package_reexports(self) -> None:
        assert mcap_pkg.McapConverter is converter_lib.McapConverter
        assert mcap_pkg.McapView is view_lib.McapView

    def test_registered_roles_cover_common_schemas(self) -> None:
        roles = handlers.registered_roles()
        assert roles["foxglove.CompressedImage"] == handlers.ROLE_VIDEO
        assert roles["foxglove.CompressedVideo"] == handlers.ROLE_VIDEO
        assert roles["sensor_msgs/msg/CompressedImage"] == handlers.ROLE_VIDEO
        assert roles["foxglove.CameraCalibration"] == handlers.ROLE_CALIBRATION
        assert roles["foxglove.FrameTransforms"] == handlers.ROLE_TRANSFORM
        assert roles["foxglove.PoseInFrame"] == handlers.ROLE_SIGNAL
        assert roles["sensor_msgs/msg/JointState"] == handlers.ROLE_SIGNAL


class TestMatchesAndEpisodes:
    def test_matches_file_directory_and_negatives(
        self, tmp_path: pathlib.Path
    ) -> None:
        converter = converter_lib.McapConverter()
        file_path = tmp_path / "ep.mcap"
        file_path.write_bytes(b"\x89MCAP0\r\n")
        assert converter.matches(str(file_path)) is True
        assert converter.matches(str(tmp_path)) is True
        empty = tmp_path / "empty"
        empty.mkdir()
        assert converter.matches(str(empty)) is False
        note = tmp_path / "note.txt"
        note.write_text("x", encoding="utf-8")
        assert converter.matches(str(note)) is False

    def test_iter_episodes_single_file_and_directory(
        self, tmp_path: pathlib.Path
    ) -> None:
        converter = converter_lib.McapConverter()
        for name in ("a.mcap", "b.mcap"):
            (tmp_path / name).write_bytes(b"\x89MCAP0\r\n")
        single = list(converter.iter_episodes(str(tmp_path / "a.mcap"), {}))
        assert [episode.input_id for episode in single] == ["a"]
        assert single[0].format == "mcap"
        assert single[0].uri.endswith("a.mcap")
        many = list(converter.iter_episodes(str(tmp_path), {}))
        assert [episode.input_id for episode in many] == ["a", "b"]


class TestViewIntegrity:
    def test_container_info_marks_missing_statistics(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = helpers.write_mcap_without_statistics(tmp_path / "nosum.mcap")
        info = view_lib.McapView(path.as_posix(), "ep", {}).container_info()
        assert info["ok"] is True
        assert info["has_summary"] is False
        assert info["message_count"] is None
        assert "summary" in info["note"]

    def test_channel_table_property_raises_without_statistics(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = helpers.write_mcap_without_statistics(tmp_path / "nosum.mcap")
        view = view_lib.McapView(path.as_posix(), "ep", {})
        with pytest.raises(status.InfrastructureError, match="summary"):
            _ = view.channel_table


class TestConvert:
    def test_json_pose_becomes_signal_with_coordinate_frame(
        self, tmp_path: pathlib.Path
    ) -> None:
        source = helpers.write_json_pose_mcap(tmp_path / "pose.mcap")
        converter = converter_lib.McapConverter()
        episode = next(converter.iter_episodes(str(source), {}))
        out = tmp_path / "out_pose"
        report = converter.convert(episode, out, {})
        assert report.execution_status == "completed"
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        specs = meta["signal_specs"]
        assert len(specs) == 1
        name, spec = next(iter(specs.items()))
        assert spec["kind"] == signal_kinds.POSE
        assert spec["coordinate_frame"] == "base"
        assert spec["frame"] == spec["timeline_id"]
        assert (out / "state.pt").is_file() or any(out.glob("*.pt"))

    def test_jpeg_compressed_image_writes_video(
        self, tmp_path: pathlib.Path
    ) -> None:
        payloads = helpers.synthetic_jpegs(count=3)
        source = helpers.write_json_image_and_pose_mcap(
            tmp_path / "jpeg_pose.mcap",
            payloads=payloads,
            frame_format="jpeg",
        )
        converter = converter_lib.McapConverter()
        episode = next(converter.iter_episodes(str(source), {}))
        out = tmp_path / "out_jpeg"
        report = converter.convert(episode, out, {})
        assert report.execution_status == "completed", report.error
        videos = list(out.glob("*.mp4"))
        assert len(videos) == 1
        assert media.count_frames(videos[0]) == 3

    def test_h264_compressed_image_remuxes_video(
        self, tmp_path: pathlib.Path
    ) -> None:
        payloads = helpers.synthetic_h264_annexb(count=3)
        source = helpers.write_json_image_and_pose_mcap(
            tmp_path / "h264_pose.mcap",
            payloads=payloads,
            frame_format="h264",
        )
        converter = converter_lib.McapConverter()
        episode = next(converter.iter_episodes(str(source), {}))
        out = tmp_path / "out_h264"
        report = converter.convert(episode, out, {})
        assert report.execution_status == "completed", report.error
        videos = list(out.glob("*.mp4"))
        assert len(videos) == 1
        assert media.count_frames(videos[0]) >= 1


def test_source_view_summary_selected_roles_and_topic_time_bounds(tmp_path):
    path = helpers.write_json_image_and_pose_mcap(
        tmp_path / "example.mcap",
        payloads=[b"payload"],
        frame_format="jpeg",
        pose_count=3,
    )
    view = view_lib.McapView(str(path), "e", {})
    summary = view.container_info()
    assert summary["ok"] and summary["has_summary"]
    assert summary["message_count"] == 4
    assert summary["schema_encodings"] == ["jsonschema"]
    assert view.has_modality(protocols.MODALITY_VIDEO)
    assert not view.has_modality(protocols.MODALITY_CAMERA_CALIBRATION)
    assert [
        msg.sequence
        for msg in view.read_topic(
            "/ee/pose", start_ns=100_000_000, end_ns=200_000_000
        )
    ] == [1]
    selected = view_lib.McapView(
        str(path),
        "e",
        {
            "topics": ["/ee/pose", "/cam/compressed"],
            "exclude_topics": ["/cam/compressed"],
        },
    )
    assert selected.effective_params["topics"] == {
        handlers.ROLE_SIGNAL: ["/ee/pose"]
    }
    assert not selected.has_modality(protocols.MODALITY_VIDEO)


@pytest.mark.parametrize(
    "content", [None, b"short", b"invalid header and footer"]
)
def test_source_view_reports_unreadable_container(tmp_path, content):
    path = tmp_path / "invalid.mcap"
    if content is not None:
        path.write_bytes(content)
    summary = view_lib.McapView(str(path), "e", {}).container_info()
    assert not summary["ok"]
    assert summary["kind"] == "container_corrupted"
    assert summary["error"]


def _write_json_topics(path, topics):
    from mcap.writer import Writer

    with path.open("wb") as handle:
        writer = Writer(handle)
        writer.start()
        for topic, schema, rows in topics:
            schema_id = writer.register_schema(
                schema, "jsonschema", b'{"type":"object"}'
            )
            channel = writer.register_channel(topic, "json", schema_id)
            for index, body in enumerate(rows):
                timestamp = index * 100_000_000
                writer.add_message(
                    channel, timestamp, json.dumps(body).encode(), timestamp
                )
        writer.finish()


def test_video_calibration_and_tf_conversion_preserve_camera_coordinates(
    tmp_path,
):
    import numpy as np

    from audition.formats.mbdf.view import MbdfView

    source = tmp_path / "calibrated.mcap"
    calibration = {
        "k": [80.0, 0, 16, 0, 81.0, 12, 0, 0, 1],
        "d": [0.01, -0.02, 0, 0, 0],
        "width": 32,
        "height": 24,
        "distortion_model": "plumb_bob",
        "header": {"frame_id": "optical"},
    }
    _write_json_topics(
        source,
        [
            (
                "/head/compressed",
                "foxglove.CompressedImage",
                [
                    {
                        "format": "jpeg",
                        "frame_id": "optical",
                        "data": list(jpeg),
                    }
                    for jpeg in helpers.synthetic_jpegs(count=3)
                ],
            ),
            (
                "/head/calibration",
                "sensor_msgs/msg/CameraInfo",
                [
                    calibration,
                    {**calibration, "k": [60.0, *calibration["k"][1:]]},
                ],
            ),
            (
                "/tf",
                "tf2_msgs/msg/TFMessage",
                [
                    {
                        "transforms": [
                            {
                                "header": {"frame_id": "mount"},
                                "child_frame_id": "optical",
                                "transform": {
                                    "translation": {"x": 0.25, "y": 0, "z": 0},
                                    "rotation": {
                                        "x": 0,
                                        "y": 0,
                                        "z": 1,
                                        "w": 1,
                                    },
                                },
                            }
                        ]
                    }
                ]
                * 3,
            ),
        ],
    )
    converter = converter_lib.McapConverter()
    episode = next(converter.iter_episodes(str(source), {}))
    out = tmp_path / "converted"
    report = converter.convert(episode, out, {})
    assert report.execution_status == "completed", report.error
    assert any("intrinsics changed" in warning for warning in report.warnings)
    reader = MbdfView(str(out), episode.episode_id)
    camera = reader.load_camera("head")
    np.testing.assert_allclose(
        camera.intrinsic, np.array(calibration["k"]).reshape(3, 3)
    )
    np.testing.assert_allclose(
        camera.extrinsic[0],
        [[0, -1, 0, 0.25], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    assert camera.calibration["D"] == calibration["d"]
    semantics = reader.meta["quality_context"]["cameras"]["head"]["extrinsic"]
    assert (semantics["maps_from"], semantics["maps_to"]) == (
        "optical",
        "mount",
    )


def test_joint_signal_conversion_uses_sensor_clock_and_rejects_ragged_fields(
    tmp_path,
):
    from audition.formats.mbdf.view import MbdfView

    source = tmp_path / "joints.mcap"
    _write_json_topics(
        source,
        [
            (
                "/joints",
                "sensor_msgs/msg/JointState",
                [
                    {
                        "header": {"stamp": {"sec": 4, "nanosec": offset}},
                        "position": [1.0, 2.0],
                        "velocity": [0.0, 0.0],
                        "effort": effort,
                    }
                    for offset, effort in [(20, [1.0]), (130, [1.0, 2.0])]
                ],
            ),
            ("/only_once", "example.Signal", [{"value": 1}]),
        ],
    )
    converter = converter_lib.McapConverter()
    episode = next(converter.iter_episodes(str(source), {}))
    out = tmp_path / "converted"
    report = converter.convert(episode, out, {"clock": "header"})
    assert report.execution_status == "completed", report.error
    reader = MbdfView(str(out), episode.episode_id)
    assert set(reader.list_signals()) == {"joints/position", "joints/velocity"}
    assert reader.load_timestamps("joints")["timestamp_ns"] == [
        4_000_000_020,
        4_000_000_130,
    ]
    assert (
        reader.meta["signal_specs"]["joints/position"]["kind"]
        == "joint_position"
    )
    assert any("joints/effort" in warning for warning in report.warnings)
    assert any(
        "only a single message" in warning for warning in report.warnings
    )


def test_converter_reports_missing_evidence_when_topic_filter_yields_no_series(
    tmp_path,
):
    source = helpers.write_json_pose_mcap(tmp_path / "pose.mcap")
    converter = converter_lib.McapConverter()
    episode = next(converter.iter_episodes(str(source), {}))
    report = converter.convert(
        episode, tmp_path / "excluded", {"exclude_topics": ["/ee/pose"]}
    )
    assert report.execution_status == "error"
    assert report.error["kind"] == "evidence_insufficient"
    assert report.error["reason_code"] == "UNSUPPORTED_SOURCE_BINDING"
    assert report.error["observed"]["topics"] == ["/ee/pose"]
