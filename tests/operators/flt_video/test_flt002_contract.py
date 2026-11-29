# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for FLT-002 (video length against a reference signal)."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from audition import dataview
from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.flt_video import flt002_video_length_match as flt002
from audition.tools import testing


def _ctx(
    episode_dir: pathlib.Path, **params: Any
) -> protocols.EvaluationContext:
    """Returns a context for the episode with the default parameters."""
    base = {
        "reference_signal": "endpose_left",
        "camera": "cam_high",
        "n_probe": 20,
    }
    base.update(params)
    return protocols.EvaluationContext(
        params=base,
        view=view_lib.MbdfView(str(episode_dir), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(episode_dir),
            format="mbdf",
            input_digest="d",
        ),
    )


def _write_video(episode_dir: pathlib.Path, n_frames: int) -> None:
    """Writes a uniform grey video for the camera `cam_high`."""
    frames = np.full((n_frames, 48, 64, 3), 128, dtype=np.uint8)
    testing.write_test_video(episode_dir / "cam_high.mp4", frames, fps=30)


def _set_reference_timeline(episode_dir: pathlib.Path, timeline: str) -> None:
    """Declares the timeline of `endpose_left` in the episode metadata."""
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["signal_specs"] = {
        "endpose_left": {"frame": timeline, "role": "state"}
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def _write_mapping(episode_dir: pathlib.Path, mapping: dict[str, Any]) -> None:
    """Stores a timeline mapping under its `mapping_id`."""
    mapping_dir = episode_dir / "mappings"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    (mapping_dir / f"{mapping['mapping_id']}.json").write_text(
        json.dumps(mapping), encoding="utf-8"
    )


def _set_nan(episode_dir: pathlib.Path, row: int) -> None:
    """Puts a NaN into one row of `endpose_left` in state.pt."""
    state = torch.load(episode_dir / "state.pt", weights_only=True)
    state["endpose_left"][row, 0] = float("nan")
    torch.save(state, episode_dir / "state.pt")


class TestFlt002Contract:
    def test_class_metadata(self) -> None:
        operator_class = flt002.VideoLengthMatchCheck
        assert operator_class.operator_id == "FLT-002"
        assert operator_class.variant_id == "mbdf"
        assert "mbdf" in operator_class.supported_formats
        testing.assert_valid_operator(operator_class, {"camera": "cam_high"})

    def test_camera_param_required_and_no_silent_default(
        self, tmp_path: pathlib.Path
    ) -> None:
        spec = flt002.VideoLengthMatchCheck.params_spec()
        assert "camera" in spec.get("required", [])
        camera_spec = spec["properties"]["camera"]
        assert "default" not in camera_spec

        # Without a camera the check raises VIDEO_METADATA_MISSING instead
        # of silently falling back to cam_high.
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
        ctx = _ctx(episode_dir)
        ctx.params.pop("camera", None)
        with pytest.raises(status.DataDefectError) as exc_info:
            flt002.VideoLengthMatchCheck(ctx.params).evaluate(ctx)
        assert exc_info.value.reason_code == "VIDEO_METADATA_MISSING"

    def test_pass_aligned(self, tmp_path: pathlib.Path) -> None:
        n_frames = 30
        episode_dir = testing.make_mbdf_episode(
            tmp_path / "ep", n_frames=n_frames
        )
        _write_video(episode_dir, n_frames)

        ctx = _ctx(episode_dir)
        report = flt002.VideoLengthMatchCheck(ctx.params).evaluate(ctx)

        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.disposition == "accept"
        assert report.details["n_video"] == n_frames
        assert report.details["n_reference"] == n_frames
        assert report.validate() == []

    def test_length_mismatch_fails(self, tmp_path: pathlib.Path) -> None:
        n_frames_signal = 30
        n_frames_video = 25
        episode_dir = testing.make_mbdf_episode(
            tmp_path / "ep", n_frames=n_frames_signal
        )
        _write_video(episode_dir, n_frames_video)

        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)

        error = exc_info.value
        assert error.reason_code == "VIDEO_SIGNAL_LENGTH_MISMATCH"
        assert error.observed["n_video"] == n_frames_video
        assert error.observed["n_reference"] == n_frames_signal

    def test_nonfinite_probed_fails(self, tmp_path: pathlib.Path) -> None:
        n_frames = 20
        episode_dir = testing.make_mbdf_episode(
            tmp_path / "ep", n_frames=n_frames
        )
        _set_nan(episode_dir, row=5)
        _write_video(episode_dir, n_frames)

        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)

        assert exc_info.value.reason_code == "SIGNAL_NON_FINITE"
        assert exc_info.value.observed["n_bad"] >= 1

    def test_missing_video_is_typed_absence(
        self, tmp_path: pathlib.Path
    ) -> None:
        # No video is written.
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(dataview.DataAccessError) as exc_info:
            operator.evaluate(ctx)

        assert exc_info.value.availability == "missing"
        assert exc_info.value.ref.kind == "video"

    def test_missing_signal_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
        _write_video(episode_dir, 10)

        ctx = _ctx(episode_dir, reference_signal="nonexistent_signal")
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)

        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"

    def test_boundary_t1_passes(self, tmp_path: pathlib.Path) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=1)
        _write_video(episode_dir, 1)

        ctx = _ctx(episode_dir)
        report = flt002.VideoLengthMatchCheck(ctx.params).evaluate(ctx)
        assert report.verdict == "pass"
        assert report.validate() == []

    def test_dependency_missing_propagates(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
        ctx = _ctx(episode_dir)

        def fake_video_info(camera: str) -> dict[str, Any]:
            raise status.DependencyMissingError("PyAV missing")

        monkeypatch.setattr(ctx.view, "video_info", fake_video_info)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DependencyMissingError):
            operator.evaluate(ctx)

    def test_unexpected_exception_propagates(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
        ctx = _ctx(episode_dir)

        def fake_video_info(camera: str) -> dict[str, Any]:
            raise RuntimeError("unexpected disk error")

        monkeypatch.setattr(ctx.view, "video_info", fake_video_info)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(RuntimeError):
            operator.evaluate(ctx)

    def test_multirate_without_mapping_reviews(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
        _set_reference_timeline(episode_dir, "imu")
        _write_video(episode_dir, 10)

        ctx = _ctx(episode_dir)
        report = flt002.VideoLengthMatchCheck(ctx.params).evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "warn"
        assert report.disposition == "warn"
        assert report.reason_code == "TIMELINE_MISMATCH"

    def test_multirate_with_mapping_passes(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
        _set_reference_timeline(episode_dir, "imu")
        _write_video(episode_dir, 10)
        _write_mapping(
            episode_dir,
            {
                "mapping_id": "video_cam_high_to_imu",
                "source_axis": "video_cam_high",
                "target_axis": "imu",
                "intervals": [{"source": [0, 9], "target": [0, 49]}],
                "max_time_error_ns": 1000,
                "coverage_gaps": [],
            },
        )

        ctx = _ctx(episode_dir)
        report = flt002.VideoLengthMatchCheck(ctx.params).evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.disposition == "accept"

    def test_undeclared_timeline_compares_lengths(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
        _write_video(episode_dir, 10)

        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == "VIDEO_SIGNAL_LENGTH_MISMATCH"

    def test_same_timeline_compares_lengths(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
        _set_reference_timeline(episode_dir, "video_cam_high")
        _write_video(episode_dir, 10)

        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == "VIDEO_SIGNAL_LENGTH_MISMATCH"

    def test_multirate_with_mapping_nonfinite_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
        _set_reference_timeline(episode_dir, "imu")
        _set_nan(episode_dir, row=0)
        _write_video(episode_dir, 10)
        _write_mapping(
            episode_dir,
            {
                "mapping_id": "video_cam_high_to_imu",
                "source_axis": "video_cam_high",
                "target_axis": "imu",
                "intervals": [{"source": [0, 9], "target": [0, 49]}],
            },
        )

        ctx = _ctx(episode_dir)
        operator = flt002.VideoLengthMatchCheck(ctx.params)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == "SIGNAL_NON_FINITE"
