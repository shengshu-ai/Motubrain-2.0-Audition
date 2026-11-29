# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-044: bitrate and file size from container metadata."""

import pathlib
from typing import Any

import pytest

from audition import status
from audition.operators.ext_video import ext044_bitrate
from tests.operators.ext_video import extvideo_helpers

pytest.importorskip("av")


def test_high_entropy_video_passes(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext044_bitrate.BitrateVolumeCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.noise_frames(30)
        ),
    )
    assert report.verdict == "pass", report.failures
    observed = report.observed["cameras"]["cam_high"]
    assert observed["codec"] == "h264" and observed["bits_per_pixel"] > 0.02
    assert observed["file_size_bytes"] > 0


def test_low_bitrate_review(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext044_bitrate.BitrateVolumeCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.flat_frames(60, height=480, width=640)
        ),
    )
    assert report.verdict == "warn"
    assert extvideo_helpers.reasons_of(report) == {"EXT_BITRATE_LOW"}


def test_declared_kbps_floor(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext044_bitrate.BitrateVolumeCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.noise_frames(30)
        ),
        min_bitrate_kbps=1e9,
    )
    assert extvideo_helpers.reasons_of(report) == {"EXT_BITRATE_LOW"}


def test_never_decodes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = extvideo_helpers.make_episode(
        tmp_path, extvideo_helpers.noise_frames(5)
    )
    ctx = extvideo_helpers.make_context(episode)

    def fail_on_decode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("EXT-044 must not decode")

    monkeypatch.setattr(ctx.view, "open_video", fail_on_decode)
    report = ext044_bitrate.BitrateVolumeCheck(ctx.params).evaluate(ctx)
    assert report.verdict == "pass"


def test_corrupt_container_evidence_insufficient(
    tmp_path: pathlib.Path,
) -> None:
    episode = extvideo_helpers.make_episode(tmp_path, None)
    (episode / "cam_high.mp4").write_bytes(b"not a video")
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        extvideo_helpers.run_operator(
            ext044_bitrate.BitrateVolumeCheck, episode
        )
    assert excinfo.value.reason_code == "EXT_VIDEO_CONTAINER_UNREADABLE"
