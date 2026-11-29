# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-015: nominal frame rate versus visual cadence."""

import pathlib

import numpy as np
import pytest

from audition.operators.ext_video import ext015_cadence
from tests.operators.ext_video import extvideo_helpers

pytest.importorskip("av")

FRAME_INTERVAL_NS = 1e9 / 30


def test_consistent_cadence_passes(tmp_path: pathlib.Path) -> None:
    episode = extvideo_helpers.make_episode(
        tmp_path,
        extvideo_helpers.noise_frames(30),
        timestamps_ns=np.arange(30) * FRAME_INTERVAL_NS,
    )
    report = extvideo_helpers.run_operator(
        ext015_cadence.FrameCadenceCheck, episode
    )
    assert report.verdict == "pass", report.failures
    observed = report.observed["cameras"]["cam_high"]
    assert observed["timestamp_fps"] == pytest.approx(30, rel=0.01)


def test_no_timestamps_records_uncertainty(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext015_cadence.FrameCadenceCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.noise_frames(20)
        ),
    )
    assert report.verdict == "pass"
    assert "uncertainty" in report.observed["cameras"]["cam_high"]


def test_periodic_repeat_review(tmp_path: pathlib.Path) -> None:
    frames = extvideo_helpers.noise_frames(30)
    for i in range(3, 30, 3):
        frames[i] = frames[i - 1]
    report = extvideo_helpers.run_operator(
        ext015_cadence.FrameCadenceCheck,
        extvideo_helpers.make_episode(tmp_path, frames),
    )
    assert report.verdict == "warn"
    assert extvideo_helpers.reasons_of(report) == {
        "EXT_CADENCE_PERIODIC_REPEAT"
    }
    observed = report.observed["cameras"]["cam_high"]
    assert observed["repeat_period_frames"] == 3


def test_fps_mismatch_review(tmp_path: pathlib.Path) -> None:
    episode = extvideo_helpers.make_episode(
        tmp_path,
        extvideo_helpers.noise_frames(30),
        timestamps_ns=np.arange(30) * (1e9 / 20),
    )
    report = extvideo_helpers.run_operator(
        ext015_cadence.FrameCadenceCheck, episode
    )
    assert report.verdict == "warn"
    assert extvideo_helpers.reasons_of(report) == {"EXT_CADENCE_FPS_MISMATCH"}


def test_timestamp_jump_review_with_mask(tmp_path: pathlib.Path) -> None:
    timestamps = np.arange(30) * FRAME_INTERVAL_NS
    timestamps[15:] += 5 * FRAME_INTERVAL_NS
    episode = extvideo_helpers.make_episode(
        tmp_path, extvideo_helpers.noise_frames(30), timestamps_ns=timestamps
    )
    report = extvideo_helpers.run_operator(
        ext015_cadence.FrameCadenceCheck, episode
    )
    assert extvideo_helpers.reasons_of(report) == {"EXT_CADENCE_TIMESTAMP_JUMP"}
    jump = next(mask for mask in report.masks if mask.mask_id.endswith(":jump"))
    assert jump.rle == [[15, 15]] and jump.usage == "audit"
