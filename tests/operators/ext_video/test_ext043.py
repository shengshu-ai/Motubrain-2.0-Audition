# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-043: flicker and colour cast."""

import pathlib

import numpy as np
import pytest

from audition.operators.ext_video import ext043_flicker_color
from tests.operators.ext_video import extvideo_helpers

pytest.importorskip("av")


def _steady_frames(n: int) -> np.ndarray:
    """Returns frames with constant brightness and changing content."""
    base = extvideo_helpers.noise_frames(1)[0]
    return np.stack([np.roll(base, i, axis=1) for i in range(n)])


def test_steady_neutral_passes(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext043_flicker_color.FlickerColorCastCheck,
        extvideo_helpers.make_episode(tmp_path, _steady_frames(40)),
        pixel_stride=1,
    )
    assert report.verdict == "pass", report.failures
    flicker = report.observed["cameras"]["cam_high"]["flicker"]
    assert flicker["assessed"] is True


def test_flicker_review(tmp_path: pathlib.Path) -> None:
    frames = _steady_frames(64).astype(np.int16)
    wave = (15 * np.sin(2 * np.pi * np.arange(64) / 4)).astype(np.int16)
    frames = np.clip(frames + wave[:, None, None, None], 0, 255)
    report = extvideo_helpers.run_operator(
        ext043_flicker_color.FlickerColorCastCheck,
        extvideo_helpers.make_episode(tmp_path, frames.astype(np.uint8)),
        pixel_stride=1,
    )
    assert extvideo_helpers.reasons_of(report) == {"EXT_FLICKER_SUSPECTED"}
    flicker = report.observed["cameras"]["cam_high"]["flicker"]
    assert flicker["peak_hz"] == pytest.approx(7.5, abs=0.5)
    assert "100Hz" in flicker["mains_harmonic_aliases_hz"]


def test_too_few_frames_skips_flicker(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext043_flicker_color.FlickerColorCastCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.noise_frames(10)
        ),
    )
    flicker = report.observed["cameras"]["cam_high"]["flicker"]
    assert flicker["assessed"] is False


def test_color_cast_review_and_reference_baseline(
    tmp_path: pathlib.Path,
) -> None:
    frames = np.zeros(
        (10, extvideo_helpers.HEIGHT, extvideo_helpers.WIDTH, 3),
        dtype=np.uint8,
    )
    frames[..., 0], frames[..., 1], frames[..., 2] = 200, 110, 110
    episode = extvideo_helpers.make_episode(tmp_path, frames)
    report = extvideo_helpers.run_operator(
        ext043_flicker_color.FlickerColorCastCheck, episode
    )
    assert extvideo_helpers.reasons_of(report) == {"EXT_COLOR_CAST_SUSPECTED"}
    calibrated = extvideo_helpers.run_operator(
        ext043_flicker_color.FlickerColorCastCheck,
        episode,
        reference_rgb=[200, 110, 110],
    )
    assert calibrated.verdict == "pass"
