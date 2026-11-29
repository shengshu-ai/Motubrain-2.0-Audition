# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-040: brightness range."""

import pathlib

import pytest

from audition.operators.ext_video import ext040_brightness
from tests.operators.ext_video import extvideo_helpers

pytest.importorskip("av")


def test_normal_passes(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext040_brightness.BrightnessRangeCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.noise_frames(10)
        ),
    )
    assert report.verdict == "pass"
    assert {mask.usage for mask in report.masks} == {"audit"}


def test_dark_out_of_range_review(tmp_path: pathlib.Path) -> None:
    # Dividing by 8 brings the mean luma down to about 16.
    frames = extvideo_helpers.noise_frames(10) // 8
    report = extvideo_helpers.run_operator(
        ext040_brightness.BrightnessRangeCheck,
        extvideo_helpers.make_episode(tmp_path, frames),
    )
    assert report.verdict == "warn"
    assert "EXT_BRIGHTNESS_OUT_OF_RANGE" in extvideo_helpers.reasons_of(report)


def test_low_contrast_review(tmp_path: pathlib.Path) -> None:
    report = extvideo_helpers.run_operator(
        ext040_brightness.BrightnessRangeCheck,
        extvideo_helpers.make_episode(
            tmp_path, extvideo_helpers.flat_frames(10, 128)
        ),
    )
    assert extvideo_helpers.reasons_of(report) == {
        "EXT_BRIGHTNESS_LOW_CONTRAST"
    }


def test_roi_mean_used(tmp_path: pathlib.Path) -> None:
    frames = extvideo_helpers.noise_frames(10)
    # The left half of every frame is dark.
    frames[:, :, :32] = 5
    report = extvideo_helpers.run_operator(
        ext040_brightness.BrightnessRangeCheck,
        extvideo_helpers.make_episode(tmp_path, frames),
        rois={"cam_high": [0, 0, 0.5, 1]},
    )
    assert "EXT_BRIGHTNESS_OUT_OF_RANGE" in extvideo_helpers.reasons_of(report)
    assert report.observed["cameras"]["cam_high"]["roi_mean"]["max"] < 40


def test_bad_range_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError):
        extvideo_helpers.run_operator(
            ext040_brightness.BrightnessRangeCheck,
            extvideo_helpers.make_episode(
                tmp_path, extvideo_helpers.noise_frames(2)
            ),
            luma_min=200,
            luma_max=100,
        )
