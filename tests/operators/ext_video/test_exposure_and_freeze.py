# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Decision boundaries and video-axis masks for the public video checks."""

import numpy as np
import pytest

from audition.operators.ext_video import common
from audition.operators.ext_video import ext014_freeze
from audition.operators.ext_video import ext019_low_visibility
from audition.operators.ext_video import vid002_frame_exposure
from tests.operators.ext_video import extvideo_helpers as helpers

pytest.importorskip("av")


@pytest.mark.parametrize(("count", "verdict"), [(5, "pass"), (6, "warn")])
def test_freeze_counts_transitions_after_the_first_frame(
    tmp_path, count, verdict
):
    episode = helpers.make_episode(
        tmp_path,
        helpers.flat_frames(count),
        timestamps_ns=np.arange(count) * 100_000_000,
    )
    report = helpers.run_operator(ext014_freeze.VideoFreezeCheck, episode)
    assert report.verdict == verdict
    assert report.masks[0].rle == ([[1, 5]] if count == 6 else [])
    assert report.observed["cameras"][helpers.CAMERA][
        "longest_freeze_seconds"
    ] == (0.5 if count == 6 else 0)


def test_low_visibility_duration_and_events_are_independent(tmp_path):
    frames = np.concatenate(
        [helpers.flat_frames(3, 0), helpers.flat_frames(3, 128)]
    )
    episode = helpers.make_episode(tmp_path, frames, fps=10)
    run = helpers.run_operator
    op = ext019_low_visibility.LowVisibilityRunCheck
    report = run(
        op, episode, max_run_seconds=0.3, window_frames=3, window_stride=3
    )
    assert report.verdict == "pass"
    obs = report.observed["cameras"][helpers.CAMERA]
    assert (obs["windows_total"], obs["windows_affected"]) == (2, 1)
    report = run(
        op,
        episode,
        max_run_seconds=0.29,
        key_intervals=[[2, 3], [3, 5]],
        exceed_verdict="fail",
    )
    assert report.verdict == "fail"
    assert helpers.reasons_of(report) == {
        "EXT_LOWVIS_LONG_RUN",
        "EXT_LOWVIS_KEY_EVENT_AFFECTED",
    }
    assert report.observed["cameras"][helpers.CAMERA][
        "key_intervals_affected"
    ] == [[2, 3]]
    assert report.masks[0].usage == "audit"


@pytest.mark.parametrize("grey", [0, 255])
def test_exposure_ratios_use_independent_decoded_frames(tmp_path, grey):
    frames = np.concatenate(
        [helpers.flat_frames(1, grey), helpers.flat_frames(3, 128)]
    )
    episode = helpers.make_episode(tmp_path, frames)
    op = vid002_frame_exposure.FrameExposureCheck
    report = helpers.run_operator(
        op, episode, black_ratio_max=0.25, exposure_ratio_max=0.25
    )
    assert report.verdict == "pass"
    report = helpers.run_operator(op, episode)
    assert report.verdict == "fail"
    assert report.reason_code == "EXPOSURE_THRESHOLDS_EXCEEDED"
    assert report.masks[0].rle == [[0, 0]]
    obs = report.observed["cameras"][helpers.CAMERA]
    assert obs["black_frames"] == (1 if grey == 0 else 0)
    assert obs["exposure_ratio"] == 0.25
    prefix = helpers.run_operator(op, episode, max_frames=1)
    assert (
        prefix.verdict == "warn" and prefix.verification_status == "unverified"
    )
    assert prefix.masks[-1].rle == [[1, 3]]


def test_low_visibility_needs_a_rate_to_verify_duration(tmp_path, monkeypatch):
    episode = helpers.make_episode(tmp_path, helpers.flat_frames(4, 0))
    monkeypatch.setattr(common, "estimate_fps", lambda *args: None)
    report = helpers.run_operator(
        ext019_low_visibility.LowVisibilityRunCheck, episode
    )
    assert report.reason_code == "EXT_LOWVIS_DURATION_UNKNOWN"
    assert report.verification_status == "unverified"
