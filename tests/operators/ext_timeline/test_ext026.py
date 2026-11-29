# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-026, the actual sampling frequency check."""

import pathlib
from typing import Any

import pytest

from audition import reporting
from audition import status
from audition.operators.ext_timeline import ext026
from audition.tools import testing
from tests.operators.ext_timeline import helpers


def _run(episode: pathlib.Path, **params: Any) -> reporting.OperatorReport:
    """Evaluates EXT-026 on an episode."""
    return helpers.run(ext026.ActualSamplingFrequencyCheck, episode, **params)


def test_contract() -> None:
    testing.assert_valid_operator(
        ext026.ActualSamplingFrequencyCheck, {"expected_hz": {"imu": 200.0}}
    )


def test_pass_multi_rate(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(
        tmp_path,
        {
            "imu": helpers.uniform_ms(200, 5.0),
            "video_cam": helpers.uniform_ms(30, 33.333),
        },
    )
    report = _run(episode, expected_hz={"imu": 200.0, "video_cam": 30.0})
    assert report.verdict == "pass"
    assert report.observed["streams"]["imu"]["mean_hz"] == pytest.approx(200.0)
    assert report.observed["rate_ratios"]["video_cam"][
        "expected"
    ] == pytest.approx(0.15)
    assert not report.masks


def test_period_mismatch_fail(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(
        tmp_path, {"imu": helpers.uniform_ms(100, 6.0)}
    )
    report = _run(episode, expected_hz={"imu": 200.0})
    assert report.verdict == "fail"
    assert report.reason_code == "EXT_FREQUENCY_MISMATCH"
    codes = {failure.reason_code for failure in report.failures}
    assert codes == {"EXT_FREQUENCY_MISMATCH", "EXT_PERIOD_MISMATCH"}


def test_gaps_lower_frequency_but_not_period(tmp_path: pathlib.Path) -> None:
    offsets_ms = [i * 5.0 for i in range(50)] + [
        i * 5.0 for i in range(80, 130)
    ]
    episode = helpers.make_episode(tmp_path, {"imu": helpers.ts_ms(offsets_ms)})
    report = _run(episode, expected_hz={"imu": 200.0})
    assert report.verdict == "fail"
    assert report.reason_code == "EXT_FREQUENCY_MISMATCH"
    assert [failure.reason_code for failure in report.failures] == [
        "EXT_FREQUENCY_MISMATCH"
    ]
    assert report.masks[0].rle == [[50, 50]]
    assert report.masks[0].usage == "audit"


def test_tolerance_parameterized(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(
        tmp_path, {"imu": helpers.uniform_ms(100, 5.2)}
    )
    assert _run(episode, expected_hz={"imu": 200.0}).verdict == "pass"
    report = _run(
        episode,
        expected_hz={"imu": 200.0},
        frequency_tolerance_ratio=0.01,
        period_tolerance_ratio=0.01,
    )
    assert report.verdict == "fail"


def test_bad_inputs(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(tmp_path, {"imu": helpers.ts_ms([0])})
    with pytest.raises(ValueError):
        _run(episode, expected_hz={"imu": 0})
    with pytest.raises(status.EvidenceInsufficientError):
        _run(episode, expected_hz={"imu": 200})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(episode, expected_hz={"nope": 200})
    assert excinfo.value.reason_code == "EXT_TIMELINE_MISSING"
