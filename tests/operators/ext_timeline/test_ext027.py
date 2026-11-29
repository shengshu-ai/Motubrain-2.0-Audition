# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-027, multi-stream time coverage and start offset."""

import pathlib
from typing import Any

import pytest

from audition import reporting
from audition import status
from audition.operators.ext_timeline import ext027
from audition.tools import testing
from tests.operators.ext_timeline import helpers

_STREAMS = ("state", "video_cam")


def _run(episode: pathlib.Path, **params: Any) -> reporting.OperatorReport:
    """Evaluates EXT-027 on an episode."""
    return helpers.run(ext027.MultiStreamCoverageCheck, episode, **params)


def _episode(tmp_path: pathlib.Path) -> pathlib.Path:
    """Builds an episode whose video starts later and ends earlier.

    The `state` stream spans 0 to 1000 ms and `video_cam` spans 100 to
    900 ms, both at 100 Hz.
    """
    return helpers.make_episode(
        tmp_path,
        {
            "state": helpers.uniform_ms(101, 10.0),
            "video_cam": helpers.uniform_ms(81, 10.0, start_ms=100),
        },
    )


def test_contract() -> None:
    testing.assert_valid_operator(
        ext027.MultiStreamCoverageCheck, {"streams": list(_STREAMS)}
    )


def test_pass_reports_offsets_and_audit_masks(tmp_path: pathlib.Path) -> None:
    report = _run(_episode(tmp_path), streams=list(_STREAMS))
    assert report.verdict == "pass"
    observed = report.observed
    assert observed["coverage_ratio"] == pytest.approx(0.8)
    video = observed["streams"]["video_cam"]
    assert video["start_offset_ms"] == pytest.approx(100)
    assert video["tail_gap_ms"] == pytest.approx(100)
    masks = {mask.mask_id: mask for mask in report.masks}
    mask = masks["ext027_outside_common_state"]
    assert mask.rle == [[0, 9], [91, 100]]
    assert mask.usage == "audit"


def test_coverage_insufficient_fail(tmp_path: pathlib.Path) -> None:
    report = _run(
        _episode(tmp_path),
        streams=list(_STREAMS),
        min_common_coverage_ratio=0.9,
    )
    assert report.verdict == "fail"
    assert report.reason_code == "EXT_STREAM_COVERAGE_INSUFFICIENT"


def test_start_and_tail_exceeded(tmp_path: pathlib.Path) -> None:
    report = _run(
        _episode(tmp_path),
        streams=list(_STREAMS),
        max_start_offset_ms=50,
        max_tail_gap_ms=50,
    )
    assert report.verdict == "fail"
    assert report.reason_code == "EXT_STREAM_START_OFFSET_EXCEEDED"
    assert [failure.reason_code for failure in report.failures] == [
        "EXT_STREAM_START_OFFSET_EXCEEDED",
        "EXT_STREAM_TAIL_GAP_EXCEEDED",
    ]
    within_limits = _run(
        _episode(tmp_path / "b"),
        streams=list(_STREAMS),
        max_start_offset_ms=150,
        max_tail_gap_ms=150,
    )
    assert within_limits.verdict == "pass"


def test_reference_stream_denominator(tmp_path: pathlib.Path) -> None:
    report = _run(
        _episode(tmp_path),
        streams=list(_STREAMS),
        reference_stream="video_cam",
    )
    assert report.observed["coverage_ratio"] == pytest.approx(1.0)
    assert report.observed["denominator"]["kind"] == "reference:video_cam"


def test_no_common_coverage_fail(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(
        tmp_path,
        {"a": helpers.ts_ms([0, 10, 20]), "b": helpers.ts_ms([30, 40])},
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(episode, streams=["a", "b"])
    assert excinfo.value.reason_code == "EXT_STREAM_NO_COMMON_COVERAGE"


def test_missing_stream(tmp_path: pathlib.Path) -> None:
    episode = helpers.make_episode(tmp_path, {"a": helpers.ts_ms([0, 10, 20])})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(episode, streams=["a", "b"])
    assert excinfo.value.reason_code == "EXT_TIMELINE_MISSING"
