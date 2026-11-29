# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-011 (common time range of several sources)."""

import pathlib

import pytest

from audition import status
from audition.operators.fmt_timeline import fmt011
from audition.tools import testing
from tests.operators.fmt_timeline import fmt_timeline_helpers as helpers

# 20 frames, 10 ms apart.
MASTER = helpers.ts_ms(range(0, 200, 10))


class TestFmt011:
    def test_contract(self) -> None:
        assert fmt011.MultiSourceCommonTimeRangeCheck.operator_id == "FMT-011"
        testing.assert_valid_operator(
            fmt011.MultiSourceCommonTimeRangeCheck, {"master_stream": "state"}
        )

    def test_pass_overlap(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": MASTER,
                "video_cam": helpers.ts_ms(range(50, 400, 33)),
            },
        )
        report = helpers.run(
            fmt011.MultiSourceCommonTimeRangeCheck,
            episode_dir,
            master_stream="state",
        )
        assert report.verdict == "pass" and report.validate() == []
        assert report.observed["overlap_ms"] == pytest.approx(140.0)
        assert report.observed["master_frames_in_overlap"] == 15

    def test_disjoint_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": MASTER,
                "video_cam": helpers.ts_ms(range(500, 900, 33)),
            },
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt011.MultiSourceCommonTimeRangeCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMELINE_NO_OVERLAP"

    def test_short_overlap_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": MASTER,
                "video_cam": helpers.ts_ms([150, 180, 210]),
            },
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt011.MultiSourceCommonTimeRangeCheck,
                episode_dir,
                master_stream="state",
                min_overlap_duration_ms=100.0,
            )
        assert excinfo.value.observed["overlap_ms"] == pytest.approx(40.0)
        report = helpers.run(
            fmt011.MultiSourceCommonTimeRangeCheck,
            episode_dir,
            master_stream="state",
            min_overlap_duration_ms=10.0,
        )
        assert report.verdict == "pass"

    def test_master_without_frames_in_overlap(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": helpers.ts_ms([0, 1000]),
                "video_cam": helpers.ts_ms(range(200, 600, 20)),
            },
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt011.MultiSourceCommonTimeRangeCheck,
                episode_dir,
                master_stream="state",
                min_overlap_duration_ms=0.0,
            )
        assert excinfo.value.reason_code == "FMT_TIMELINE_NO_OVERLAP"
        report = helpers.run(
            fmt011.MultiSourceCommonTimeRangeCheck,
            episode_dir,
            master_stream="state",
            min_overlap_duration_ms=0.0,
            require_master_in_overlap=False,
        )
        assert report.verdict == "pass"

    def test_non_monotonic_input_structured(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": helpers.ts_ms([0, 20, 10]),
                "video_cam": helpers.ts_ms([0, 30]),
            },
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt011.MultiSourceCommonTimeRangeCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_NON_MONOTONIC"

    def test_missing_master_structured(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"video_cam": helpers.ts_ms([0, 30])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt011.MultiSourceCommonTimeRangeCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"
