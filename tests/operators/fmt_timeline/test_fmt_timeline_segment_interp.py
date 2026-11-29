# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-005 and FMT-013.

FMT-005 checks segment intervals; FMT-013 checks that signals can be
interpolated.
"""

import json
import pathlib
from typing import Any

import pytest
import torch

from audition import status
from audition.operators.fmt_timeline import fmt005
from audition.operators.fmt_timeline import fmt013
from audition.tools import testing
from tests.operators.fmt_timeline import fmt_timeline_helpers as helpers


def _segments(episode_dir: pathlib.Path, payload: Any) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (episode_dir / "segments.json").write_text(text, encoding="utf-8")


class TestFmt005:
    def test_contract(self) -> None:
        assert fmt005.SegmentIntervalValidityCheck.operator_id == "FMT-005"
        testing.assert_valid_operator(fmt005.SegmentIntervalValidityCheck)

    def test_pass_half_open(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(
            episode_dir, [{"start": 0, "end": 4}, {"start": 4, "end": 10}]
        )
        report = helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        assert report.verdict == "pass" and report.validate() == []
        assert (
            report.observed["reference_length"] == 10
            and report.observed["segment_count"] == 2
        )

    def test_inclusive_end_boundary(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(
            episode_dir, {"segments": [{"start_frame": 0, "end_frame": 9}]}
        )
        report = helpers.run(
            fmt005.SegmentIntervalValidityCheck,
            episode_dir,
            inclusive_end=True,
        )
        assert report.verdict == "pass"
        _segments(episode_dir, [{"start": 0, "end": 10}])
        with pytest.raises(status.DataDefectError):
            helpers.run(
                fmt005.SegmentIntervalValidityCheck,
                episode_dir,
                inclusive_end=True,
            )

    def test_out_of_range_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(episode_dir, [{"start": 5, "end": 12}])
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        assert excinfo.value.reason_code == "FMT_SEGMENT_INTERVAL_INVALID"
        assert excinfo.value.observed["invalid"][0]["problem"] == "out_of_range"

    def test_reversed_and_empty(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(episode_dir, [{"start": 5, "end": 3}, {"start": 6, "end": 6}])
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        problems = [
            item["problem"] for item in excinfo.value.observed["invalid"]
        ]
        assert problems == ["reversed", "empty"]

    def test_empty_allowed(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(episode_dir, [{"start": 6, "end": 6}])
        report = helpers.run(
            fmt005.SegmentIntervalValidityCheck,
            episode_dir,
            allow_empty_interval=True,
        )
        assert report.verdict == "pass"

    def test_overlap_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(episode_dir, [{"start": 0, "end": 6}, {"start": 5, "end": 9}])
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        assert excinfo.value.observed["invalid"][0]["problem"] == "overlap"

    def test_reference_timeline(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=10,
            timelines={"video_cam": helpers.ts_ms(range(0, 50, 10))},
        )
        _segments(episode_dir, [{"start": 0, "end": 8}])
        with pytest.raises(status.DataDefectError):
            helpers.run(
                fmt005.SegmentIntervalValidityCheck,
                episode_dir,
                reference_timeline="video_cam",
            )

    def test_missing_reference_timeline_structured(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=10)
        _segments(episode_dir, [{"start": 0, "end": 8}])
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt005.SegmentIntervalValidityCheck,
                episode_dir,
                reference_timeline="video_cam",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"

    def test_no_segments_file_not_applicable(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        report = helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        assert (
            report.execution_status == "not_applicable"
            and report.validate() == []
        )

    def test_corrupt_segments_structured(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        _segments(episode_dir, "{broken")
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        assert excinfo.value.reason_code == "FMT_SEGMENT_INTERVAL_INVALID"

    def test_non_numeric_boundary(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        _segments(episode_dir, [{"start": "a", "end": 3}, "junk"])
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)
        problems = [
            item["problem"] for item in excinfo.value.observed["invalid"]
        ]
        assert problems == ["malformed", "malformed"]

    def test_no_reference_length_review(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        meta_path = episode_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.pop("frame_count")
        meta["signals"] = []
        meta_path.write_text(json.dumps(meta))
        _segments(episode_dir, [{"start": 0, "end": 3}])
        with pytest.raises(status.EvidenceInsufficientError):
            helpers.run(fmt005.SegmentIntervalValidityCheck, episode_dir)


class TestFmt013:
    def test_contract(self) -> None:
        operator = fmt013.InterpolationConvertibilityCheck
        assert operator.operator_id == "FMT-013"
        testing.assert_valid_operator(operator, {"signals": ["a"]})
        instance = operator({"signals": ["a", "b"]})
        assert instance.requirements().signals == ("a", "b")

    def test_pass_supported_dims(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=6,
            defects={"act7": torch.zeros(6, 7), "act14": torch.zeros(6, 14)},
        )
        report = helpers.run(
            fmt013.InterpolationConvertibilityCheck,
            episode_dir,
            signals=["act7", "act14"],
        )
        assert report.verdict == "pass" and report.validate() == []
        assert report.observed["signals"]["act14"]["shape"] == [6, 14]

    def test_unsupported_dimension(self, tmp_path: pathlib.Path) -> None:
        # The default endpose_left signal has the shape [6, 55].
        episode_dir = helpers.make_ep(tmp_path, n_frames=6)
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt013.InterpolationConvertibilityCheck,
                episode_dir,
                signals=["endpose_left"],
            )
        assert (
            excinfo.value.reason_code == "FMT_INTERPOLATION_UNSUPPORTED_SHAPE"
        )
        assert (
            excinfo.value.observed["invalid"][0]["problem"]
            == "unsupported_dimension"
        )

    def test_empty_dimension_list_skips_check(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=6)
        report = helpers.run(
            fmt013.InterpolationConvertibilityCheck,
            episode_dir,
            signals=["endpose_left"],
            supported_action_dimensions=[],
        )
        assert report.verdict == "pass"

    def test_non_2d(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=6,
            defects={"a1d": torch.zeros(6), "a3d": torch.zeros(6, 2, 7)},
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt013.InterpolationConvertibilityCheck,
                episode_dir,
                signals=["a1d", "a3d"],
                supported_action_dimensions=[],
            )
        problems = [
            item["problem"] for item in excinfo.value.observed["invalid"]
        ]
        assert problems == ["not_2d", "not_2d"]
        # With verify_2d_tensor disabled a 1-D signal is treated as [T, 1];
        # a 3-D signal is still rejected.
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt013.InterpolationConvertibilityCheck,
                episode_dir,
                signals=["a1d", "a3d"],
                supported_action_dimensions=[],
                verify_2d_tensor=False,
            )
        rejected = [
            item["signal"] for item in excinfo.value.observed["invalid"]
        ]
        assert rejected == ["a3d"]

    def test_too_few_frames(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, n_frames=6, defects={"one": torch.zeros(1, 7)}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt013.InterpolationConvertibilityCheck,
                episode_dir,
                signals=["one"],
            )
        assert (
            excinfo.value.observed["invalid"][0]["problem"] == "too_few_frames"
        )

    def test_missing_signal_structured(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path, n_frames=6)
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt013.InterpolationConvertibilityCheck,
                episode_dir,
                signals=["nope"],
            )
        assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"


def test_selected_segment_key_controls_the_checked_intervals(tmp_path):
    episode = helpers.make_ep(tmp_path, n_frames=3)
    _segments(episode, {"fine": [{"start": 0, "end": 4}], "segments": []})
    with pytest.raises(status.DataDefectError) as error:
        helpers.run(
            fmt005.SegmentIntervalValidityCheck, episode, segments_key="fine"
        )
    assert error.value.reason_code == "FMT_SEGMENT_INTERVAL_INVALID"
    assert error.value.observed["segment_count"] == 1
