# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-009 and FMT-010.

FMT-009 checks the completeness of the alignment inputs; FMT-010 checks the
validity of timestamp sequences.
"""

import json
import pathlib

import pytest

from audition import status
from audition.operators.fmt_timeline import fmt009
from audition.operators.fmt_timeline import fmt010
from audition.tools import testing
from tests.operators.fmt_timeline import fmt_timeline_helpers as helpers


class TestFmt010:
    def test_contract(self) -> None:
        operator = fmt010.TimestampMonotonicityCheck
        assert operator.operator_id == "FMT-010"
        assert operator.stage == "post_convert"
        assert operator.supported_formats == ("mbdf",)
        testing.assert_valid_operator(operator)

    def test_pass_strictly_increasing_keeps_epoch_origin(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            timelines={
                "state": helpers.ts_ms(range(0, 100, 10)),
                "video_cam": helpers.ts_ms(range(0, 100, 33)),
            },
        )
        report = helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.validate() == []
        state = report.observed["timelines"]["state"]
        # The origin stays in epoch nanoseconds; it is not reset to zero.
        assert state["first_ns"] == helpers.T0 and state["count"] == 10

    def test_duplicate_timestamp_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10, 10, 20])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_NON_MONOTONIC"
        violations = excinfo.value.observed["violations"]["state"]
        assert (
            violations["duplicate_positions"] == [2]
            and violations["backward_positions"] == []
        )

    def test_duplicate_allowed_when_non_strict(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10, 10, 20])}
        )
        report = helpers.run(
            fmt010.TimestampMonotonicityCheck,
            episode_dir,
            strictly_monotonic=False,
        )
        assert report.verdict == "pass"

    def test_backward_jump_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10, 20, 5, 30])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt010.TimestampMonotonicityCheck,
                episode_dir,
                strictly_monotonic=False,
            )
        assert excinfo.value.observed["violations"]["state"][
            "backward_positions"
        ] == [3]

    def test_monotonic_decreasing_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([40, 30, 20, 10])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        violations = excinfo.value.observed["violations"]["state"]
        assert violations["backward_positions"] == [1, 2, 3]

    def test_insufficient_points(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt010.TimestampMonotonicityCheck,
                episode_dir,
                min_points_for_interpolation=2,
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INSUFFICIENT_POINTS"

    def test_explicit_missing_timeline_is_structured(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt010.TimestampMonotonicityCheck,
                episode_dir,
                timelines=["nope"],
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"

    def test_corrupt_json_is_structured(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        helpers.write_timeline(episode_dir, "state", [1, 2], raw="{not json")
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"

    def test_non_numeric_values_structured(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        helpers.write_timeline(
            episode_dir,
            "state",
            [1, 2],
            raw={"unit": "ns", "timestamp_ns": [1, "x"]},
        )
        with pytest.raises(status.DataDefectError):
            helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)

    def test_unit_scaling_ms(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        helpers.write_timeline(episode_dir, "state", [0, 1.5, 3.0], unit="ms")
        report = helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        last_ns = report.observed["timelines"]["state"]["last_ns"]
        assert last_ns == 3 * helpers.MS

    def test_no_timelines_not_applicable(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(tmp_path)
        report = helpers.run(fmt010.TimestampMonotonicityCheck, episode_dir)
        assert report.execution_status == "not_applicable"
        assert report.validate() == []


class TestFmt009:
    def test_contract(self) -> None:
        operator = fmt009.TimestampAlignmentInputCheck
        assert operator.operator_id == "FMT-009"
        testing.assert_valid_operator(operator, {"master_stream": "state"})
        assert "master_stream" in operator.params_spec()["required"]

    def test_requirements_declare_timelines(self) -> None:
        operator = fmt009.TimestampAlignmentInputCheck(
            {
                "master_stream": "state",
                "required_aligned_streams": ["video_cam"],
            }
        )
        assert operator.requirements().timelines == ("state", "video_cam")

    def test_pass_with_signal_length_bound(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=5,
            timelines={
                "state": helpers.ts_ms([0, 10, 20, 30, 40]),
                "video_cam": helpers.ts_ms([0, 33, 66]),
            },
            signal_specs={"endpose_left": {"frame": "state"}},
        )
        report = helpers.run(
            fmt009.TimestampAlignmentInputCheck,
            episode_dir,
            master_stream="state",
            required_aligned_streams=["video_cam"],
        )
        assert report.verdict == "pass" and report.validate() == []
        assert report.observed["streams"]["state"]["bound_signals"] == {
            "endpose_left": 5
        }

    def test_missing_aligned_stream_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10])}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt009.TimestampAlignmentInputCheck,
                episode_dir,
                master_stream="state",
                required_aligned_streams=["video_cam"],
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"
        assert excinfo.value.observed["missing_streams"] == ["video_cam"]

    def test_empty_timeline_counts_as_missing(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(tmp_path, timelines={"state": []})
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt009.TimestampAlignmentInputCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_INPUT_MISSING"

    def test_signal_length_mismatch_fails(self, tmp_path: pathlib.Path) -> None:
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=5,
            timelines={"state": helpers.ts_ms([0, 10, 20])},
            signal_specs={"endpose_left": {"frame": "state"}},
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt009.TimestampAlignmentInputCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_LENGTH_MISMATCH"
        assert (
            excinfo.value.observed["length_mismatches"][0]["signal"]
            == "endpose_left"
        )

    def test_manifest_declared_length_mismatch(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = helpers.make_ep(
            tmp_path, timelines={"state": helpers.ts_ms([0, 10, 20])}
        )
        manifest_path = episode_dir / "quality_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["timelines"]["state"]["length"] = 7
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(status.DataDefectError) as excinfo:
            helpers.run(
                fmt009.TimestampAlignmentInputCheck,
                episode_dir,
                master_stream="state",
            )
        assert excinfo.value.reason_code == "FMT_TIMESTAMP_LENGTH_MISMATCH"

    def test_missing_signal_tensor_does_not_crash(
        self, tmp_path: pathlib.Path
    ) -> None:
        # A signal that the metadata declares but state.pt lacks is recorded
        # and skipped instead of raising a bare exception; FLT-001 judges
        # missing assets.
        episode_dir = helpers.make_ep(
            tmp_path,
            n_frames=3,
            timelines={"state": helpers.ts_ms([0, 10, 20])},
            signal_specs={"ghost": {"frame": "state"}},
        )
        report = helpers.run(
            fmt009.TimestampAlignmentInputCheck,
            episode_dir,
            master_stream="state",
        )
        assert report.verdict == "pass"
        unreadable = report.observed["streams"]["state"]["unreadable_signals"]
        assert unreadable == ["ghost"]
