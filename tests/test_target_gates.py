# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for time-based mask projection and per-target quality gates.

Projection uses the declared time support of every sample and never an index
ratio.
"""

from collections.abc import Callable
from typing import Any

import pytest

from audition import reporting
from audition import status
from audition.quality import temporal_masks

MS = 1_000_000
VIDEO_AXIS = {"timeline_id": "video", "domain": "video_frame"}

_ProjectMask = Callable[..., reporting.MaskEvidence]


class TimestampView:
    """View that serves a ``state`` and a ``video`` timeline."""

    def __init__(
        self,
        state_ms: list[int],
        video_ms: list[int],
        *,
        state_clock: str = "sensor",
        video_clock: str = "sensor",
    ) -> None:
        self.axes = {
            "state": {
                "timeline_id": "state",
                "clock_id": state_clock,
                "unit": "ns",
                "timestamp_ns": [value * MS for value in state_ms],
            },
            "video": {
                "timeline_id": "video",
                "clock_id": video_clock,
                "unit": "ns",
                "timestamp_ns": [value * MS for value in video_ms],
            },
        }

    def load_timestamps(self, timeline: str) -> dict[str, Any]:
        return self.axes[timeline]


@pytest.fixture
def project_mask() -> _ProjectMask:
    """Returns the function under test."""
    return temporal_masks.project_mask


def _mask(length: int, rle: list[list[int]]) -> reporting.MaskEvidence:
    return reporting.MaskEvidence(
        mask_id="action-defect",
        asset_id="joint_position",
        domain="state_frame",
        timeline_id="state",
        time_base="frame_index",
        length=length,
        usage="defect",
        denominator_ref=reporting.full_axis_denominator("state"),
        rle=rle,
        participates_in_gate=True,
        affected_targets=["action"],
    )


def test_250hz_defect_projects_to_both_overlapping_30hz_frames(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(list(range(0, 44, 4)), [0, 33, 66])
    # Sample 8 covers [32, 36) ms and straddles the video boundary at 33 ms.
    source = _mask(11, [[8, 8]])
    projected = project_mask(
        view,
        source,
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 4 * MS},
            "video": {"sample_duration_ns": 33 * MS},
        },
    )
    assert projected.validate() == []
    assert projected.rle == [[0, 1]]
    assert projected.length == 3
    assert projected.timeline_id == "video"
    assert projected.domain == "video_frame"
    assert projected.denominator_ref == reporting.full_axis_denominator("video")
    assert projected.affected_targets == ["action"]
    assert (
        projected.usage == "defect" and projected.participates_in_gate is True
    )
    assert source.rle == [[8, 8]] and source.timeline_id == "state"


def test_irregular_samples_do_not_fill_the_acquisition_gap_or_use_length_ratios(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView([0, 10, 100], [0, 20, 40, 60, 80, 100])
    # The defective observation occupies [10, 15), not the whole [10, 100)
    # gap.
    projected = project_mask(
        view,
        _mask(3, [[1, 1]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 5 * MS},
            "video": {"sample_duration_ns": 20 * MS},
        },
    )
    assert projected.rle == [[0, 0]]


def test_adjacent_half_open_supports_do_not_count_boundary_touch_as_overlap(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView([0, 10, 20], [0, 10, 20])
    projected = project_mask(
        view,
        _mask(3, [[1, 1]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 10 * MS},
            "video": {"sample_duration_ns": 10 * MS},
        },
    )
    assert projected.rle == [[1, 1]]


def test_overlap_ratio_is_measured_against_the_target_sample_support(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(list(range(0, 44, 4)), [0, 33, 66])
    projected = project_mask(
        view,
        _mask(11, [[8, 8]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 4 * MS},
            "video": {"sample_duration_ns": 33 * MS},
        },
        overlap_ratio=0.05,
    )
    # An overlap of 1/33 fails the 5% ratio; an overlap of 3/33 meets it.
    assert projected.rle == [[1, 1]]


def test_different_clocks_require_a_declared_mapping_even_when_numbers_match(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(
        [0, 10, 20], [0, 10, 20], state_clock="robot", video_clock="camera"
    )
    with pytest.raises(status.EvidenceInsufficientError):
        project_mask(
            view,
            _mask(3, [[1, 1]]),
            VIDEO_AXIS,
            axis_support={
                "state": {"sample_duration_ns": 10 * MS},
                "video": {"sample_duration_ns": 10 * MS},
            },
            clock_maps={},
        )


def test_explicit_clock_offset_maps_supported_intervals_within_its_valid_range(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(
        [0, 10, 20], [100, 110, 120], state_clock="robot", video_clock="camera"
    )
    projected = project_mask(
        view,
        _mask(3, [[1, 1]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 10 * MS},
            "video": {"sample_duration_ns": 10 * MS},
        },
        clock_maps={
            "state": {
                "source_clock": "robot",
                "target_clock": "camera",
                "offset_ns": 100 * MS,
                "scale": 1,
                "max_error_ns": 0,
                "max_allowed_error_ns": 0,
                "valid_range_ns": [0, 30 * MS],
            }
        },
    )
    assert projected.rle == [[1, 1]]
    assert projected.affected_targets == ["action"]


def test_clock_mapping_cannot_be_extrapolated_beyond_its_declared_range(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(
        [0, 10, 20], [100, 110, 120], state_clock="robot", video_clock="camera"
    )
    with pytest.raises(status.EvidenceInsufficientError):
        project_mask(
            view,
            _mask(3, [[2, 2]]),
            VIDEO_AXIS,
            axis_support={
                "state": {"sample_duration_ns": 10 * MS},
                "video": {"sample_duration_ns": 10 * MS},
            },
            clock_maps={
                "state": {
                    "source_clock": "robot",
                    "target_clock": "camera",
                    "offset_ns": 100 * MS,
                    "scale": 1,
                    "max_error_ns": 0,
                    "max_allowed_error_ns": 0,
                    "valid_range_ns": [0, 15 * MS],
                }
            },
        )


@pytest.mark.parametrize("undeclared_axis", ["state", "video"])
def test_unknown_last_sample_support_is_not_inferred_from_previous_spacing(
    project_mask: _ProjectMask, undeclared_axis: str
) -> None:
    view = TimestampView([0, 10, 20], [0, 10, 20])
    support = {
        "state": {"sample_duration_ns": 10 * MS},
        "video": {"sample_duration_ns": 10 * MS},
    }
    support[undeclared_axis] = {}
    with pytest.raises(status.EvidenceInsufficientError):
        project_mask(view, _mask(3, [[2, 2]]), VIDEO_AXIS, axis_support=support)


def test_explicit_last_sample_duration_provides_the_final_interval(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView([0, 10, 20], [0, 10, 20])
    projected = project_mask(
        view,
        _mask(3, [[2, 2]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"last_duration_ns": 5 * MS},
            "video": {"last_duration_ns": 10 * MS},
        },
    )
    assert projected.rle == [[2, 2]]


def test_same_axis_projection_still_requires_declared_last_sample_support(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView([0, 10, 20], [0, 10, 20])
    with pytest.raises(status.EvidenceInsufficientError):
        project_mask(
            view,
            _mask(3, [[2, 2]]),
            {"timeline_id": "state", "domain": "state_frame"},
            axis_support={},
        )


def test_projection_flags_unobserved_target_support_instead_of_filling_it_clean(
    project_mask: _ProjectMask,
) -> None:
    view = TimestampView(list(range(0, 40, 4)), [0, 33, 66])
    projected = project_mask(
        view,
        _mask(10, [[0, 0]]),
        VIDEO_AXIS,
        axis_support={
            "state": {"sample_duration_ns": 4 * MS},
            "video": {"sample_duration_ns": [33 * MS, 33 * MS, 34 * MS]},
        },
    )
    assert projected.rle == [[0, 0]]
    assert projected.projection_coverage["coverage_ratio"] == pytest.approx(0.4)
    # Frame 1 is only partially observed; frame 2 has no source coverage.
    assert projected.projection_coverage["uncovered_target_frames"] == [[1, 2]]


@pytest.mark.parametrize(("limit", "expected"), [(0.5, "pass"), (0.25, "fail")])
def test_target_gate_applies_inclusive_duration_threshold(limit, expected):
    from audition import protocols
    from audition.quality import target_gates

    view = TimestampView([0, 10, 20, 30], [0, 10, 20, 30])
    context = protocols.EvaluationContext(params={}, view=view)
    config = {
        "targets": {"action": VIDEO_AXIS},
        "axis_support": {
            name: {"sample_duration_ns": 10 * MS} for name in ("state", "video")
        },
        "max_invalid_ratio": limit,
    }
    item = reporting.OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="review",
        masks=[_mask(4, [[1, 1]])],
    )
    result = target_gates.target_gate_report(
        context, config, [("motion", item)]
    )
    assert result.verdict == expected
    assert result.observed["targets"]["action"][
        "invalid_ratio"
    ] == pytest.approx(0.25)
    assert result.verification_status == "complete"
    assert result.details["merged_masks"][0]["rle"] == [[1, 1]]


def test_target_gate_reports_missing_mask_and_time_support():
    from audition import protocols
    from audition.quality import target_gates

    ctx = protocols.EvaluationContext(params={}, view=TimestampView([0], [0]))
    result = target_gates.target_gate_report(
        ctx, {"targets": {"action": VIDEO_AXIS}}, []
    )
    assert result.verdict == "warn"
    assert result.verification_status == "unverified"
    reasons = {issue["reason"] for issue in result.details["issues"]}
    assert {"no_verified_mask_sources", "gate_threshold_undeclared"} <= reasons


def test_unobserved_time_keeps_target_measurement_partial():
    from audition import protocols
    from audition.quality import target_gates

    # The state only covers the first video frame, and the two video
    # frames have a gap. Neither unobserved interval is verified clean.
    ctx = protocols.EvaluationContext(
        params={}, view=TimestampView([0], [0, 20])
    )
    config = {
        "targets": {"action": VIDEO_AXIS},
        "axis_support": {
            key: {"sample_duration_ns": 10 * MS} for key in ("state", "video")
        },
        "max_invalid_ratio": 1,
    }
    item = reporting.OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="review",
        masks=[_mask(1, [[0, 0]])],
    )
    result = target_gates.target_gate_report(ctx, config, [("motion", item)])
    assert result.verdict == "warn"
    assert result.verification_status == "partial"
    assert {issue["reason"] for issue in result.details["issues"]} == {
        "source_coverage_incomplete",
        "target_time_support_has_gaps",
    }
