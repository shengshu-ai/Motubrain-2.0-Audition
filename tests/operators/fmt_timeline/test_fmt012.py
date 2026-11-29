# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Checks frame-level temporal support in the delivered timelines."""

import pytest

from audition import status
from audition.operators.fmt_timeline import fmt012
from tests.operators.fmt_timeline import fmt_timeline_helpers as helpers


def run(tmp_path, ref, other, limit, **kwargs):
    episode = helpers.make_ep(
        tmp_path,
        timelines={
            "state": helpers.ts_ms(ref),
            "video_cam": helpers.ts_ms(other),
        },
    )
    return helpers.run(
        fmt012.AlignmentToleranceInteriorGapCheck,
        episode,
        master_stream="state",
        tolerance_ms={"video_cam": limit},
        **kwargs,
    )


def test_nearest_alignment_reports_interior_master_position(tmp_path):
    with pytest.raises(status.DataDefectError) as info:
        run(tmp_path, [0, 10, 20, 30, 40], [0, 10, 30, 40], 9)
    assert info.value.reason_code == "FMT_ALIGNMENT_INTERIOR_GAP"
    assert info.value.observed["interior_bad_positions"] == [2]


def test_nearest_alignment_marks_frames_outside_the_overlap(tmp_path):
    report = run(tmp_path, [0, 10, 20, 30], [10, 20, 30], 0)
    assert report.validate() == [] and report.verdict == "pass"
    assert report.observed["frames"]["kept_master_range"] == [1, 3]
    assert report.masks[0].rle == [[0, 0]]


def test_interpolation_checks_bracket_width(tmp_path):
    with pytest.raises(status.DataDefectError) as info:
        run(
            tmp_path,
            [0, 10, 20, 30, 40],
            [0, 10, 30, 40],
            10,
            interpolate_streams=["video_cam"],
        )
    assert info.value.reason_code == "FMT_ALIGNMENT_INTERIOR_GAP"


def test_can_disallow_out_of_tolerance_edge_frames(tmp_path):
    with pytest.raises(status.DataDefectError) as info:
        run(tmp_path, [10, 20, 30], [0, 20, 30], 1, allow_tail_drop=False)
    assert info.value.reason_code == "FMT_ALIGNMENT_EDGE_TRIM_DISALLOWED"
