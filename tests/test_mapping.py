# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for nearest-neighbour index mapping.

Covers the identity mapping, coverage gaps, repeated source frames, source
jumps, an empty source and the rejection of decreasing timestamps.
"""

import pytest

from audition import status
from audition.formats import mapping


def test_identity_mapping() -> None:
    result = mapping.nearest_index_mapping(
        "m",
        "video",
        "state",
        [0, 40, 80, 120, 160],
        [0, 40, 80, 120, 160],
        tol_ns=10,
    )
    assert result.intervals == [{"source": [0, 4], "target": [0, 4]}]
    assert result.coverage_gaps == []
    assert result.max_time_error_ns == 0


def test_gap_run_and_survivor() -> None:
    # target[1] and target[2] are far beyond the tolerance, so the
    # consecutive gaps are merged into one closed interval.
    result = mapping.nearest_index_mapping(
        "m", "video", "state", [0, 40, 80], [0, 200, 240], tol_ns=20
    )
    assert result.coverage_gaps == [[1, 2]]
    assert result.intervals == [{"source": [0, 0], "target": [0, 0]}]
    assert result.max_time_error_ns == 160


def test_repeated_source_frame_split_intervals() -> None:
    # target[1] hits the same video frame, so the source index stays at 0
    # within the interval. target[2] exceeds the tolerance and becomes a
    # gap. target[3] hits source[1] and starts a new interval.
    result = mapping.nearest_index_mapping(
        "m", "video", "state", [0, 100], [0, 20, 40, 100], tol_ns=30
    )
    assert result.intervals == [
        {"source": [0, 0], "target": [0, 1]},
        {"source": [1, 1], "target": [3, 3]},
    ]
    assert result.coverage_gaps == [[2, 2]]


def test_source_jump_starts_new_interval() -> None:
    result = mapping.nearest_index_mapping(
        "m", "video", "state", [0, 40, 80, 120], [10, 90], tol_ns=15
    )
    assert result.intervals == [
        {"source": [0, 0], "target": [0, 0]},
        {"source": [2, 2], "target": [1, 1]},
    ]


def test_empty_source_all_gap() -> None:
    result = mapping.nearest_index_mapping(
        "m", "video", "state", [], [0, 10], tol_ns=5
    )
    assert result.intervals == []
    assert result.coverage_gaps == [[0, 1]]


def test_unsorted_input_rejected() -> None:
    with pytest.raises(status.DataDefectError, match="not non-decreasing"):
        mapping.nearest_index_mapping("m", "a", "b", [3, 1], [0, 1], tol_ns=1)
    with pytest.raises(status.DataDefectError, match="not non-decreasing"):
        mapping.nearest_index_mapping("m", "a", "b", [0, 1], [5, 2], tol_ns=1)
