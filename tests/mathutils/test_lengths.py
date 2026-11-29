# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the length tolerance and alignment helpers."""

import numpy as np
import pytest

from audition.mathutils import lengths


def test_default_and_spec() -> None:
    assert lengths.DEFAULT_LENGTH_TOLERANCE_RATIO == 3e-4
    assert lengths.LENGTH_TOLERANCE_PARAM_SPEC == {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
        "default": 3e-4,
    }


def test_spread_ratio() -> None:
    assert lengths.length_spread_ratio([20188, 20185]) == pytest.approx(
        3 / 20188
    )
    assert lengths.length_spread_ratio([5, 5]) == 0.0
    assert lengths.length_spread_ratio([0, 0]) == 0.0
    assert lengths.length_spread_ratio([]) == 0.0


def test_align_within_tolerance() -> None:
    common, ratio = lengths.align_lengths({"a": 20188, "b": 20185})
    assert common == 20185 and ratio == pytest.approx(1.486e-4, rel=1e-3)


def test_align_exceeds_tolerance() -> None:
    common, ratio = lengths.align_lengths({"a": 1000, "b": 990})
    assert common is None and ratio == pytest.approx(0.01)


def test_align_zero_tolerance_strict() -> None:
    assert lengths.align_lengths({"a": 20188, "b": 20185}, 0)[0] is None
    assert lengths.align_lengths({"a": 7, "b": 7}, 0) == (7, 0.0)


def test_align_boundary_inclusive() -> None:
    # A spread of exactly 3e-4 is still accepted.
    assert lengths.align_lengths({"a": 10000, "b": 9997})[0] == 9997
    assert lengths.align_lengths({"a": 10000, "b": 9996})[0] is None


def test_record() -> None:
    record = lengths.length_alignment_record(
        {"a": 20188, "b": 20185}, 3 / 20188, 3e-4, 20185
    )
    assert record == {
        "lengths": {"a": 20188, "b": 20185},
        "ratio": 3 / 20188,
        "tolerance": 3e-4,
        "truncated_to": 20185,
    }
    equal = lengths.length_alignment_record({"a": 5, "b": 5}, 0.0, 3e-4, 5)
    assert equal["truncated_to"] is None


def test_pad_mask() -> None:
    padded = lengths.pad_mask(np.array([True, False, True]), 5)
    assert padded.tolist() == [True, False, True, False, False]
    assert lengths.pad_mask(np.array([True]), 1).tolist() == [True]


def test_align_by_timestamps_common_window_and_nearest() -> None:
    # Stream a runs at 250 Hz from 0; stream b starts 12 ms later.
    a = np.arange(0, 1000, 4) * 1_000_000
    b = (np.arange(0, 1000, 4) + 12) * 1_000_000
    result = lengths.align_by_timestamps({"a": a, "b": b}, "a")
    assert result["ok"] and result["window_ns"] == [12_000_000, int(a[-1])]
    # The first sample of a inside the window is the one at 12 ms.
    assert result["ref_index"][0] == 3
    assert np.all(
        np.abs(b[result["index"]["b"]] - a[result["ref_index"]]) <= 2_000_000
    )


def test_align_by_timestamps_rejects_large_count_spread() -> None:
    # Stream b covers the same period with only half of the samples.
    a = np.arange(10_000) * 4_000_000
    b = np.arange(0, 10_000, 2) * 4_000_000
    assert lengths.align_by_timestamps({"a": a, "b": b}, "a")["ok"] is False
