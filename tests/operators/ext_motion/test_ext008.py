# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-008, the gripper spike and range check."""

import pathlib

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition.operators.ext_motion import ext008
from audition.operators.ext_motion import reasons
from audition.tools import testing
from tests.operators.ext_motion import helpers

Check = ext008.GripperSpikeRangeCheck

N_FRAMES = 200
FRAME_INTERVAL_S = 0.02
GRIPPERS = {"left": "g"}


def _ctx(
    tmp_path: pathlib.Path, opening: np.ndarray
) -> protocols.EvaluationContext:
    return helpers.make_ctx(
        tmp_path,
        {"g": opening[:, None]},
        timelines={"state": np.arange(N_FRAMES) * FRAME_INTERVAL_S},
    )


def _continuous() -> np.ndarray:
    phase = np.arange(N_FRAMES) * FRAME_INTERVAL_S * 2
    return 0.04 * (0.5 + 0.5 * np.sin(phase))


def _binary() -> np.ndarray:
    return (np.arange(N_FRAMES) > 100).astype(float)


def test_contract() -> None:
    testing.assert_valid_operator(Check, {"grippers": GRIPPERS})


def test_pass(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "range_min": 0.0, "range_max": 0.04},
        _ctx(tmp_path, _continuous()),
    )
    assert report.verdict == "pass"
    assert report.details["per_side"][0]["saturated_high_ratio"] >= 0


def test_out_of_range_fail(tmp_path: pathlib.Path) -> None:
    opening = _continuous()
    opening[50:55] = 0.08
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "range_min": 0.0, "range_max": 0.04},
        _ctx(tmp_path, opening),
    )
    assert report.verdict == "fail"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_OUT_OF_RANGE
    defect = next(mask for mask in report.masks if mask.usage == "defect")
    assert defect.rle == [[50, 54]] and defect.participates_in_gate


def test_no_range_declared_no_range_fail(tmp_path: pathlib.Path) -> None:
    opening = _continuous()
    opening[50:55] = 0.08
    report = helpers.run(Check, {"grippers": GRIPPERS}, _ctx(tmp_path, opening))
    assert report.verdict != "fail"


def test_spike_review(tmp_path: pathlib.Path) -> None:
    opening = _continuous()
    opening[100] += 0.02
    report = helpers.run(Check, {"grippers": GRIPPERS}, _ctx(tmp_path, opening))
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_SPIKE
    assert "no range declared" in report.summary.lower()
    assert report.details["range_check"] == "not_declared"
    assert all(mask.usage == "audit" for mask in report.masks)


def test_two_samples_without_range_do_not_verify_spikes(
    tmp_path: pathlib.Path,
) -> None:
    ctx = helpers.make_ctx(
        tmp_path,
        {"g": np.array([0.0, 1.0])},
        timelines={"state": np.arange(2) * FRAME_INTERVAL_S},
    )
    report = helpers.run(Check, {"grippers": GRIPPERS}, ctx)
    assert report.verdict == "warn"
    assert reporting.verification_status(report) == "unverified"
    assert not report.masks


def test_missing_gripper_is_partial_when_other_side_was_checked(
    tmp_path: pathlib.Path,
) -> None:
    report = helpers.run(
        Check,
        {"grippers": {"left": "g", "right": "missing"}},
        _ctx(tmp_path, _continuous()),
    )
    assert report.verdict == "warn"
    assert reporting.verification_status(report) == "partial"
    assert report.details["missing_sides"] == ["right"]


def test_binary_invalid_level(tmp_path: pathlib.Path) -> None:
    state = _binary()
    state[10] = 0.5
    report = helpers.run(
        Check, {"grippers": GRIPPERS, "mode": "binary"}, _ctx(tmp_path, state)
    )
    assert report.verdict == "fail"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_INVALID_LEVEL


def test_binary_toggle_spike(tmp_path: pathlib.Path) -> None:
    state = _binary()
    state[50:52] = 1.0
    report = helpers.run(
        Check, {"grippers": GRIPPERS, "mode": "binary"}, _ctx(tmp_path, state)
    )
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_SPIKE
    assert report.details["per_side"][0]["spike_frames"] == [50, 51]


def test_binary_pass(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "mode": "binary"},
        _ctx(tmp_path, _binary()),
    )
    assert report.verdict == "pass"


def test_not_applicable(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check, {"grippers": {"left": "nope"}}, _ctx(tmp_path, _continuous())
    )
    assert report.execution_status == "not_applicable"


def test_min_spike_step_suppresses_jitter(tmp_path: pathlib.Path) -> None:
    opening = _continuous()
    opening[100] += 0.02
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "min_spike_step": 0.05},
        _ctx(tmp_path, opening),
    )
    assert report.verdict == "pass"


def _resting_with_wiggle() -> np.ndarray:
    """A gripper that rests, opens once and settles with a small wiggle."""
    opening = np.zeros(N_FRAMES)
    opening[60:120] = np.linspace(0.0, 70.0, 60)
    opening[120:] = 70.0
    # One-frame out-and-back excursion of 0.01 % of the travel while resting.
    opening[30] += 0.007
    return opening


def test_resting_gripper_wiggle_is_not_a_spike(tmp_path: pathlib.Path) -> None:
    # Most steps are zero, so the robust step baseline collapses to zero and
    # only the travel-relative floor keeps the wiggle from being flagged.
    report = helpers.run(
        Check, {"grippers": GRIPPERS}, _ctx(tmp_path, _resting_with_wiggle())
    )
    assert report.verdict == "pass"
    assert report.details["spike_travel_source"] == "observed_range"
    assert report.details["spike_floor"] == pytest.approx(0.7)
    assert "no range declared" in report.summary


def test_travel_floor_can_be_disabled(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "min_spike_travel_ratio": 0.0},
        _ctx(tmp_path, _resting_with_wiggle()),
    )
    assert report.verdict == "warn"
    assert report.details["per_side"][0]["spike_frames"] == [30]


def test_large_spike_on_resting_gripper_still_flagged(
    tmp_path: pathlib.Path,
) -> None:
    opening = _resting_with_wiggle()
    opening[30] += 5.0
    report = helpers.run(Check, {"grippers": GRIPPERS}, _ctx(tmp_path, opening))
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_SPIKE


def test_travel_uses_declared_range_and_other_side(
    tmp_path: pathlib.Path,
) -> None:
    moving = _resting_with_wiggle()
    resting = np.zeros(N_FRAMES)
    resting[30] += 0.007
    ctx = helpers.make_ctx(
        tmp_path,
        {"g": moving[:, None], "h": resting[:, None]},
        timelines={"state": np.arange(N_FRAMES) * FRAME_INTERVAL_S},
    )
    # The side that never moves borrows the travel of the side that does.
    report = helpers.run(Check, {"grippers": {"left": "g", "right": "h"}}, ctx)
    assert report.verdict == "pass"
    declared = helpers.run(
        Check,
        {
            "grippers": {"left": "g", "right": "h"},
            "range_min": 0.0,
            "range_max": 100.0,
        },
        ctx,
    )
    assert declared.details["spike_travel_source"] == "declared_range"
    assert declared.details["spike_floor"] == pytest.approx(1.0)
    assert "within declared range" in declared.summary
