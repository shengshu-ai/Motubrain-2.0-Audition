# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-009, the end-effector envelope check."""

import pathlib

import numpy as np
import pytest

from audition import protocols
from audition.operators.ext_motion import ext009
from audition.operators.ext_motion import reasons
from audition.tools import testing
from tests.operators.ext_motion import helpers

Check = ext009.EndEffectorEnvelopeCheck

N_FRAMES = 100
FRAME_INTERVAL_S = 0.02
ENVELOPE = {
    "position_min": [-1, -1, -1],
    "position_max": [1, 1, 1],
    "max_speed": 2.0,
}
PARAMS = {
    "pose_signals": ["ee"],
    "envelope": ENVELOPE,
    "envelope_id": "test_arm",
}


def _xyz() -> np.ndarray:
    xyz = np.zeros((N_FRAMES, 3))
    xyz[:, 0] = 0.5 * np.sin(np.arange(N_FRAMES) * FRAME_INTERVAL_S)
    return xyz


def _ctx(
    tmp_path: pathlib.Path, xyz: np.ndarray
) -> protocols.EvaluationContext:
    return helpers.make_ctx(
        tmp_path,
        {"ee": helpers.pose_wxyz(xyz)},
        timelines={"state": np.arange(N_FRAMES) * FRAME_INTERVAL_S},
    )


def test_contract() -> None:
    testing.assert_valid_operator(Check, PARAMS)


def test_pass(tmp_path: pathlib.Path) -> None:
    report = helpers.run(Check, PARAMS, _ctx(tmp_path, _xyz()))
    assert report.verdict == "pass"


def test_position_exceeded_fail(tmp_path: pathlib.Path) -> None:
    xyz = _xyz()
    xyz[40:50, 2] = 1.5
    report = helpers.run(Check, PARAMS, _ctx(tmp_path, xyz))
    assert report.verdict == "fail"
    assert report.reason_code == reasons.EXT_MOTION_ENVELOPE_EXCEEDED
    defect = next(mask for mask in report.masks if mask.usage == "defect")
    assert defect.participates_in_gate and defect.rle[0][0] <= 40


def test_short_violation_audit_only(tmp_path: pathlib.Path) -> None:
    xyz = _xyz()
    xyz[40, 2] = 1.5
    report = helpers.run(
        Check,
        {
            **PARAMS,
            "envelope": {"position_max": [1, 1, 1]},
            "min_violation_duration_s": 0.1,
        },
        _ctx(tmp_path, xyz),
    )
    assert report.verdict == "pass"
    audit = next(mask for mask in report.masks if mask.usage == "audit")
    assert audit.rle == [[40, 40]]


def test_range_exceeded(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {**PARAMS, "envelope": {"max_range": [0.3, 1, 1]}},
        _ctx(tmp_path, _xyz()),
    )
    assert report.verdict == "fail"
    assert report.details["per_signal"][0]["range_exceeded_axes"] == [0]


def test_bad_envelope_key(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError):
        Check({**PARAMS, "envelope": {"nope": 1}}).evaluate(
            _ctx(tmp_path, _xyz())
        )


def test_not_applicable(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check, {**PARAMS, "pose_signals": ["nope"]}, _ctx(tmp_path, _xyz())
    )
    assert report.execution_status == "not_applicable"


def test_summaries_name_the_envelope(tmp_path: pathlib.Path) -> None:
    passed = helpers.run(Check, PARAMS, _ctx(tmp_path, _xyz()))
    assert "envelope test_arm" in passed.summary
    xyz = _xyz()
    xyz[40:50, 2] = 1.5
    failed = helpers.run(Check, PARAMS, _ctx(tmp_path / "bad", xyz))
    assert "envelope test_arm" in failed.summary


def test_sanity_envelope_is_reported_as_such(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {**PARAMS, "envelope": {**ENVELOPE, "scope": "sanity"}},
        _ctx(tmp_path, _xyz()),
    )
    assert report.verdict == "pass"
    assert "device workspace was not evaluated" in report.summary
    assert report.details["envelope_scope"] == "sanity"
    assert set(report.details["configured_bounds"]) == set(ENVELOPE)


@pytest.mark.parametrize(
    ("extra", "verdict", "coverage"),
    [
        ({}, "warn", "unverified"),
        ({"position_max": [1, 1, 1]}, "warn", "partial"),
        ({"position_min": [1, 1, 1]}, "fail", "partial"),
    ],
)
def test_single_frame_speed_coverage(tmp_path, extra, verdict, coverage):
    ctx = helpers.make_ctx(
        tmp_path,
        {"ee": helpers.pose_wxyz(np.zeros((1, 3)))},
        timelines={"state": np.array([0.0])},
    )
    envelope = {"max_speed": 1, "max_angular_speed_deg": 30, **extra}
    report = helpers.run(Check, {**PARAMS, "envelope": envelope}, ctx)
    assert report.verdict == verdict
    assert report.verification_status == coverage
    samples = report.details["per_signal"][0]["sample_counts"]
    assert samples == {
        "max_speed": 0,
        "max_angular_speed_deg": 0,
        **dict.fromkeys(extra, 1),
    }
    if not extra:
        assert not any(mask.participates_in_gate for mask in report.masks)


@pytest.mark.parametrize(
    "envelope",
    [
        {"max_speed": float("nan")},
        {"max_angular_speed_deg": -1},
        {"max_range": [1, float("inf"), 2]},
        {"position_min": [0, 1]},
        {"position_max": [1, 2, 3, 4]},
    ],
)
def test_invalid_envelope_is_rejected_before_evaluation(envelope):
    errors = protocols.validate_params_against_spec(
        {**PARAMS, "envelope": envelope}, Check.params_spec()
    )
    assert errors and any("envelope" in error for error in errors)
