# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-007, the motion derivative and spike check."""

import pathlib

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition.operators.ext_motion import ext007
from audition.operators.ext_motion import reasons
from audition.tools import testing
from tests.operators.ext_motion import helpers

Check = ext007.MotionDerivativeCheck

N_FRAMES = 200
FRAME_INTERVAL_S = 0.02


def _ctx(
    tmp_path: pathlib.Path, signals: dict[str, np.ndarray]
) -> protocols.EvaluationContext:
    return helpers.make_ctx(
        tmp_path,
        signals,
        timelines={"state": np.arange(N_FRAMES) * FRAME_INTERVAL_S},
    )


def _smooth() -> np.ndarray:
    phase = np.arange(N_FRAMES) * FRAME_INTERVAL_S
    return np.sin(phase)[:, None] * np.array([[1.0, 0.5]])


def test_contract() -> None:
    testing.assert_valid_operator(
        Check, {"channels": [{"signal": "q", "kind": "joint"}]}
    )


def test_pass_joint(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "joint", "max_speed": 5.0}]},
        _ctx(tmp_path, {"q": _smooth()}),
    )
    assert report.verdict == "pass"
    record = report.details["per_signal"][0]
    assert record["max_speed_per_dim"][0] == pytest.approx(1.0, abs=0.02)


def test_spike(tmp_path: pathlib.Path) -> None:
    joints = _smooth()
    joints[100, 0] += 0.5
    report = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "joint"}]},
        _ctx(tmp_path, {"q": joints}),
    )
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_SPIKE_DETECTED
    assert report.details["per_signal"][0]["spike_frames"] == [100]
    assert report.masks[0].usage == "audit"


def test_wrap_dims_no_false_spike(tmp_path: pathlib.Path) -> None:
    angle = np.linspace(3.0, 3.3, N_FRAMES)
    # Wrapping to [-pi, pi] makes the recorded angle jump across +/-pi.
    angle = np.arctan2(np.sin(angle), np.cos(angle))[:, None]
    report = helpers.run(
        Check,
        {
            "channels": [
                {
                    "signal": "q",
                    "kind": "joint",
                    "wrap_dims": [0],
                    "max_speed": 1.0,
                }
            ]
        },
        _ctx(tmp_path, {"q": angle}),
    )
    assert report.verdict == "pass"


def test_limit_exceeded_pose(tmp_path: pathlib.Path) -> None:
    xyz = np.zeros((N_FRAMES, 3))
    # Constant speed of 3 m/s along x.
    xyz[:, 0] = np.arange(N_FRAMES) * FRAME_INTERVAL_S * 3.0
    report = helpers.run(
        Check,
        {"channels": [{"signal": "ee", "kind": "pose", "max_speed": 1.0}]},
        _ctx(tmp_path, {"ee": helpers.pose_wxyz(xyz)}),
    )
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_DERIVATIVE_LIMIT_EXCEEDED
    assert report.details["per_signal"][0]["max_speed"] == pytest.approx(3.0)


def test_pose_rotation_spike(tmp_path: pathlib.Path) -> None:
    xyz = np.zeros((N_FRAMES, 3))
    xyz[:, 0] = np.sin(np.arange(N_FRAMES) * FRAME_INTERVAL_S) * 0.1
    yaw = np.linspace(0, 0.5, N_FRAMES)
    yaw[80] += 1.0
    report = helpers.run(
        Check,
        {"channels": [{"signal": "ee", "kind": "pose"}]},
        _ctx(tmp_path, {"ee": helpers.pose_wxyz(xyz, yaw)}),
    )
    assert report.reason_code == reasons.EXT_MOTION_SPIKE_DETECTED
    assert 80 in report.details["per_signal"][0]["spike_frames"]


def test_not_applicable(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"channels": [{"signal": "nope"}]},
        _ctx(tmp_path, {"q": _smooth()}),
    )
    assert report.execution_status == "not_applicable"


def test_bad_config(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "weird"}]},
        _ctx(tmp_path, {"q": _smooth()}),
    )
    assert reporting.verification_status(report) == "configuration_error"


def test_pass_summary_does_not_claim_undeclared_limits(
    tmp_path: pathlib.Path,
) -> None:
    ctx = _ctx(tmp_path, {"q": _smooth()})
    undeclared = helpers.run(
        Check, {"channels": [{"signal": "q", "kind": "joint"}]}, ctx
    )
    assert undeclared.verdict == "pass"
    assert "no velocity/acceleration limits declared" in undeclared.summary
    declared = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "joint", "max_speed": 5.0}]},
        ctx,
    )
    assert "limits were checked on 1 of 1 evaluated" in declared.summary


def test_short_signal_with_limit_remains_unverified(
    tmp_path: pathlib.Path,
) -> None:
    ctx = helpers.make_ctx(
        tmp_path,
        {"q": np.array([0.0, 0.0, 5.0])},
        timelines={"state": np.arange(3) * FRAME_INTERVAL_S},
    )
    report = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "joint", "max_speed": 1.0}]},
        ctx,
    )
    assert report.verdict == "warn"
    assert reporting.verification_status(report) == "unverified"
    assert report.details["per_signal"][0]["status"] == "too_short"
    assert not report.masks


def test_missing_channel_keeps_the_checks_that_ran(
    tmp_path: pathlib.Path,
) -> None:
    report = helpers.run(
        Check,
        {
            "channels": [
                {"signal": "q", "kind": "joint", "max_speed": 5.0},
                {"signal": "missing", "kind": "joint", "max_speed": 5.0},
            ]
        },
        _ctx(tmp_path, {"q": _smooth()}),
    )
    assert report.verdict == "warn"
    assert reporting.verification_status(report) == "partial"
    assert report.details["per_signal"][0]["limits_checked"] == {
        "max_speed": 5.0
    }
    assert report.details["missing_signals"] == ["missing"]


@pytest.mark.parametrize(
    "limits",
    [
        {"max_speed": float("nan")},
        {"max_speed": -1.0},
        {"max_angular_speed_deg": 1.0},
    ],
)
def test_rejects_invalid_joint_limits(
    tmp_path: pathlib.Path, limits: dict
) -> None:
    report = helpers.run(
        Check,
        {"channels": [{"signal": "q", "kind": "joint", **limits}]},
        _ctx(tmp_path, {"q": _smooth()}),
    )
    assert reporting.verification_status(report) == "configuration_error"
    assert report.reason_code == reasons.EXT_MOTION_CHANNEL_CONFIG_INVALID
    assert "channels[0]" in report.summary


def test_angular_acceleration_detects_direction_change(
    tmp_path: pathlib.Path,
) -> None:
    n = 5
    yaw = np.array([0.0, 0.1, 0.0, 0.1, 0.0])
    ctx = helpers.make_ctx(
        tmp_path,
        {"pose": helpers.pose_wxyz(np.zeros((n, 3)), yaw)},
        timelines={"state": np.arange(n) * 0.1},
    )
    report = helpers.run(
        Check,
        {
            "channels": [
                {
                    "signal": "pose",
                    "kind": "pose",
                    "max_angular_accel_deg": 100.0,
                }
            ]
        },
        ctx,
    )
    assert report.reason_code == reasons.EXT_MOTION_DERIVATIVE_LIMIT_EXCEEDED
    assert report.details["per_signal"][0][
        "max_angular_accel_deg"
    ] == pytest.approx(np.rad2deg(20))


def test_angular_speed_near_half_turn_is_not_lost(
    tmp_path: pathlib.Path,
) -> None:
    n = 5
    yaw = np.r_[0.0, np.full(n - 1, np.pi - 1e-8)]
    ctx = helpers.make_ctx(
        tmp_path,
        {"pose": helpers.pose_wxyz(np.zeros((n, 3)), yaw)},
        timelines={"state": np.arange(n) * 0.1},
    )
    report = helpers.run(
        Check, {"channels": [{"signal": "pose", "kind": "pose"}]}, ctx
    )
    assert report.details["per_signal"][0][
        "max_angular_speed_deg"
    ] == pytest.approx(1800.0)
