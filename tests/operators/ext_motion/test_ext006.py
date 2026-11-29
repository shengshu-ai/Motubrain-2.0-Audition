# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-006, the missing gripper record check."""

import pathlib

import numpy as np

from audition import protocols
from audition.operators.ext_motion import ext006
from audition.operators.ext_motion import reasons
from audition.tools import testing
from tests.operators.ext_motion import helpers

Check = ext006.GripperRecordingMissingCheck

N_FRAMES = 600
FRAME_INTERVAL_S = 0.05
GRIPPERS = {"left": "gl", "right": "gr"}


def _open_close() -> np.ndarray:
    return 0.04 * (np.sin(np.arange(N_FRAMES) * FRAME_INTERVAL_S) > 0)


def _ctx(
    tmp_path: pathlib.Path,
    left: np.ndarray,
    right: np.ndarray,
    validity: dict[str, np.ndarray] | None = None,
) -> protocols.EvaluationContext:
    return helpers.make_ctx(
        tmp_path,
        {"gl": left[:, None], "gr": right[:, None]},
        timelines={"state": np.arange(N_FRAMES) * FRAME_INTERVAL_S},
        validity=validity,
    )


def test_contract() -> None:
    testing.assert_valid_operator(Check, {"grippers": GRIPPERS})


def test_pass_both_active(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "expected_active_sides": ["left", "right"]},
        _ctx(tmp_path, _open_close(), _open_close()),
    )
    assert report.verdict == "pass"


def test_single_hand_constant_other_side_pass(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "expected_active_sides": ["left"]},
        _ctx(tmp_path, _open_close(), np.zeros(N_FRAMES)),
    )
    assert report.verdict == "pass"
    assert report.observed["right"]["status"] == "constant"


def test_expected_side_constant_review(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "expected_active_sides": ["left", "right"]},
        _ctx(tmp_path, _open_close(), np.zeros(N_FRAMES)),
    )
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_NO_ACTUATION


def test_unknown_expectation_constant_pass(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS},
        _ctx(tmp_path, np.zeros(N_FRAMES), np.zeros(N_FRAMES)),
    )
    assert report.verdict == "pass"


def test_all_invalid_expected_fail(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "expected_active_sides": ["right"]},
        _ctx(
            tmp_path,
            _open_close(),
            _open_close(),
            validity={"gr": np.zeros(N_FRAMES, dtype=bool)},
        ),
    )
    assert report.verdict == "fail"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_RECORD_INVALID


def test_all_invalid_unknown_review(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS},
        _ctx(
            tmp_path,
            _open_close(),
            _open_close(),
            validity={"gr": np.zeros(N_FRAMES, dtype=bool)},
        ),
    )
    assert report.verdict == "warn"
    assert report.reason_code == reasons.EXT_MOTION_GRIPPER_RECORD_INVALID


def test_partial_inactive_audit_mask(tmp_path: pathlib.Path) -> None:
    left = _open_close()
    left[100:400] = left[100]
    report = helpers.run(
        Check,
        {"grippers": GRIPPERS, "max_inactive_s": 5.0, "window_s": 1.0},
        _ctx(tmp_path, left, _open_close()),
    )
    assert report.verdict == "pass"
    mask = report.masks[0]
    assert mask.usage == "audit" and mask.rle
    assert report.details["per_side"][0]["inactive_segments"]


def test_not_applicable(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        Check,
        {"grippers": {"left": "nope"}},
        _ctx(tmp_path, _open_close(), _open_close()),
    )
    assert report.execution_status == "not_applicable"
