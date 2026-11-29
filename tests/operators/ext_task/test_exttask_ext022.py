# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of EXT-022 in the default `step` idle mode."""

import pathlib
from typing import Any

import numpy as np
import pytest

from audition import status
from audition.operators.ext_task import ext022
from audition.operators.ext_task import reasons
from audition.tools import testing
from tests.operators.ext_task import exttask_helpers as helpers

PARAMS = {"signals": ["arm"]}


def _episode(
    tmp_path: pathlib.Path,
    arm: np.ndarray,
    n: int = 30,
    extra: dict[str, np.ndarray] | None = None,
    **kwargs: Any,
) -> pathlib.Path:
    signals = {"arm": arm, **(extra or {})}
    return helpers.build_episode(
        tmp_path, n_frames=n, signals=signals, **kwargs
    )


def test_contract() -> None:
    testing.assert_valid_operator(ext022.IdleBoundaryCheck, PARAMS)
    assert ext022.IdleBoundaryCheck.params_spec()["required"] == ["signals"]


def test_pass_small_idle(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        _episode(tmp_path, helpers.ramp(30, 2, 28)),
        PARAMS,
    )
    assert report.verdict == "pass"
    assert (
        report.observed["head_idle_frames"] == 2
        and report.observed["tail_idle_frames"] == 2
    )
    (mask,) = report.masks
    assert mask.usage == "audit" and not mask.participates_in_gate
    assert mask.rle == [[0, 1], [28, 29]]


def test_long_idle_review_with_mask(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        _episode(tmp_path, helpers.ramp(30, 10, 20)),
        PARAMS,
    )
    assert (
        report.verdict == "warn"
        and report.reason_code == reasons.EXT_TASK_IDLE_BOUNDARY_LONG
    )
    assert report.masks[0].rle == [[0, 9], [20, 29]]
    assert report.observed["idle_ratio"] == pytest.approx(20 / 30)
    assert report.observed["head_idle_s"] == pytest.approx(1.0)


def test_threshold_param(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        _episode(tmp_path, helpers.ramp(30, 10, 20)),
        {**PARAMS, "max_idle_ratio": 0.8},
    )
    assert report.verdict == "pass"


def test_hold_signal_protects_stable_grasp(tmp_path: pathlib.Path) -> None:
    hold = np.zeros((30, 1))
    hold[20:] = 1.0
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        _episode(tmp_path, helpers.ramp(30, 10, 20), extra={"grip": hold}),
        {**PARAMS, "hold_signals": ["grip"]},
    )
    assert report.observed["tail_idle_frames"] == 0
    assert report.masks[0].rle == [[0, 9]]


def test_all_static_review(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        ext022.IdleBoundaryCheck, _episode(tmp_path, np.zeros((30, 3))), PARAMS
    )
    assert (
        report.verdict == "warn"
        and report.reason_code == reasons.EXT_TASK_NO_ACTIVE_EVENT
    )
    assert report.masks[0].rle == [[0, 29]]


def test_missing_signal_review(tmp_path: pathlib.Path) -> None:
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(
            ext022.IdleBoundaryCheck,
            _episode(tmp_path, helpers.ramp(30)),
            {"signals": ["nope"]},
        )


def test_length_mismatch_review(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, helpers.ramp(30), timeline=list(range(10)))
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(ext022.IdleBoundaryCheck, episode, PARAMS)


def test_non_finite_review(tmp_path: pathlib.Path) -> None:
    arm = helpers.ramp(30)
    arm[5, 0] = np.nan
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(ext022.IdleBoundaryCheck, _episode(tmp_path, arm), PARAMS)
