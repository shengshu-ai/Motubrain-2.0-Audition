# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for FLT-007 (distance from the starting point)."""

import pathlib

import numpy as np
import pytest

import audition
from audition import status
from audition.operators.flt_motion import flt007
from audition.operators.flt_motion import reasons
from audition.tools import testing
from tests.operators.flt_motion import action_helpers

_SIGNAL = "camera.head_right_camera"
_PARAMS = {"signal": _SIGNAL, "max_distance": 3.0}


class TestFLT007Contract:
    def test_class_metadata(self) -> None:
        assert flt007.CameraOriginDistanceCheck.operator_id == "FLT-007"
        assert flt007.CameraOriginDistanceCheck.variant_id == "mbdf"
        assert flt007.CameraOriginDistanceCheck.supported_formats == ("mbdf",)
        testing.assert_valid_operator(flt007.CameraOriginDistanceCheck)

    def test_pass_branch(self, tmp_path: pathlib.Path) -> None:
        n_frames = 30
        # Every axis moves 1.0 m, so the distance from step 0 is at most
        # sqrt(1^2 + 1^2 + 1^2) = 1.732 m.
        xyz = np.linspace(0, 1.0, n_frames)[:, None].repeat(3, axis=1)
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={_SIGNAL: xyz}
        )
        report = flt007.CameraOriginDistanceCheck(_PARAMS).evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.disposition == "accept"
        assert report.validate() == []
        assert np.isclose(
            report.details["max_distance_from_step0"], np.sqrt(3.0)
        )

    def test_fail_branch_raises_datadefect(
        self, tmp_path: pathlib.Path
    ) -> None:
        n_frames = 30
        # Every axis moves 5.0 m, beyond the limit of 3.0 m.
        xyz = np.linspace(0, 5.0, n_frames)[:, None].repeat(3, axis=1)
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={_SIGNAL: xyz}
        )
        operator = flt007.CameraOriginDistanceCheck(_PARAMS)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        error = exc_info.value
        assert error.reason_code == reasons.CAMERA_ORIGIN_DISTANCE_EXCEEDED
        assert error.observed is not None
        assert error.thresholds is not None

    def test_missing_signal_raises(self, tmp_path: pathlib.Path) -> None:
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={"other": np.zeros((10, 3))}
        )
        operator = flt007.CameraOriginDistanceCheck(_PARAMS)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_non_finite_signal_raises(self, tmp_path: pathlib.Path) -> None:
        xyz = np.zeros((10, 3))
        xyz[5, 0] = np.nan
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={_SIGNAL: xyz}
        )
        operator = flt007.CameraOriginDistanceCheck(_PARAMS)
        with pytest.raises(status.DataDefectError):
            operator.evaluate(ctx)


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_limit_rejected_by_inspect(tmp_path, limit):
    ctx = action_helpers.create_test_episode(
        tmp_path, signals={_SIGNAL: np.array([[0, 0, 0], [10, 0, 0]])}
    )
    with pytest.raises(status.PlanResolutionError, match="finite"):
        audition.inspect(
            ctx.episode.uri,
            ops=["FLT-007"],
            params={"FLT-007": {**_PARAMS, "max_distance": limit}},
            mode="filter",
        )


def test_direct_evaluation_rejects_nan_limit(tmp_path):
    ctx = action_helpers.create_test_episode(
        tmp_path, signals={_SIGNAL: np.zeros((2, 3))}
    )
    op = flt007.CameraOriginDistanceCheck({**_PARAMS, "max_distance": np.nan})
    with pytest.raises(status.PlanResolutionError, match="finite"):
        op.evaluate(ctx)
