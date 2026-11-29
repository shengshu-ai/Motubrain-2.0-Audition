# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FLT-007: distance of a pose from its starting point.

Measures the largest Euclidean displacement of an end-effector or camera
position relative to step 0 and compares it with a declared workspace limit.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.flt_motion import _camera_pose
from audition.operators.flt_motion import reasons

DEFAULT_SIGNAL = "camera.head_right_camera"


class CameraOriginDistanceCheck(protocols.Operator):
    """Checks that a pose stays within a distance of its position at step 0.

    The first three channels of the signal are read as an xyz position. A
    ``camera.<name>`` signal that is not stored in the state container is
    taken from the extrinsics of that camera instead; the translation of the
    camera-to-world pose is the camera origin.

    Verdict:
        pass: The largest displacement from step 0 does not exceed
            `max_distance`.
        fail: The displacement exceeds `max_distance`, the signal is missing
            or empty, it has fewer than three channels, or the position
            contains non-finite values.
        warn: `max_distance` is not declared. The displacement is measured
            and reported as unverified.

    Plan parameters (see `params_spec`):
        signal: Pose signal key, or ``camera.<name>`` for a camera pose.
        max_distance: Largest allowed displacement in metres; null leaves
            the workspace limit undeclared.
    """

    operator_id = "FLT-007"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "default": DEFAULT_SIGNAL,
                },
                "max_distance": {
                    "type": ["number", "null"],
                    "minimum": 0,
                    "default": None,
                },
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the displacement from step 0 and applies the limit.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report when the displacement is within the limit, or
            an unverified warning when no limit is declared.

        Raises:
            status.PlanResolutionError: If the supplied parameters are invalid.
            status.DataDefectError: If the signal is missing, empty,
                malformed or non-finite, or if the displacement exceeds the
                limit (``CAMERA_ORIGIN_DISTANCE_EXCEEDED``).
        """
        errors = protocols.validate_params_against_spec(
            self.params, self.params_spec()
        )
        if errors:
            raise status.PlanResolutionError("; ".join(errors))
        signal = str(self.params.get("signal") or DEFAULT_SIGNAL)
        limit = self.params.get("max_distance")

        if ctx.view is None:
            raise status.DataDefectError(
                "context has no data view",
                reason_code=status.MISSING_REQUIRED_ASSET,
            )

        xyz = _load_positions(ctx.view, signal)
        displacement = float(np.linalg.norm(xyz - xyz[0], axis=1).max())
        if limit is None:
            return reporting.unverified_report(
                "no workspace distance constraint declared; displacement "
                "measured but not judged",
                observed={"max_distance_from_step0": displacement},
                details={"signal": signal, "constraint_source": "undeclared"},
            )
        limit = float(limit)
        if displacement > limit:
            raise status.DataDefectError(
                f"max pose displacement from step 0 ({displacement:.6g}m)"
                f" exceeds threshold ({limit:.6g}m)",
                reason_code=reasons.CAMERA_ORIGIN_DISTANCE_EXCEEDED,
                observed={
                    "max_distance_from_step0": {
                        "value": displacement,
                        "unit": "m",
                    }
                },
                thresholds={"max_distance": limit},
                suggestion=(
                    "Check the robot workspace constraint or look for pose "
                    "drift"
                ),
            )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"max pose displacement from step 0 {displacement:.4f}m, "
                f"within threshold {limit:.4f}m"
            ),
            observed={"max_distance_from_step0": displacement},
            thresholds={"max_distance": limit},
            details={
                "signal": signal,
                "max_distance_from_step0": displacement,
                "threshold": limit,
            },
        )


def _load_series(view: protocols.EpisodeView, signal: str) -> np.ndarray:
    """Loads the pose signal as an array with samples along axis 0.

    Args:
        view: Episode view.
        signal: Pose signal key, or ``camera.<name>`` for a camera pose.

    Returns:
        The signal values, or the camera origins of shape [T, 3] when the
        signal is taken from the camera extrinsics.

    Raises:
        status.DataDefectError: If the signal is missing
            (``MISSING_REQUIRED_ASSET``) or the camera extrinsics are
            unusable (``INVALID_SIGNAL_SHAPE``).
    """
    available_signals = set(view.list_signals())
    # A signal of the same name in the state container takes precedence over
    # the camera extrinsics.
    from_camera = (
        _camera_pose.is_camera_signal(signal)
        and signal not in available_signals
    )
    if from_camera:
        present = _camera_pose.available(view, signal)
    else:
        present = signal in available_signals
    if not present:
        raise status.DataDefectError(
            f"required pose signal missing: {signal}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"missing_signal": signal},
            suggestion="Check the signal configuration or the converter output",
        )
    if not from_camera:
        return np.asarray(view.load_signal(signal).numpy(), dtype=np.float64)
    try:
        # The translation of a camera-to-world pose is the camera origin.
        return _camera_pose.load_camera_pose(view, signal)[:, :3, 3]
    except ValueError as exc:
        raise status.DataDefectError(
            f"camera pose signal {signal} unavailable: {exc}",
            reason_code=reasons.INVALID_SIGNAL_SHAPE,
            observed={"signal": signal},
        ) from exc


def _load_positions(view: protocols.EpisodeView, signal: str) -> np.ndarray:
    """Loads the xyz positions of the pose signal.

    Args:
        view: Episode view.
        signal: Pose signal key, or ``camera.<name>`` for a camera pose.

    Returns:
        The finite positions as an array of shape [T, 3] with T >= 1.

    Raises:
        status.DataDefectError: If the signal is missing, empty, has fewer
            than three channels or contains non-finite positions.
    """
    series = _load_series(view, signal)
    if series.ndim == 1:
        series = series[:, None]

    if series.shape[0] == 0:
        raise status.DataDefectError(
            f"signal {signal} is an empty sequence",
            reason_code=status.DATA_DEFECT,
            observed={"signal": signal, "length": 0},
            suggestion="Check data capture and conversion",
        )

    if series.shape[1] < 3:
        raise status.DataDefectError(
            f"signal {signal} lacks xyz coordinates (shape={series.shape})",
            reason_code=reasons.INVALID_SIGNAL_SHAPE,
            observed={"signal": signal, "shape": list(series.shape)},
            suggestion="Check the signal channel layout",
        )

    xyz = series[:, :3]
    if not np.all(np.isfinite(xyz)):
        raise status.DataDefectError(
            f"signal {signal} contains non-finite values (NaN or Inf)",
            reason_code=reasons.NON_FINITE_SIGNAL,
            observed={
                "signal": signal,
                "nan_count": int(np.isnan(xyz).sum()),
            },
            suggestion="Check the pose estimation and interpolation algorithms",
        )
    return xyz
