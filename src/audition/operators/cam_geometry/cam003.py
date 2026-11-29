# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CAM-003: rigidity of camera extrinsics and mounting distance.

Verifies that every extrinsic matrix of a camera is a rigid transform and,
when a limit is configured, that the camera is mounted no further from its
parent frame than that limit.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.cam_geometry import common
from audition.operators.cam_geometry import reasons

DEFAULT_CAMERAS = ("cam_high",)

_DEFAULT_ROTATION_TOLERANCE = 1e-3
_MAX_REPORTED_FRAMES = 20


class CameraExtrinsicValidityCheck(protocols.Operator):
    """Checks that camera extrinsics are rigid transforms.

    For every frame the rotation block must be orthonormal
    (``||R^T R - I|| <= orth_error_max``) with determinant 1
    (``|det(R) - 1| <= det_error_max``), the last row must equal
    ``[0, 0, 0, 1]`` within 1e-6, and every entry must be finite. Extrinsics
    follow the video frame axis of the camera when it has a video and the
    state axis otherwise; a single ``[4, 4]`` matrix applies to all frames.

    When ``options[camera]["distance_max"]`` is set, the mounting transform
    from the parent frame to the camera is resolved from the declared
    extrinsic semantics and its translation norm must not exceed the limit.

    The check passes when all frames of all cameras are rigid and within the
    mounting limit. It fails when a camera or its extrinsics are missing, the
    shape is wrong, a frame is not rigid, or the mounting distance exceeds
    the limit. It stays unverified (warn) when a mounting limit is set but
    the mounting transform cannot be resolved from the metadata.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check.
        orth_error_max: Largest accepted orthogonality error.
        det_error_max: Largest accepted deviation of the determinant from 1.
        options: Per-camera options keyed by camera name. ``distance_max``
            enables the mounting distance check (metres); ``parent_frame``
            and ``child_frame`` override the frames declared in the metadata.
    """

    operator_id = "CAM-003"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(DEFAULT_CAMERAS),
                },
                "orth_error_max": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": _DEFAULT_ROTATION_TOLERANCE,
                },
                "det_error_max": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": _DEFAULT_ROTATION_TOLERANCE,
                },
                "options": {
                    "type": "object",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the cameras and the calibration modality this reads."""
        cameras = tuple(self.params.get("cameras", DEFAULT_CAMERAS))
        return protocols.AssetRequirements(
            cameras=cameras,
            modalities=(protocols.MODALITY_CAMERA_CALIBRATION,),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the extrinsics of every configured camera.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or an unverified report when a configured
            mounting distance could not be resolved for some camera.

        Raises:
            ValueError: If a rotation tolerance is negative.
            status.DataDefectError: If a camera or its extrinsics are
                missing, the shape is wrong, a frame is not a rigid
                transform, or the mounting distance exceeds its limit.
        """
        cameras = self.params.get("cameras", DEFAULT_CAMERAS)
        orth_error_max = float(
            self.params.get("orth_error_max", _DEFAULT_ROTATION_TOLERANCE)
        )
        det_error_max = float(
            self.params.get("det_error_max", _DEFAULT_ROTATION_TOLERANCE)
        )
        options = self.params.get("options") or {}

        if orth_error_max < 0.0 or det_error_max < 0.0:
            raise ValueError("rotation tolerances must be non-negative")

        if ctx.view is None:
            raise status.DataDefectError(
                "context has no data view",
                reason_code=status.MISSING_REQUIRED_ASSET,
            )

        missing = [
            name for name in cameras if name not in ctx.view.list_cameras()
        ]
        if missing:
            raise status.DataDefectError(
                f"required cameras missing: {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_cameras": missing},
                impact={"affected_cameras": len(missing), "ratio": 1.0},
                suggestion="check the camera config",
            )

        camera_details: dict[str, Any] = {}
        observed: dict[str, Any] = {}

        for camera in cameras:
            extrinsic = _load_extrinsic(ctx, camera)
            item = _check_rigidity(
                camera, extrinsic, orth_error_max, det_error_max
            )
            camera_options = options.get(camera, {})
            if "distance_max" in camera_options:
                _check_mounting_distance(
                    ctx, camera, extrinsic, camera_options, item
                )

            camera_details[camera] = item
            observed[camera] = {
                "orth_error_max": item["orth_error_max"],
                "last_row_error_max": item["last_row_error_max"],
            }

        if any(
            item.get("mounting_unverified") for item in camera_details.values()
        ):
            return reporting.unverified_report(
                "extrinsics rigidity checked, but the declared mounting "
                "distance lacks baseline evidence",
                observed=observed,
                details={"cameras": camera_details},
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="all camera extrinsics are valid rigid transforms",
            observed=observed,
            thresholds={
                "orth_error_max": orth_error_max,
                "det_error_max": det_error_max,
            },
            details={
                "cameras": camera_details,
                "orth_error_max": orth_error_max,
                "det_error_max": det_error_max,
            },
        )


def _load_extrinsic(
    ctx: protocols.EvaluationContext, camera: str
) -> np.ndarray:
    """Loads the extrinsics of a camera on its frame axis.

    Args:
        ctx: Evaluation context holding the episode view.
        camera: Camera name.

    Returns:
        The extrinsics as an array of shape ``[T, 4, 4]``, where ``T`` is the
        length of the frame axis of the camera.

    Raises:
        status.DataDefectError: If the camera has no extrinsics
            (``MISSING_REQUIRED_ASSET``) or they do not form one 4x4 matrix
            per frame (``EXTRINSIC_RIGID_INVALID``).
    """
    n_frames = common.extrinsic_frame_axis(ctx, camera)[0]
    payload = ctx.view.load_camera(camera)
    if payload.extrinsic is None:
        raise status.DataDefectError(
            f"camera {camera} extrinsics asset missing",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"cam": camera},
            suggestion="ensure camera.pt contains extrinsic",
        )

    raw = payload.extrinsic
    raw = raw.numpy() if hasattr(raw, "numpy") else raw
    try:
        return common.ensure_extrinsic_shape(raw, n_frames)
    except (status.DataDefectError, ValueError) as exc:
        raise status.DataDefectError(
            f"camera {camera} extrinsics have an invalid shape: {exc}",
            reason_code=reasons.EXTRINSIC_RIGID_INVALID,
            observed={
                "cam": camera,
                "shape": list(np.asarray(raw).shape),
            },
            suggestion="ensure the extrinsics are [T, 4, 4] or [4, 4]",
        ) from exc


def _check_rigidity(
    camera: str,
    extrinsic: np.ndarray,
    orth_error_max: float,
    det_error_max: float,
) -> dict[str, Any]:
    """Checks that every frame of the extrinsics is a rigid transform.

    Args:
        camera: Camera name.
        extrinsic: Extrinsics of shape ``[T, 4, 4]``.
        orth_error_max: Largest accepted orthogonality error.
        det_error_max: Largest accepted deviation of the determinant from 1.

    Returns:
        The rigidity statistics of the camera for the report details.

    Raises:
        status.DataDefectError: If any frame is not rigid. The reason code is
            ``EXTRINSIC_RIGID_INVALID``.
    """
    _, orth, det, last = common.rigid_errors(extrinsic)
    invalid = (
        (~np.isfinite(extrinsic).all(axis=(1, 2)))
        | (orth > orth_error_max)
        | (np.abs(det - 1.0) > det_error_max)
        | (last > common.LAST_ROW_ATOL)
    )

    item: dict[str, Any] = {
        "orth_error_max": float(orth.max()),
        "det_range": [float(det.min()), float(det.max())],
        "last_row_error_max": float(last.max()),
        "first_invalid_frames": np.flatnonzero(invalid)[
            :_MAX_REPORTED_FRAMES
        ].tolist(),
    }

    if invalid.any():
        raise status.DataDefectError(
            f"camera {camera} extrinsics rigidity error too large: "
            f"orth_max={orth.max():.2e}, "
            f"det_range=[{det.min():.4f}, {det.max():.4f}], "
            f"last_row_max={last.max():.2e}",
            reason_code=reasons.EXTRINSIC_RIGID_INVALID,
            observed={"cam": camera, **item},
            thresholds={
                "orth_error_max": orth_error_max,
                "det_error_max": det_error_max,
                "last_row_atol": common.LAST_ROW_ATOL,
            },
            impact={
                "affected_frames": int(invalid.sum()),
                "total_frames": len(extrinsic),
                "ratio": float(invalid.mean()),
            },
            suggestion="fix the orthogonality and homogeneous last row of the "
            "calibrated extrinsics",
        )
    return item


def _check_mounting_distance(
    ctx: protocols.EvaluationContext,
    camera: str,
    extrinsic: np.ndarray,
    camera_options: dict[str, Any],
    item: dict[str, Any],
) -> None:
    """Checks the distance between a camera and its mount parent frame.

    The mounting transform and the measured distance are recorded in `item`.
    When the transform cannot be resolved from the metadata, the reason is
    recorded under ``mounting_unverified`` instead and nothing is raised.

    Args:
        ctx: Evaluation context holding the episode view.
        camera: Camera name.
        extrinsic: Rigid extrinsics of shape ``[T, 4, 4]``.
        camera_options: Plan options of the camera; ``distance_max`` is the
            limit in metres.
        item: Report details of the camera, updated in place.

    Raises:
        status.DataDefectError: If the largest distance exceeds the limit.
            The reason code is ``MOUNTING_DISTANCE_EXCEEDED``.
    """
    distance_limit = camera_options["distance_max"]
    context = (
        (ctx.view.meta or {})
        .get("quality_context", {})
        .get("cameras", {})
        .get(camera, {})
    )
    try:
        mount, provenance = common.mounting_transform(
            ctx, camera, extrinsic, context, camera_options
        )
    except status.EvidenceInsufficientError as exc:
        item["mounting_unverified"] = str(exc)
        return

    item["mount"] = provenance
    distance = np.linalg.norm(mount[:, :3, 3], axis=1)
    distance_max = float(distance.max())
    item.update(
        distance_max=distance_max,
        distance_threshold=float(distance_limit),
    )
    if distance_max > distance_limit:
        raise status.DataDefectError(
            f"camera {camera} mounting distance too large: "
            f"{distance_max:.3f}m > "
            f"{distance_limit:.3f}m",
            reason_code=reasons.MOUNTING_DISTANCE_EXCEEDED,
            observed={"cam": camera, "distance_max": distance_max},
            thresholds={"distance_max": distance_limit},
            suggestion="check the translation of the camera mounting frame",
        )
