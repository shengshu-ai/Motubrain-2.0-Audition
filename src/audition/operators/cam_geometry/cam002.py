# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CAM-002: horizontal field of view of pinhole cameras.

Computes the horizontal field of view of each camera from its pinhole
intrinsics and the width of its video, and checks it against a configured
range.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.cam_geometry import reasons

DEFAULT_CAMERAS = ("cam_high",)

_DEFAULT_FOV_MIN_DEG = 60.0
_DEFAULT_FOV_MAX_DEG = 120.0
_PINHOLE_MODELS = ("pinhole", "perspective", "rectified_pinhole")

# Failures of the video metadata lookup that leave the width unknown.
_VIDEO_INFO_ERRORS = (
    AttributeError,
    KeyError,
    ValueError,
    RuntimeError,
    TypeError,
    status.InfrastructureError,
)


class CameraFovCheck(protocols.Operator):
    """Checks that the horizontal field of view of each camera is plausible.

    The field of view is ``atan(cx / fx) + atan((width - cx) / fx)``, with
    ``fx`` and ``cx`` taken from the intrinsics and ``width`` from the video
    of the camera. Intrinsics given per frame as ``[T, 3, 3]`` are evaluated
    frame by frame and the frame furthest outside the range decides; static
    ``[3, 3]`` intrinsics count as a single frame.

    The check passes when every camera lies within
    ``[fov_min_deg, fov_max_deg]``. It fails when a camera is missing, its
    intrinsics are not finite, the focal length is not positive, or the field
    of view is out of range. It stays unverified (warn) when the calibration
    declares no supported pinhole model, the intrinsics have a non-zero skew,
    or the video metadata is unavailable.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check.
        fov_min_deg: Smallest accepted field of view in degrees.
        fov_max_deg: Largest accepted field of view in degrees.
    """

    operator_id = "CAM-002"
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
                "fov_min_deg": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": _DEFAULT_FOV_MIN_DEG,
                },
                "fov_max_deg": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": _DEFAULT_FOV_MAX_DEG,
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
        """Checks the field of view of every configured camera.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the field of view statistics per camera.

        Raises:
            ValueError: If the configured range is not
                ``0 < fov_min_deg <= fov_max_deg < 180``.
            status.DataDefectError: If a camera is missing, its intrinsics
                are not finite, the focal length is not positive, or the
                field of view is out of range.
            status.EvidenceInsufficientError: If the field of view cannot be
                verified from the declared model, skew or video metadata.
        """
        cameras = self.params.get("cameras", DEFAULT_CAMERAS)
        fov_min_deg = float(
            self.params.get("fov_min_deg", _DEFAULT_FOV_MIN_DEG)
        )
        fov_max_deg = float(
            self.params.get("fov_max_deg", _DEFAULT_FOV_MAX_DEG)
        )

        if not (0.0 < fov_min_deg <= fov_max_deg < 180.0):
            raise ValueError(
                f"invalid FOV range: [{fov_min_deg}, {fov_max_deg}]"
            )

        if ctx.view is None:
            raise status.DataDefectError(
                "context has no data view",
                reason_code=status.MISSING_REQUIRED_ASSET,
            )
        view = ctx.view

        missing = [name for name in cameras if name not in view.list_cameras()]
        if missing:
            raise status.DataDefectError(
                f"required cameras missing: {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_cameras": missing},
                impact={"affected_cameras": len(missing), "ratio": 1.0},
                suggestion="check the camera config",
            )

        n_frames = view.frame_count()
        camera_details: dict[str, Any] = {}
        observed: dict[str, Any] = {}

        for camera in cameras:
            intrinsics = _pinhole_intrinsics(view, camera)
            width = _video_width(view, camera)
            fovs = _horizontal_fov_deg(intrinsics, width)
            worst = int(
                np.argmax(np.maximum(fov_min_deg - fovs, fovs - fov_max_deg))
            )
            fov_deg = float(fovs[worst])

            if fov_deg < fov_min_deg or fov_deg > fov_max_deg:
                raise status.DataDefectError(
                    f"camera {camera} horizontal FOV out of range: "
                    f"fov={fov_deg:.2f}° "
                    f"(limits [{fov_min_deg}°, {fov_max_deg}°])",
                    reason_code=reasons.FOV_OUT_OF_BOUNDS,
                    observed={"cam": camera, "fov_deg": fov_deg},
                    thresholds={
                        "fov_min_deg": fov_min_deg,
                        "fov_max_deg": fov_max_deg,
                    },
                    impact={
                        "affected_frames": n_frames,
                        "total_frames": n_frames,
                        "ratio": 1.0,
                    },
                    suggestion="check lens focal length and image resolution",
                )

            observed[camera] = {"fov_deg": fov_deg}
            camera_details[camera] = {
                "min": float(fovs.min()),
                "p50": float(np.median(fovs)),
                "max": float(fovs.max()),
                "threshold": [fov_min_deg, fov_max_deg],
                "first_invalid_frames": [],
            }

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"all camera FOVs within [{fov_min_deg}°, {fov_max_deg}°]"
            ),
            observed=observed,
            thresholds={"fov_min_deg": fov_min_deg, "fov_max_deg": fov_max_deg},
            details={"cameras": camera_details},
        )


def _pinhole_intrinsics(view: protocols.EpisodeView, camera: str) -> np.ndarray:
    """Loads the intrinsics of a camera that the pinhole formula applies to.

    Args:
        view: Episode view.
        camera: Camera name.

    Returns:
        The intrinsics as a float array of shape ``[T, 3, 3]``. Static
        intrinsics are returned with ``T == 1``.

    Raises:
        status.EvidenceInsufficientError: If the calibration declares no
            supported pinhole model or the intrinsics have a non-zero skew.
        status.DataDefectError: If the intrinsics are not finite or the
            smallest focal length is not positive.
    """
    payload = view.load_camera(camera)
    model = (payload.calibration or {}).get("intrinsic_model")
    if model not in _PINHOLE_MODELS:
        raise status.EvidenceInsufficientError(
            "pinhole FOV check lacks a supported camera model declaration",
            observed={"camera": camera, "intrinsic_model": model},
            evidence={
                "verification_performed": False,
                "acceptance_status": "incomplete",
            },
        )
    raw = payload.intrinsic
    if hasattr(raw, "numpy"):
        intrinsics = np.asarray(raw.numpy(), dtype=float)
    else:
        intrinsics = np.asarray(raw, dtype=float)

    if not np.isfinite(intrinsics).all():
        raise status.DataDefectError(
            f"camera {camera} intrinsics contain non-finite values",
            reason_code=reasons.NON_FINITE_INTRINSIC,
            observed={"cam": camera},
            suggestion="fix NaN/Inf values in the intrinsics",
        )

    intrinsics = intrinsics.reshape(-1, 3, 3)
    skews = intrinsics[:, 0, 1]
    fx = float(intrinsics[:, 0, 0].min())
    skew = float(skews[np.argmax(np.abs(skews))])

    if fx <= 0.0:
        raise status.DataDefectError(
            f"camera {camera} focal length is not positive (fx={fx})",
            reason_code=reasons.FOCAL_NON_POSITIVE,
            observed={"cam": camera, "fx": fx},
            suggestion="check the intrinsics focal length calibration",
        )

    if skew != 0.0:
        raise status.EvidenceInsufficientError(
            f"camera {camera} has non-zero skew ({skew}); boundary-ray "
            "projection must be verified",
            observed={"cam": camera, "skew": skew},
        )
    return intrinsics


def _video_width(view: protocols.EpisodeView, camera: str) -> int:
    """Returns the frame width of the video of a camera in pixels.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
        status.EvidenceInsufficientError: If the video metadata cannot be
            read.
    """
    try:
        info = view.video_info(camera)
    except status.DependencyMissingError:
        raise
    except _VIDEO_INFO_ERRORS as exc:
        raise status.EvidenceInsufficientError(
            f"camera {camera} lacks video metadata to compute "
            f"horizontal FOV: {exc}",
            observed={"cam": camera},
        ) from exc
    return int(info["width"] if isinstance(info, dict) else info.width)


def _horizontal_fov_deg(intrinsics: np.ndarray, width: int) -> np.ndarray:
    """Returns the horizontal field of view of each frame in degrees.

    The two half angles left and right of the principal point are added, so
    an off-centre principal point is handled correctly.

    Args:
        intrinsics: Pinhole intrinsics of shape ``[T, 3, 3]``.
        width: Image width in pixels.

    Returns:
        An array of shape ``[T]``.
    """
    fx = intrinsics[:, 0, 0]
    cx = intrinsics[:, 0, 2]
    return np.degrees(np.arctan(cx / fx) + np.arctan((width - cx) / fx))
