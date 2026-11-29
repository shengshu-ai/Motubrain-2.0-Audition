# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers shared by FMT-018 and FMT-019.

Contains the `cameras` parameter schema and structured access to the episode
view, the camera list and the camera payloads, so that defective input
surfaces as a data defect rather than an unhandled exception.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import status

# The `cameras` parameter is required, needs at least one camera and has no
# default. Copy the schema before handing it out.
CAMERAS_SPEC = {"type": "array", "items": {"type": "string"}, "minItems": 1}

# Failures of the camera list lookup that mean the metadata is unreadable.
_CAMERA_LIST_ERRORS = (
    status.InfrastructureError,
    OSError,
    ValueError,
    TypeError,
    AttributeError,
)


def require_view(ctx: protocols.EvaluationContext) -> protocols.EpisodeView:
    """Returns the episode view of the context.

    Raises:
        status.InfrastructureError: If the context has no view; checks that
            run after conversion need the converted episode.
    """
    if ctx.view is None:
        raise status.InfrastructureError(
            "EvaluationContext.view must not be None "
            "(post_convert needs an MBDF view)"
        )
    return ctx.view


def require_cameras(
    params: dict[str, Any], view: protocols.EpisodeView
) -> list[str]:
    """Returns the configured cameras after checking that they are declared.

    Args:
        params: Operator parameters; `cameras` is required and non-empty.
        view: Episode view whose metadata declares the available cameras.

    Returns:
        The configured camera names.

    Raises:
        status.DependencyMissingError: If reading the camera list needs a
            dependency that is not installed.
        status.DataDefectError: If no camera is configured, the camera list
            cannot be read, or a configured camera is not declared. The
            reason code is ``MISSING_REQUIRED_ASSET``.
    """
    cameras = list(params.get("cameras") or [])
    if not cameras:
        raise status.DataDefectError(
            "required camera list is empty",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"cameras": cameras},
            impact={"affected_cameras": 0, "ratio": 1.0},
            suggestion="set the cameras list explicitly in the operator params",
        )
    try:
        declared = view.list_cameras()
    except status.DependencyMissingError:
        raise
    except _CAMERA_LIST_ERRORS as exc:
        raise status.DataDefectError(
            f"failed to read the camera list: {exc}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"error": str(exc)},
            suggestion="check the cameras field in meta.json",
        ) from exc
    missing = [name for name in cameras if name not in declared]
    if missing:
        raise status.DataDefectError(
            f"required cameras missing: {missing}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={
                "missing_cameras": missing,
                "declared_cameras": list(declared),
            },
            impact={
                "affected_cameras": len(missing),
                "total_cameras": len(cameras),
                "ratio": len(missing) / len(cameras),
            },
            suggestion="check the camera config or re-export the episode",
        )
    return cameras


def load_camera(
    view: protocols.EpisodeView, camera: str
) -> protocols.CameraPayload:
    """Loads the payload of a camera, reporting unreadable input as a defect.

    Any failure other than a missing dependency is a defect of the input: a
    corrupt ``camera.pt``, an absent camera, an entry that is not a mapping,
    or an entry without the ``intrinsic`` key.

    Args:
        view: Episode view.
        camera: Camera name.

    Returns:
        The camera payload.

    Raises:
        status.DependencyMissingError: If a required dependency is not
            installed.
        status.DataDefectError: If the payload cannot be read. The reason
            code is ``MISSING_REQUIRED_ASSET``.
    """
    try:
        return view.load_camera(camera)
    except status.DependencyMissingError:
        raise
    except Exception as exc:
        raise status.DataDefectError(
            f"camera {camera} calibration payload unreadable: "
            f"{type(exc).__name__}: {exc}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={
                "cam": camera,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            suggestion="check the camera entry in camera.pt "
            "(must be a dict with intrinsic)",
        ) from exc


def as_array(value: Any) -> tuple[np.ndarray | None, list[int] | None]:
    """Converts a tensor or nested list to a float64 array.

    Args:
        value: Tensor, array or nested list; may be None.

    Returns:
        A tuple ``(array, shape)``. For a value that is not numeric the array
        is None and the shape is that of the original value when it has one,
        otherwise None.
    """
    if value is None:
        return None, None
    try:
        raw = (
            value.detach().cpu().numpy() if hasattr(value, "detach") else value
        )
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        shape = getattr(value, "shape", None)
        return None, list(shape) if shape is not None else None
    return array, list(array.shape)
