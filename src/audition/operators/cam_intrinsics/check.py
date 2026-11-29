# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CAM-001: validity of camera intrinsics.

Checks, for every configured camera, that:

- ``fx`` and ``fy`` are finite and positive;
- the ratio ``fx / fy`` lies within the configured bounds (``[0.5, 2.0]`` by
  default);
- the last row of the intrinsic matrix equals ``[0, 0, 1]`` within 1e-6;
- the principal point lies inside the image and, when enforced, within 10 %
  of the image size from the image centre (skipped for a camera without a
  video);
- declared distortion coefficients are finite and within the configured
  bounds.

Per-frame intrinsics ``[T, 3, 3]`` are checked for all frames at once and the
first offending frames are reported. The intrinsic model and the distortion
declaration are read from the calibration of the camera payload; an
undeclared model or missing distortion bounds give a warn verdict. A missing
video decoder is not treated as a missing video: the dependency error
propagates unchanged.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status

FOCAL_RATIO_INVALID = "FOCAL_RATIO_INVALID"
INTRINSIC_LAST_ROW_INVALID = "INTRINSIC_LAST_ROW_INVALID"
PRINCIPAL_POINT_INVALID = "PRINCIPAL_POINT_INVALID"
DISTORTION_INVALID = "DISTORTION_INVALID"
INTRINSIC_MODEL_UNDECLARED = "INTRINSIC_MODEL_UNDECLARED"
DISTORTION_BOUNDS_UNAVAILABLE = "DISTORTION_BOUNDS_UNAVAILABLE"

_DEFAULT_FOCAL_RATIO_BOUNDS = (0.5, 2.0)
_PRINCIPAL_OFFSET_RATIO = 0.1
_LAST_ROW_ATOL = 1e-6
_MAX_REPORTED_FRAMES = 20

# Intrinsic and distortion model names that need no distortion coefficients.
_DISTORTION_FREE_MODELS = ("pinhole", "none", None)

# Review notes. A note is "<camera>: <text>"; the text selects the reason code
# of the failure description built from it.
_NOTE_MODEL_UNDECLARED = "output intrinsic model undeclared"
_NOTE_BOUNDS_UNAVAILABLE = "distortion bounds unavailable"


class CameraIntrinsicValidityCheck(protocols.Operator):
    """Checks that camera intrinsics describe a valid pinhole projection.

    Each camera is checked in this order and the first violation fails the
    check: shape ``[3, 3]`` or ``[T, 3, 3]``, finite entries, positive focal
    lengths, ``fx / fy`` within `focal_ratio_bounds`, last row
    ``[0, 0, 1]``, principal point inside the image (only when the camera has
    a video), and distortion coefficients that are finite and within their
    bounds. A model other than ``pinhole`` or ``none`` without distortion
    coefficients also fails.

    The check passes when no camera has a violation or a review note. The
    verdict is warn when the intrinsics are valid but something could not be
    verified: the intrinsic model is undeclared, distortion coefficients have
    no bounds to compare with, or the principal point is off centre while
    `enforce_centered_principal` is off.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check. Required, at least one.
        profile: Profile whose ``payload.distortion_bounds`` maps a distortion
            model to its bounds.
        focal_ratio_bounds: Inclusive ``[min, max]`` bounds on ``fx / fy``.
        enforce_centered_principal: Whether a principal point further than
            10 % of the image size from the centre fails instead of adding a
            review note.
        distortion_bounds: Distortion bounds, either keyed by distortion
            model or one set that applies to every model. Bounds are
            ``{"max_abs": ...}`` or ``{"min": ..., "max": ...}``.
    """

    operator_id = "CAM-001"
    variant_id = "mbdf"
    version = "0.3.1"
    supported_formats = ("mbdf",)

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["cameras"],
            "properties": {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "profile": {"type": "object"},
                "focal_ratio_bounds": {
                    "type": "array",
                    "items": {"type": "number", "exclusiveMinimum": 0},
                    "minItems": 2,
                    "maxItems": 2,
                    "default": list(_DEFAULT_FOCAL_RATIO_BOUNDS),
                },
                "enforce_centered_principal": {
                    "type": "boolean",
                    "default": False,
                },
                "distortion_bounds": {"type": "object"},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the cameras and the calibration modality this reads."""
        cameras = tuple(self.params.get("cameras") or ())
        return protocols.AssetRequirements(
            cameras=cameras,
            modalities=(protocols.MODALITY_CAMERA_CALIBRATION,),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the intrinsics of every configured camera.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or a warn report listing what could not be
            verified.

        Raises:
            status.InfrastructureError: If the context has no episode view.
            status.DependencyMissingError: If the video decoder is not
                installed.
            status.DataDefectError: If no camera is configured, a camera is
                missing, or its intrinsics or distortion are invalid.
            ValueError: If `focal_ratio_bounds` is not a pair of positive,
                ordered numbers.
        """
        if ctx.view is None:
            raise status.InfrastructureError(
                "EvaluationContext.view must not be None"
            )
        view = ctx.view

        cameras = self.params.get("cameras")
        if not cameras:
            raise status.DataDefectError(
                "required camera list is empty",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"cameras": cameras},
                impact={"affected_cameras": 0, "ratio": 1.0},
                suggestion="configure the cameras list in the operator params",
            )
        missing = [name for name in cameras if name not in view.list_cameras()]
        if missing:
            raise status.DataDefectError(
                f"required cameras missing: {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_cameras": missing},
                impact={"affected_cameras": len(missing), "ratio": 1.0},
                suggestion="check the camera config or re-export the episode",
            )

        observed: dict[str, Any] = {}
        camera_details: dict[str, Any] = {}
        notes: list[str] = []
        default_frames = _state_frame_count(view)

        for camera in cameras:
            camera_details[camera], observed[camera] = self._check_camera(
                view, camera, default_frames, notes
            )

        if notes:
            return _review_report(notes, observed, camera_details)
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="all camera intrinsics are valid",
            observed=observed,
            details={
                "cameras": camera_details,
                "thresholds": _fixed_thresholds(),
            },
        )

    def _check_camera(
        self,
        view: protocols.EpisodeView,
        camera: str,
        default_frames: int,
        notes: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Runs every intrinsic check on one camera.

        Args:
            view: Episode view.
            camera: Camera name.
            default_frames: Number of frames that static intrinsics are
                broadcast to when the camera has no video.
            notes: Review notes of the run; notes of this camera are
                appended.

        Returns:
            A tuple ``(details, observed)`` with the report entries of the
            camera.

        Raises:
            status.DataDefectError: If any check fails.
        """
        payload = view.load_camera(camera)
        raw = payload.intrinsic
        if hasattr(raw, "numpy"):
            raw = np.asarray(raw.numpy(), dtype=float)
        else:
            raw = np.asarray(raw, dtype=float)

        info = _video_info(view, camera)
        video_frames = _video_frame_count(info)
        intrinsics = _as_frame_series(
            camera, raw, video_frames if video_frames > 0 else default_frames
        )

        n_frames = len(intrinsics)
        fx = intrinsics[:, 0, 0]
        fy = intrinsics[:, 1, 1]
        cx = intrinsics[:, 0, 2]
        cy = intrinsics[:, 1, 2]
        ratio = np.divide(fx, fy, out=np.full_like(fx, np.inf), where=fy != 0)
        last_row_error = np.max(
            np.abs(intrinsics[:, 2, :] - [0.0, 0.0, 1.0]), axis=1
        )

        _check_finite(camera, intrinsics, fx, fy)
        _check_focal_positive(camera, fx, fy)
        _check_focal_ratio(
            camera,
            fx,
            fy,
            ratio,
            self.params.get("focal_ratio_bounds", _DEFAULT_FOCAL_RATIO_BOUNDS),
        )
        _check_last_row(camera, intrinsics, last_row_error)

        # Without a video the image size is unknown, so the principal point
        # check is skipped; this keeps calibration-only episodes checkable.
        principal_offset_max: list[float] | None = None
        if info is not None:
            principal_offset_max = _check_principal_point(
                camera,
                cx,
                cy,
                info,
                bool(self.params.get("enforce_centered_principal", False)),
                notes,
            )

        calibration = payload.calibration
        model = _intrinsic_model(view, camera, calibration)
        if not model:
            notes.append(f"{camera}: {_NOTE_MODEL_UNDECLARED}")
        distortion = _check_distortion(
            camera, model, calibration, n_frames, self.params, notes
        )

        details = {
            "shape": list(intrinsics.shape),
            "fx": [float(np.min(fx)), float(np.max(fx))],
            "fy": [float(np.min(fy)), float(np.max(fy))],
            "fx_fy": [float(np.min(ratio)), float(np.max(ratio))],
            "principal_offset_max": principal_offset_max,
            "principal_point_check": (
                "checked"
                if principal_offset_max is not None
                else "skipped_no_video"
            ),
            "distortion": distortion,
            "first_invalid_frames": [],
        }
        observed = {
            "fx": {"value": float(fx[0]), "unit": "px"},
            "fy": {"value": float(fy[0]), "unit": "px"},
        }
        return details, observed


def _state_frame_count(view: protocols.EpisodeView) -> int:
    """Returns the state frame count, or 1 when it is unknown or empty."""
    try:
        count = view.frame_count()
    except (status.InfrastructureError, KeyError, IndexError, OSError):
        return 1
    return count if count > 0 else 1


def _video_info(view: protocols.EpisodeView, camera: str) -> Any | None:
    """Returns the video metadata of a camera, or None when it has no video.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
            It must propagate so that a missing dependency is not mistaken
            for a missing video.
    """
    try:
        return view.video_info(camera)
    except status.DependencyMissingError:
        raise
    except status.InfrastructureError:
        return None


def _video_frame_count(info: Any | None) -> int:
    """Returns the frame count declared by video metadata, or 0."""
    if info is None:
        return 0
    if isinstance(info, dict):
        return int(info.get("n_frames", 0))
    return int(getattr(info, "n_frames", 0))


def _as_frame_series(camera: str, raw: np.ndarray, length: int) -> np.ndarray:
    """Returns the intrinsics as a ``[T, 3, 3]`` series.

    Args:
        camera: Camera name.
        raw: Intrinsics of shape ``[3, 3]`` or ``[T, 3, 3]``.
        length: Number of frames a static ``[3, 3]`` matrix is broadcast to.

    Returns:
        The per-frame intrinsics.

    Raises:
        status.DataDefectError: If `raw` has any other shape. The reason code
            is ``NON_FINITE_INTRINSIC``.
    """
    if raw.ndim == 2:
        if raw.shape != (3, 3):
            raise status.DataDefectError(
                f"camera {camera} intrinsics must have shape (3,3) or "
                f"(T,3,3), got {raw.shape}",
                reason_code=status.NON_FINITE_INTRINSIC,
                observed={"cam": camera, "shape": list(raw.shape)},
                suggestion="fix the intrinsics shape to (3,3) or (T,3,3)",
            )
        return np.broadcast_to(raw, (length, 3, 3))
    if raw.ndim == 3:
        if raw.shape[1:] != (3, 3):
            raise status.DataDefectError(
                f"camera {camera} intrinsics must have shape (T,3,3), "
                f"got {raw.shape}",
                reason_code=status.NON_FINITE_INTRINSIC,
                observed={"cam": camera, "shape": list(raw.shape)},
                suggestion="fix the intrinsics shape to (T,3,3)",
            )
        return raw
    raise status.DataDefectError(
        f"camera {camera} intrinsics must be 2-D or 3-D, got {raw.ndim}-D",
        reason_code=status.NON_FINITE_INTRINSIC,
        observed={"cam": camera, "ndim": raw.ndim},
        suggestion="fix the intrinsics to [3,3] or [T,3,3]",
    )


def _first_frames(mask: np.ndarray) -> list[int]:
    """Returns the first frame indices where `mask` is true."""
    return np.flatnonzero(mask)[:_MAX_REPORTED_FRAMES].tolist()


def _frame_impact(mask: np.ndarray) -> dict[str, Any]:
    """Describes how many frames a per-frame violation mask covers."""
    return {
        "affected_frames": int(mask.sum()),
        "total_frames": len(mask),
        "ratio": float(mask.mean()),
    }


def _check_finite(
    camera: str, intrinsics: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> None:
    """Raises a data defect if any intrinsic entry is NaN or infinite."""
    non_finite = ~np.isfinite(intrinsics).all(axis=(1, 2))
    if not non_finite.any():
        return
    first_bad = int(np.flatnonzero(non_finite)[0])
    bad_fx = float(fx[first_bad])
    bad_fy = float(fy[first_bad])
    raise status.DataDefectError(
        f"camera {camera} intrinsics contain non-finite values: "
        f"fx={bad_fx} fy={bad_fy}",
        reason_code=status.NON_FINITE_INTRINSIC,
        observed={
            "cam": camera,
            "fx": {"value": bad_fx, "unit": "px"},
            "fy": {"value": bad_fy, "unit": "px"},
            "first_invalid_frames": _first_frames(non_finite),
        },
        impact=_frame_impact(non_finite),
        suggestion="drop the episode or fix its calibration data",
    )


def _check_focal_positive(camera: str, fx: np.ndarray, fy: np.ndarray) -> None:
    """Raises a data defect if a focal length is zero or negative."""
    non_positive = (fx <= 0) | (fy <= 0)
    if not non_positive.any():
        return
    first_bad = int(np.flatnonzero(non_positive)[0])
    bad_fx = float(fx[first_bad])
    bad_fy = float(fy[first_bad])
    axis = "fx" if bad_fx <= 0 else "fy"
    value = bad_fx if axis == "fx" else bad_fy
    raise status.DataDefectError(
        f"camera {camera} {axis} is {value} px; the pinhole model requires > 0",
        reason_code=status.FOCAL_NON_POSITIVE,
        observed={
            axis: {"value": value, "unit": "px"},
            "first_invalid_frames": _first_frames(non_positive),
        },
        thresholds={axis: {"operator": ">", "value": 0, "unit": "px"}},
        impact=_frame_impact(non_positive),
        suggestion="check the calibration values and re-check",
    )


def _check_focal_ratio(
    camera: str,
    fx: np.ndarray,
    fy: np.ndarray,
    ratio: np.ndarray,
    bounds: Any,
) -> None:
    """Raises a data defect if ``fx / fy`` leaves the configured bounds.

    Args:
        camera: Camera name.
        fx: Per-frame horizontal focal lengths.
        fy: Per-frame vertical focal lengths.
        ratio: Per-frame ``fx / fy``.
        bounds: The `focal_ratio_bounds` parameter, a ``[min, max]`` pair.

    Raises:
        ValueError: If `bounds` is not a pair of positive, ordered numbers.
        status.DataDefectError: If the ratio of any frame is out of bounds.
    """
    ratio_min, ratio_max = map(float, bounds)
    if not 0 < ratio_min <= ratio_max:
        raise ValueError("focal_ratio_bounds must be positive ordered bounds")
    out_of_bounds = (ratio < ratio_min) | (ratio > ratio_max)
    if not out_of_bounds.any():
        return
    first_bad = int(np.flatnonzero(out_of_bounds)[0])
    bad_ratio = float(ratio[first_bad])
    raise status.DataDefectError(
        f"camera {camera} focal length ratio out of range "
        f"(fx/fy = {bad_ratio:.3f}, "
        f"allowed [{ratio_min}, {ratio_max}])",
        reason_code=FOCAL_RATIO_INVALID,
        observed={
            "cam": camera,
            "fx": float(fx[first_bad]),
            "fy": float(fy[first_bad]),
            "ratio": bad_ratio,
            "first_invalid_frames": _first_frames(out_of_bounds),
        },
        thresholds={"ratio_min": ratio_min, "ratio_max": ratio_max},
        impact=_frame_impact(out_of_bounds),
        suggestion="check the sensor aspect ratio and intrinsics calibration",
    )


def _check_last_row(
    camera: str, intrinsics: np.ndarray, last_row_error: np.ndarray
) -> None:
    """Raises a data defect if the last row is not ``[0, 0, 1]``."""
    invalid = last_row_error > _LAST_ROW_ATOL
    if not invalid.any():
        return
    first_bad = int(np.flatnonzero(invalid)[0])
    bad_diff = float(last_row_error[first_bad])
    raise status.DataDefectError(
        f"camera {camera} intrinsics last row is not homogeneous "
        f"[0, 0, 1]: diff={bad_diff:.3e}",
        reason_code=INTRINSIC_LAST_ROW_INVALID,
        observed={
            "cam": camera,
            "last_row": intrinsics[first_bad, 2, :].tolist(),
            "diff": bad_diff,
            "first_invalid_frames": _first_frames(invalid),
        },
        thresholds={"last_row_atol": _LAST_ROW_ATOL},
        impact=_frame_impact(invalid),
        suggestion="fix the intrinsics last row to [0, 0, 1]",
    )


def _check_principal_point(
    camera: str,
    cx: np.ndarray,
    cy: np.ndarray,
    info: Any,
    enforce_centered: bool,
    notes: list[str],
) -> list[float]:
    """Checks the principal point against the image size of the video.

    A principal point outside the image always fails. One that is further
    than 10 % of the image size from the centre fails only when
    `enforce_centered` is set; otherwise a review note is added, because the
    offset may come from a crop or resize that cannot be verified here.

    Args:
        camera: Camera name.
        cx: Per-frame principal point x coordinates.
        cy: Per-frame principal point y coordinates.
        info: Video metadata with ``width`` and ``height``.
        enforce_centered: Whether an off-centre principal point fails.
        notes: Review notes of the run, appended to in place.

    Returns:
        The largest offsets ``[x, y]`` of the principal point from the image
        centre in pixels.

    Raises:
        status.DataDefectError: If the principal point is invalid. The reason
            code is ``PRINCIPAL_POINT_INVALID``.
    """
    if isinstance(info, dict):
        width, height = int(info["width"]), int(info["height"])
    else:
        width, height = int(info.width), int(info.height)
    offset_x = np.abs(cx - width / 2.0)
    offset_y = np.abs(cy - height / 2.0)
    offset_max = [float(np.max(offset_x)), float(np.max(offset_y))]
    outside = (cx < 0) | (cx >= width) | (cy < 0) | (cy >= height)
    off_center = (offset_x > _PRINCIPAL_OFFSET_RATIO * width) | (
        offset_y > _PRINCIPAL_OFFSET_RATIO * height
    )
    invalid = outside | (off_center if enforce_centered else False)
    if off_center.any() and not enforce_centered:
        notes.append(
            f"{camera}: principal point off center; "
            "crop/resize reference not verified"
        )
    if invalid.any():
        first_bad = int(np.flatnonzero(invalid)[0])
        bad_cx = float(cx[first_bad])
        bad_cy = float(cy[first_bad])
        raise status.DataDefectError(
            f"camera {camera} principal point off center or out of bounds: "
            f"(cx={bad_cx}, cy={bad_cy}), image size ({width}, {height})",
            reason_code=PRINCIPAL_POINT_INVALID,
            observed={
                "cam": camera,
                "cx": bad_cx,
                "cy": bad_cy,
                "width": width,
                "height": height,
                "offset": [
                    float(offset_x[first_bad]),
                    float(offset_y[first_bad]),
                ],
                "first_invalid_frames": _first_frames(invalid),
            },
            thresholds={"principal_offset_ratio": _PRINCIPAL_OFFSET_RATIO},
            impact=_frame_impact(invalid),
            suggestion="check that the principal point matches the resolution",
        )
    return offset_max


def _intrinsic_model(
    view: protocols.EpisodeView, camera: str, calibration: Any
) -> Any:
    """Returns the declared intrinsic model of a camera, if any.

    The calibration of the camera payload takes precedence. Only its
    ``intrinsic_model`` key counts: the name of a distortion model is not a
    declaration of the intrinsic model. The camera entry of
    ``quality_context.cameras`` in the metadata is the fallback.
    """
    meta_camera = (
        (getattr(view, "meta", None) or {})
        .get("quality_context", {})
        .get("cameras", {})
        .get(camera, {})
    )
    model = None
    if isinstance(calibration, dict):
        model = calibration.get("intrinsic_model")
    if model is None and isinstance(meta_camera, dict):
        model = meta_camera.get("intrinsic_model") or meta_camera.get("model")
    return model


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Returns the value of the first key present in `mapping`, or None."""
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _distortion_declaration(calibration: Any) -> tuple[Any, Any]:
    """Extracts the distortion model and coefficients from a calibration.

    The distortion may be declared as a ``distortion`` mapping with its own
    model and coefficients, as a bare ``distortion`` coefficient list, or as
    top-level ``distortion_model`` and ``D`` keys.

    Returns:
        A tuple ``(model, coefficients)``; either may be None.
    """
    if not isinstance(calibration, dict):
        return None, None
    model = calibration.get("distortion_model") or calibration.get("model")
    nested = calibration.get("distortion")
    if isinstance(nested, dict):
        model = nested.get("model") or nested.get("distortion_model") or model
        return model, _first_present(nested, ("coefficients", "D", "param"))
    if isinstance(nested, (list, tuple, np.ndarray)):
        return model, nested
    return model, _first_present(calibration, ("D", "coefficients", "param"))


def _distortion_bounds(params: dict[str, Any], distortion_model: Any) -> Any:
    """Looks up the distortion bounds configured for a distortion model.

    The ``profile`` parameter is consulted first, then the
    ``distortion_bounds`` parameter, which is either keyed by distortion
    model or a single set of bounds for every model.

    Returns:
        The bounds mapping, or None when none is configured.
    """
    bounds = None
    profile = params.get("profile")
    if isinstance(profile, dict):
        profile_payload = profile.get("payload", {})
        bounds = profile_payload.get("distortion_bounds", {}).get(
            distortion_model
        )
    if bounds is None and "distortion_bounds" in params:
        configured = params["distortion_bounds"]
        if (
            distortion_model
            and isinstance(configured, dict)
            and distortion_model in configured
        ):
            bounds = configured[distortion_model]
        elif isinstance(configured, dict):
            bounds = configured
    return bounds


def _check_distortion(
    camera: str,
    model: Any,
    calibration: Any,
    n_frames: int,
    params: dict[str, Any],
    notes: list[str],
) -> dict[str, Any]:
    """Checks the declared distortion coefficients of a camera.

    Args:
        camera: Camera name.
        model: Declared intrinsic model, or None.
        calibration: Calibration of the camera payload.
        n_frames: Number of intrinsic frames; per-frame coefficients
            ``[T, D]`` must have this many rows.
        params: Operator parameters, the source of the distortion bounds.
        notes: Review notes of the run; a note is appended when no bounds
            are configured for the coefficients.

    Returns:
        The distortion entry of the report details; empty when the camera
        declares no distortion coefficients.

    Raises:
        status.DataDefectError: If the coefficients have a wrong shape, are
            not finite or exceed their bounds, or if the intrinsic model
            needs coefficients and none are declared. The reason code is
            ``DISTORTION_INVALID``.
    """
    distortion_model, raw_coefficients = _distortion_declaration(calibration)
    has_coefficients = raw_coefficients is not None and (
        len(raw_coefficients) > 0
        or (distortion_model not in _DISTORTION_FREE_MODELS)
    )
    if not has_coefficients:
        if model not in _DISTORTION_FREE_MODELS:
            raise status.DataDefectError(
                f"camera {camera}: model {model} requires "
                "distortion coefficients",
                reason_code=DISTORTION_INVALID,
                observed={"cam": camera, "model": model},
                suggestion=f"provide distortion coefficients for model {model}",
            )
        return {}

    coefficients = np.asarray(raw_coefficients, dtype=float)
    if (
        coefficients.ndim not in (1, 2)
        or not coefficients.size
        or (coefficients.ndim == 2 and len(coefficients) != n_frames)
    ):
        raise status.DataDefectError(
            f"camera {camera} distortion coefficients must be [D] or "
            f"[T, D], got {coefficients.shape}",
            reason_code=DISTORTION_INVALID,
            observed={"cam": camera, "shape": list(coefficients.shape)},
            suggestion="check the distortion coefficient shape",
        )
    if not np.isfinite(coefficients).all():
        raise status.DataDefectError(
            f"camera {camera} has non-finite distortion coefficients",
            reason_code=DISTORTION_INVALID,
            observed={"cam": camera, "coeff": raw_coefficients},
            impact={
                "affected_frames": n_frames,
                "total_frames": n_frames,
                "ratio": 1.0,
            },
            suggestion="check the camera distortion coefficients",
        )
    max_abs = float(np.max(np.abs(coefficients)))
    details: dict[str, Any] = {"finite": True, "max_abs": max_abs}

    bounds = _distortion_bounds(params, distortion_model)
    if bounds is None:
        notes.append(f"{camera}: {_NOTE_BOUNDS_UNAVAILABLE}")
    elif "max_abs" in bounds:
        if np.any(np.abs(coefficients) > np.asarray(bounds["max_abs"])):
            raise status.DataDefectError(
                f"camera {camera} distortion coefficients exceed max_abs",
                reason_code=DISTORTION_INVALID,
                observed={"cam": camera, "max_abs": max_abs},
                thresholds={"max_abs": bounds["max_abs"]},
                suggestion="check the camera distortion calibration",
            )
    else:
        lower = np.asarray(bounds.get("min", -np.inf))
        upper = np.asarray(bounds.get("max", np.inf))
        if np.any((coefficients < lower) | (coefficients > upper)):
            raise status.DataDefectError(
                f"camera {camera} distortion coefficients outside [min, max]",
                reason_code=DISTORTION_INVALID,
                observed={"cam": camera, "coeff": raw_coefficients},
                thresholds={
                    "min": bounds.get("min"),
                    "max": bounds.get("max"),
                },
                suggestion="check the camera distortion calibration",
            )
    details["bounds"] = bounds
    return details


def _fixed_thresholds() -> dict[str, Any]:
    """Returns the built-in thresholds recorded in the report details."""
    return {
        "fx_fy": list(_DEFAULT_FOCAL_RATIO_BOUNDS),
        "principal_offset_ratio": _PRINCIPAL_OFFSET_RATIO,
        "last_row_atol": _LAST_ROW_ATOL,
    }


def _review_failure(
    note: str, camera_details: dict[str, Any]
) -> reporting.FailureDescription:
    """Builds the failure description of one review note.

    Args:
        note: Review note in the form ``"<camera>: <text>"``.
        camera_details: Report details per camera, the source of the
            observed distortion magnitude.

    Returns:
        A failure description whose reason code depends on the note text.
    """
    camera = note.split(":", maxsplit=1)[0]
    if _NOTE_MODEL_UNDECLARED in note:
        return reporting.FailureDescription(
            summary=f"camera {camera} declares no intrinsic model",
            detail=note,
            reason_code=INTRINSIC_MODEL_UNDECLARED,
            quantification_note=(
                "an undeclared intrinsic model is missing qualitative "
                "metadata; no frame-level quantity"
            ),
            suggestion=(
                "declare camera_calibration.intrinsic_model in "
                "quality_manifest.json"
            ),
        )
    if _NOTE_BOUNDS_UNAVAILABLE in note:
        distortion = camera_details.get(camera, {}).get("distortion", {})
        has_magnitude = "max_abs" in distortion
        return reporting.FailureDescription(
            summary=f"camera {camera} distortion bounds unavailable",
            detail=note,
            reason_code=DISTORTION_BOUNDS_UNAVAILABLE,
            observed=(
                {"max_abs": distortion.get("max_abs")}
                if has_magnitude
                else None
            ),
            quantification_note=(
                None if has_magnitude else "no observed distortion coefficients"
            ),
            suggestion=(
                "configure distortion_bounds in the profile or operator params"
            ),
        )
    return reporting.FailureDescription(
        summary=f"camera check needs review: {note}",
        detail=note,
        reason_code=status.EVIDENCE_INSUFFICIENT,
        quantification_note="no quantitative data for the review item",
        suggestion="manually check the camera calibration data",
    )


def _review_report(
    notes: list[str],
    observed: dict[str, Any],
    camera_details: dict[str, Any],
) -> reporting.OperatorReport:
    """Builds the warn report for intrinsics that need manual review.

    The report-level reason code is that of the first note. Verification
    counts as partial when a model or distortion bounds declaration is
    missing.
    """
    failures = [_review_failure(note, camera_details) for note in notes]
    partially_verified = any(
        _NOTE_MODEL_UNDECLARED in note or _NOTE_BOUNDS_UNAVAILABLE in note
        for note in notes
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="warn",
        reason_code=failures[0].reason_code,
        verification_status="partial" if partially_verified else None,
        summary=f"camera intrinsics need review: {'; '.join(notes)}",
        failures=failures,
        observed=observed,
        details={
            "cameras": camera_details,
            "thresholds": _fixed_thresholds(),
            "review_required": True,
            "review_reasons": notes,
        },
    )
