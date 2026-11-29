# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-018: constructibility of camera intrinsics.

Decides whether the rectification input can be built from the intrinsics of
each camera:

- the intrinsics must have the shape ``(3, 3)`` or ``(T, 3, 3)`` with
  ``T >= 1``, otherwise ``FMT_INTRINSIC_INVALID_SHAPE``;
- the ``intrinsic_model`` that the converter declared for the camera under
  ``camera_calibration`` in ``quality_manifest.json`` must equal
  ``require_rectification_model``, because rectification supports only that
  output model. A different model is ``FMT_RECTIFICATION_MODEL_MISMATCH``, an
  undeclared model gives a warn with ``INTRINSIC_MODEL_UNDECLARED``, and an
  empty ``require_rectification_model`` turns the model check off.

Numerical validity (finite values, positive focal lengths, last row,
principal point) belongs to CAM-001; this operator only decides whether the
intrinsics can be built at all.
"""

import copy
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_camera import _common

FMT_INTRINSIC_INVALID_SHAPE = "FMT_INTRINSIC_INVALID_SHAPE"
FMT_RECTIFICATION_MODEL_MISMATCH = "FMT_RECTIFICATION_MODEL_MISMATCH"
INTRINSIC_MODEL_UNDECLARED = "INTRINSIC_MODEL_UNDECLARED"

_DEFAULT_RECTIFICATION_MODEL = "pinhole"


def _intrinsic_form(array: np.ndarray) -> str | None:
    """Classifies the layout of an intrinsic array.

    Returns:
        ``"static"`` for ``(3, 3)``, ``"per_frame_constant"`` for
        ``(T, 3, 3)`` whose frames are all equal, ``"per_frame"`` for
        ``(T, 3, 3)`` that varies, or None for any other shape.
    """
    if array.shape == (3, 3):
        return "static"
    if array.ndim == 3 and array.shape[1:] == (3, 3) and array.shape[0] >= 1:
        if array.shape[0] == 1 or np.allclose(array, array[0], equal_nan=True):
            return "per_frame_constant"
        return "per_frame"
    return None


class IntrinsicConstructibilityCheck(protocols.Operator):
    """Checks that camera intrinsics can be used to build rectification.

    Every configured camera needs intrinsics of shape ``(3, 3)`` or
    ``(T, 3, 3)`` and a declared intrinsic model equal to
    `require_rectification_model`.

    The check passes when all cameras qualify. It fails when a camera or its
    calibration payload is missing or unreadable, the intrinsics have another
    shape, or the declared model differs from the required one; the first
    failing camera decides the reason code and all failing cameras are
    listed. The verdict is warn when the shapes are valid but a camera
    declares no intrinsic model.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check. Required, at least one.
        require_rectification_model: Intrinsic model that rectification
            needs. An empty string disables the model check.
    """

    operator_id = "FMT-018"
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["cameras"],
            "properties": {
                "cameras": copy.deepcopy(_common.CAMERAS_SPEC),
                "require_rectification_model": {
                    "type": "string",
                    "default": _DEFAULT_RECTIFICATION_MODEL,
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the cameras and the calibration modality this reads."""
        return protocols.AssetRequirements(
            cameras=tuple(self.params.get("cameras") or ()),
            modalities=(protocols.MODALITY_CAMERA_CALIBRATION,),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the intrinsic shape and model of every configured camera.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the shape and layout of each camera.

        Raises:
            status.InfrastructureError: If the context has no episode view.
            status.DataDefectError: If a camera is missing or unreadable, or
                its intrinsics cannot be built.
            status.EvidenceInsufficientError: If a camera declares no
                intrinsic model while one is required.
        """
        view = _common.require_view(ctx)
        cameras = _common.require_cameras(self.params, view)
        required_model = (
            self.params.get(
                "require_rectification_model", _DEFAULT_RECTIFICATION_MODEL
            )
            or ""
        )

        details: dict[str, Any] = {}
        failures: dict[str, dict[str, Any]] = {}
        undeclared: list[str] = []
        for camera in cameras:
            payload = _common.load_camera(view, camera)
            array, shape = _common.as_array(payload.intrinsic)
            form = _intrinsic_form(array) if array is not None else None
            if form is None:
                failures[camera] = {
                    "reason_code": FMT_INTRINSIC_INVALID_SHAPE,
                    "shape": shape,
                    "numeric": array is not None,
                }
                continue
            calibration = (
                payload.calibration
                if isinstance(payload.calibration, dict)
                else {}
            )
            model = calibration.get("intrinsic_model")
            details[camera] = {
                "shape": shape,
                "form": form,
                "intrinsic_model": model,
            }
            if not required_model:
                continue
            if not model:
                undeclared.append(camera)
            elif str(model) != required_model:
                failures[camera] = {
                    "reason_code": FMT_RECTIFICATION_MODEL_MISMATCH,
                    "intrinsic_model": model,
                    "required": required_model,
                }

        if failures:
            raise _failure_error(failures, required_model, len(cameras))
        if undeclared:
            raise status.EvidenceInsufficientError(
                f"cameras {undeclared} declare no intrinsic_model; cannot "
                f"confirm {required_model!r} rectification inputs can be built",
                reason_code=INTRINSIC_MODEL_UNDECLARED,
                observed={"undeclared_cameras": undeclared, "cameras": details},
                thresholds={"require_rectification_model": required_model},
                suggestion=(
                    "declare intrinsic_model under camera_calibration in "
                    "quality_manifest.json"
                ),
            )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary=f"{len(cameras)} camera intrinsics can be built",
            observed={
                camera: {"shape": entry["shape"], "form": entry["form"]}
                for camera, entry in details.items()
            },
            thresholds={"require_rectification_model": required_model or None},
            details={"cameras": details},
        )


def _failure_error(
    failures: dict[str, dict[str, Any]],
    required_model: str,
    n_cameras: int,
) -> status.DataDefectError:
    """Builds the data defect for cameras whose intrinsics cannot be built.

    Args:
        failures: Failure entry per camera, in check order. The first entry
            supplies the reason code and the message.
        required_model: Required intrinsic model; empty when unchecked.
        n_cameras: Number of configured cameras.

    Returns:
        The exception to raise.
    """
    first_camera, first = next(iter(failures.items()))
    code = first["reason_code"]
    if code == FMT_INTRINSIC_INVALID_SHAPE:
        message = (
            f"camera {first_camera} intrinsics must have shape (3,3) or "
            f"(T,3,3), got {first['shape']}"
        )
        suggestion = "fix converter intrinsics output to [3,3] or [T,3,3]"
    else:
        message = (
            f"camera {first_camera} intrinsic model "
            f"{first['intrinsic_model']!r} does not match "
            f"the required rectification model {required_model!r}; "
            "cannot build rectification inputs"
        )
        suggestion = (
            "check intrinsic_model in quality_manifest.camera_calibration "
            "or adjust the params"
        )
    return status.DataDefectError(
        message,
        reason_code=code,
        observed={"cameras": failures},
        thresholds={
            "shapes": ["3x3", "Tx3x3"],
            "require_rectification_model": required_model or None,
        },
        impact={
            "affected_cameras": len(failures),
            "total_cameras": n_cameras,
            "ratio": len(failures) / n_cameras,
        },
        suggestion=suggestion,
    )
