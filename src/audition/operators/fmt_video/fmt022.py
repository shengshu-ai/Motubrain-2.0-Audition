# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-022: image transform shape and crop validity of converted videos.

A crop is declared as normalised bounds ``top``, ``bottom``, ``left`` and
``right``. Once the bounds are clamped to [0, 1], a crop with
``top >= bottom`` or ``left >= right`` selects an empty frame region. The
check audits the conversion output in two ways:

1.  The crop declared in the conversion parameters
    (``ctx.conversion.params[crop_param]``, falling back to
    ``ctx.conversion_params``) must select a non-empty region after
    clamping. The declaration is either one global mapping of bounds or a
    mapping from camera to bounds.
2.  The frame width and height of each output video must be at least
    ``min_width`` and ``min_height``. A width or height of zero means an
    empty image region.

Both defects share the reason code ``FMT_IMAGE_TRANSFORM_EMPTY_CROP``. A
crop declaration that cannot be parsed is reported as insufficient evidence,
which results in a warning.
"""

from collections.abc import Mapping
import math
import types
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_video import _media
from audition.operators.fmt_video import reasons

# Crop bounds and the value each one takes when it is not declared.
_BOUNDS: Mapping[str, float] = types.MappingProxyType(
    {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}
)


class ImageTransformCropAudit(protocols.Operator):
    """Checks that crops are non-empty and output frames are large enough.

    The verdict is ``pass`` when every declared crop selects a non-empty
    region and every output video is at least ``min_width`` by
    ``min_height`` pixels. An empty crop or a too small output is a data
    defect (``FMT_IMAGE_TRANSFORM_EMPTY_CROP``), as is a missing or
    unreadable video (``MISSING_REQUIRED_ASSET``). A crop declaration that
    cannot be parsed is insufficient evidence, which results in a warning.
    Cameras without a declared crop are checked for frame size only.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose output videos are checked. Required.
        min_width: Smallest acceptable frame width in pixels.
        min_height: Smallest acceptable frame height in pixels.
        crop_param: Key of the crop declaration in the conversion
            parameters.
    """

    operator_id = "FMT-022"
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
                "cameras": _media.cameras_spec(),
                "min_width": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "minimum output frame width (pixels)",
                },
                "min_height": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "minimum output frame height (pixels)",
                },
                "crop_param": {
                    "type": "string",
                    "default": "crop",
                    "description": "crop declaration key in convert params",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the camera videos and the conversion report."""
        cameras = tuple(self.params.get("cameras") or ())
        return protocols.AssetRequirements(
            videos=cameras,
            conversion_report=True,
            note=(
                "reads output video size (av) and the crop declaration "
                "in the conversion params"
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Audits the declared crops and the frame size of each video.

        Args:
            ctx: Evaluation context holding the converted episode view and
                the conversion report.

        Returns:
            A passing report with the frame sizes and the clamped crops.

        Raises:
            status.InfrastructureError: If ``cameras`` is not configured or
                the context has no view.
            status.DependencyMissingError: If PyAV is not installed.
            status.DataDefectError: If a crop is empty or an output is too
                small (``FMT_IMAGE_TRANSFORM_EMPTY_CROP``), or a video is
                missing or unreadable (``MISSING_REQUIRED_ASSET``).
            status.EvidenceInsufficientError: If the crop declaration cannot
                be parsed.
        """
        cameras = _media.required_cameras(self.params, self.operator_id)
        view = _media.require_view(ctx, self.operator_id)
        min_width = int(self.params.get("min_width", 1))
        min_height = int(self.params.get("min_height", 1))
        declared, source = _declared_crop(
            ctx, self.params.get("crop_param", "crop")
        )
        problems: list[dict[str, str]] = []
        videos: dict[str, dict[str, Any]] = {}
        crops: dict[str, dict[str, Any]] = {}
        for camera in cameras:
            bounds = _camera_crop(declared, camera)
            if bounds is not None:
                region = _clamped_region(camera, bounds)
                crops[camera] = {**region, "source": source}
                if region["empty"]:
                    problems.append(
                        _media.problem(
                            camera,
                            "empty_crop_region",
                            f"crop region is empty: {region}",
                        )
                    )
            path = _media.resolve_video(view, camera)
            try:
                info = _media.probe(path)
            except _media.MediaReadError as exc:
                raise _media.unreadable_asset(camera, path, exc) from exc
            width, height = info["width"], info["height"]
            videos[camera] = {
                "width": width,
                "height": height,
                "path": str(path),
            }
            if width < min_width or height < min_height:
                problems.append(
                    _media.problem(
                        camera,
                        "output_too_small",
                        f"output frame {width}x{height} < "
                        f"{min_width}x{min_height}",
                    )
                )
        thresholds = {"min_width": min_width, "min_height": min_height}
        if problems:
            affected = sorted({entry["camera"] for entry in problems})
            raise status.DataDefectError(
                f"image transform yields empty/too-small regions: "
                f"cameras {affected}",
                reason_code=reasons.FMT_IMAGE_TRANSFORM_EMPTY_CROP,
                observed={
                    "problems": problems,
                    "videos": videos,
                    "crops": crops,
                },
                thresholds=thresholds,
                impact={"affected_cameras": affected},
                suggestion="fix the crop bounds in the conversion params "
                "(need top<bottom, left<right, within [0,1])",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"{len(cameras)} output video shapes and crops valid",
            observed={"videos": videos, "crops": crops},
            thresholds=thresholds,
        )


def _declared_crop(
    ctx: protocols.EvaluationContext, key: str
) -> tuple[Any, str | None]:
    """Finds the crop declaration in the conversion parameters.

    Args:
        ctx: Evaluation context.
        key: Key of the crop declaration.

    Returns:
        The declaration and where it was found: ``"conversion"`` for the
        parameters of the conversion report, ``"conversion_params"`` for the
        parameters of the context. Both are None without a declaration.
    """
    conversion = ctx.conversion
    if (
        conversion is not None
        and isinstance(conversion.params, dict)
        and key in conversion.params
    ):
        return conversion.params[key], "conversion"
    if key in (ctx.conversion_params or {}):
        return ctx.conversion_params[key], "conversion_params"
    return None, None


def _camera_crop(declared: Any, camera: str) -> Any:
    """Returns the crop bounds that apply to a camera, or None.

    A declaration that names any bound directly applies to every camera;
    otherwise it is read as a mapping from camera to bounds.

    Raises:
        status.EvidenceInsufficientError: If the declaration is not a
            mapping.
    """
    if declared is None:
        return None
    if not isinstance(declared, dict):
        raise status.EvidenceInsufficientError(
            f"crop declaration is not an object; cannot audit: {declared!r}",
            observed={"crop": repr(declared)},
        )
    if any(bound in declared for bound in _BOUNDS):
        return declared
    return declared.get(camera)


def _clamped_region(camera: str, bounds: Any) -> dict[str, Any]:
    """Clamps the crop bounds of a camera to [0, 1].

    Args:
        camera: Camera the bounds belong to.
        bounds: Mapping with any of ``top``, ``bottom``, ``left``, ``right``;
            missing bounds default to the full frame.

    Returns:
        The clamped bounds plus ``empty``, which tells whether the region
        has no area.

    Raises:
        status.EvidenceInsufficientError: If the bounds are not a mapping or
            a bound is not a finite number.
    """
    if not isinstance(bounds, dict):
        raise status.EvidenceInsufficientError(
            f"camera {camera} crop declaration is not an object: {bounds!r}",
            observed={"camera": camera},
        )
    region: dict[str, Any] = {}
    for name, default in _BOUNDS.items():
        value = bounds.get(name, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise status.EvidenceInsufficientError(
                f"camera {camera} crop bound {name}={value!r} is not finite; "
                "cannot audit",
                observed={
                    "camera": camera,
                    "crop": {key: repr(item) for key, item in bounds.items()},
                },
            )
        region[name] = min(1.0, max(0.0, float(value)))
    region["empty"] = (
        region["top"] >= region["bottom"] or region["left"] >= region["right"]
    )
    return region
