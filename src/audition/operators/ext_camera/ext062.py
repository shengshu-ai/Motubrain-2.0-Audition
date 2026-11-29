# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-062: video resolution against calibration declarations.

For every camera the stream header of the video is read and only the first
frame is decoded, which yields the decoded size, pixel format, sample aspect
ratio and display rotation without a full decode. These are compared with
the declared video dimensions, calibration metadata and the
principal point of the intrinsics:

- declared and decoded size differ: fail (a width/height swap is flagged
  separately, as it suggests a rotation that the geometry was not updated
  for);
- principal point outside the decoded image: fail (the intrinsics do not
  match this resolution, for example after an unrecorded resize or crop);
- principal point further from the image centre than
  ``max_principal_offset_ratio``: warn (possibly an unrecorded crop, possibly
  legitimate);
- display rotation tag or non-square pixels in the container: warn (the
  geometry mapping must be confirmed to account for them).

When no resolution is declared only the principal point is checked, and the
report details say so.
"""

import copy
import fractions
from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_camera import common
from audition.operators.ext_camera import reasons

_DEFAULT_MAX_PRINCIPAL_OFFSET_RATIO = 0.1


def probe_video(path: str) -> dict[str, Any]:
    """Reads the stream header of a video and decodes its first frame.

    Args:
        path: Path of the video file.

    Returns:
        A dict with ``coded_width``, ``coded_height``, ``pix_fmt``, ``sar``
        (sample aspect ratio as a string, or None), the decoded ``width`` and
        ``height``, and ``rotation`` in degrees.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
        status.DataDefectError: If the video has no decodable frame.
        status.InfrastructureError: If the video cannot be opened or decoded.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            "EXT-062 requires PyAV (pip install av)"
        ) from exc
    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            codec = stream.codec_context
            probe: dict[str, Any] = {
                "coded_width": int(codec.width),
                "coded_height": int(codec.height),
                "pix_fmt": codec.pix_fmt,
                "sar": str(stream.sample_aspect_ratio)
                if stream.sample_aspect_ratio
                else None,
            }
            rotation_tag = (stream.metadata or {}).get("rotate")
            frame = next(container.decode(stream), None)
            if frame is None:
                raise status.DataDefectError(
                    f"video {path} has no decodable frames",
                    reason_code=reasons.EXT_CAMERA_RESOLUTION_MISMATCH,
                )
            probe["width"] = int(frame.width)
            probe["height"] = int(frame.height)
            frame_rotation = getattr(frame, "rotation", None)
            if frame_rotation:
                probe["rotation"] = int(frame_rotation)
            elif rotation_tag:
                probe["rotation"] = int(float(rotation_tag))
            else:
                probe["rotation"] = 0
            return probe
    except (av.error.FFmpegError, StopIteration) as exc:
        raise status.InfrastructureError(
            f"video {path} cannot be probed: {exc}"
        ) from exc


def _declared_resolution(
    calibration: dict[str, Any], context: dict[str, Any]
) -> tuple[int, int] | None:
    """Returns the declared ``(width, height)`` of a camera, if any.

    The calibration takes precedence over the quality context.
    """
    for source in (calibration, context):
        width, height = source.get("width"), source.get("height")
        if isinstance(width, int | float) and isinstance(height, int | float):
            return int(width), int(height)
    return None


class ResolutionConsistencyCheck(protocols.Operator):
    """Checks the decoded video size and orientation against declarations.

    The first frame of each camera video is decoded and compared with the
    declared resolution and with the principal point of the intrinsics; see
    the module docstring for the individual checks.

    The check passes when no camera has a finding. It fails when the decoded
    size differs from the declared one or the principal point lies outside
    the decoded image, and also when a configured camera or its video is
    missing. The verdict is warn when the only findings are an off-centre
    principal point, a display rotation tag or non-square pixels, or when no
    camera is configured.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check. Required, at least one.
        max_principal_offset_ratio: Largest accepted offset of the principal
            point from the image centre, as a fraction of the image size.
    """

    operator_id = "EXT-062"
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
                "cameras": copy.deepcopy(common.CAMERAS_SPEC),
                "max_principal_offset_ratio": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": _DEFAULT_MAX_PRINCIPAL_OFFSET_RATIO,
                },
            },
            "required": ["cameras"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the cameras, videos and modalities this reads."""
        cameras = tuple(self.params.get("cameras") or ())
        return protocols.AssetRequirements(
            cameras=cameras,
            videos=cameras,
            modalities=(
                protocols.MODALITY_CAMERA_CALIBRATION,
                protocols.MODALITY_VIDEO,
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Probes every camera video and collects the findings.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A report whose verdict is the most severe finding.

        Raises:
            status.DataDefectError: If the view, a configured camera or the
                video of a camera is missing.
            status.EvidenceInsufficientError: If no camera is configured.
            status.DependencyMissingError: If the video decoder is not
                installed.
        """
        view = common.require_view(ctx)
        cameras = common.cameras_param(self.params)
        common.require_cameras(view, cameras)
        max_offset_ratio = float(
            self.params.get(
                "max_principal_offset_ratio",
                _DEFAULT_MAX_PRINCIPAL_OFFSET_RATIO,
            )
        )
        try:
            manifest = view.load_json("quality_manifest.json")
        except dataview.DataAccessError as exc:
            if exc.availability != "missing":
                raise
            manifest = {}
        videos = manifest.get("videos") or {}
        findings = common.Findings()
        details: dict[str, Any] = {"cameras": {}}
        for camera in cameras:
            try:
                info = view.video_info(camera)
            except status.InfrastructureError as exc:
                if isinstance(exc, status.DependencyMissingError):
                    raise
                raise status.DataDefectError(
                    f"camera {camera} has no matching video: {exc}",
                    reason_code=reasons.EXT_CAMERA_RESOLUTION_MISMATCH,
                    observed={"camera": camera},
                ) from exc
            probe = probe_video(info["path"])
            payload = view.load_camera(camera)
            intrinsic = common.to_numpy(payload.intrinsic)
            declared = _declared_resolution(
                payload.calibration or {}, common.camera_context(view, camera)
            )
            video_size = _declared_resolution(videos.get(camera) or {}, {})
            camera_details = _check_camera(
                camera,
                probe,
                intrinsic,
                video_size or declared,
                max_offset_ratio,
                findings,
            )
            if video_size and declared and declared != video_size:
                _check_dimensions(
                    camera, probe["width"], probe["height"], declared, findings
                )
            camera_details["video_declaration"] = video_size
            _check_resize_basis(
                camera, payload.calibration or {}, camera_details, findings
            )
            details["cameras"][camera] = camera_details
        return findings.report(
            pass_summary=(
                "decoded video size/orientation match the declaration and "
                "intrinsics"
            ),
            issue_summary="camera image geometry needs review",
            details=details,
            thresholds={"max_principal_offset_ratio": max_offset_ratio},
        )


def _check_resize_basis(camera, calibration, details, findings):
    """Records how the calibration size relates to the decoded image."""
    target = calibration.get("image_resolution")
    original = calibration.get("calibration_resolution")
    if target is not None:
        if not _valid_size(target):
            raise status.DataDefectError(
                f"invalid image resolution for {camera}"
            )
        _check_dimensions(
            camera, details["width"], details["height"], tuple(target), findings
        )
    if original is None:
        return
    if not _valid_size(original):
        raise status.DataDefectError(
            f"invalid calibration resolution for {camera}"
        )
    size = [details["width"], details["height"]]
    details["calibration_resolution"] = original
    details["image_resolution"] = target
    details["image_geometry"] = calibration.get("image_geometry")
    basis = calibration.get("resolution_basis")
    details["resolution_basis"] = basis
    details["output_to_calibration_size_ratio"] = [
        actual / reference
        for actual, reference in zip(size, original, strict=True)
    ]
    if size != list(original) and str(basis or "").lower().startswith(
        "assumed"
    ):
        findings.add(
            "warn",
            reasons.EXT_CAMERA_RESIZE_BASIS_ASSUMED,
            f"camera {camera} calibration size after resizing is assumed",
            observed={
                "decoded": size,
                "calibration_resolution": original,
                "basis": basis,
            },
            suggestion=(
                "Verify the calibration size and the pixel coordinates of K "
                "against the camera export."
            ),
        )


def _valid_size(value):
    """Whether a stored [width, height] is a positive integer pair."""
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(v) is int and v > 0 for v in value)
    )


def _check_dimensions(camera, width, height, declared, findings):
    """Compares a declared output resolution to the decoded image."""
    if declared and declared != (width, height):
        swapped = declared == (height, width)
        findings.add(
            "fail",
            reasons.EXT_CAMERA_RESOLUTION_MISMATCH,
            f"camera {camera} decoded size {width}x{height} does not match the "
            f"declared {declared[0]}x{declared[1]}"
            + (
                " (width and height swapped; geometry mapping likely not "
                "updated after rotation)"
                if swapped
                else ""
            ),
            observed={
                "camera": camera,
                "decoded": [width, height],
                "declared": list(declared),
                "swapped": swapped,
            },
            suggestion=(
                "Update calibration and metadata after "
                "rotating/cropping/scaling"
            ),
        )


def _check_camera(
    camera: str,
    probe: dict[str, Any],
    intrinsic: np.ndarray,
    declared: tuple[int, int] | None,
    max_offset_ratio: float,
    findings: common.Findings,
) -> dict[str, Any]:
    """Compares the probed video of one camera with its declarations.

    Intrinsics that are not a single ``[3, 3]`` matrix end the comparison
    after the resolution check: the principal point, rotation and pixel
    aspect checks are skipped for that camera.

    Args:
        camera: Camera name.
        probe: Result of `probe_video`.
        intrinsic: Intrinsics of the camera.
        declared: Declared ``(width, height)``, or None.
        max_offset_ratio: Largest accepted principal point offset ratio.
        findings: Collector that findings are added to.

    Returns:
        The report details of the camera.
    """
    width, height = probe["width"], probe["height"]
    details = {
        **probe,
        "declared": list(declared) if declared else None,
        "declared_note": None
        if declared
        else (
            "metadata declares no resolution; only the intrinsic principal "
            "point is checked"
        ),
    }
    _check_dimensions(camera, width, height, declared, findings)

    if intrinsic.shape != (3, 3):
        return details
    _check_principal_point(
        camera, intrinsic, width, height, max_offset_ratio, findings, details
    )
    _check_display_tags(camera, probe, findings)
    return details


def _check_principal_point(
    camera: str,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    max_offset_ratio: float,
    findings: common.Findings,
    details: dict[str, Any],
) -> None:
    """Checks the principal point against the decoded image size.

    Args:
        camera: Camera name.
        intrinsic: Intrinsic matrix of shape ``[3, 3]``.
        width: Decoded image width in pixels.
        height: Decoded image height in pixels.
        max_offset_ratio: Largest accepted offset from the image centre, as
            a fraction of the image size.
        findings: Collector that findings are added to.
        details: Report details of the camera, updated in place with the
            principal point and its offset ratio.
    """
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    details["principal_point"] = [cx, cy]
    if not (0.0 <= cx <= width and 0.0 <= cy <= height):
        findings.add(
            "fail",
            reasons.EXT_CAMERA_PRINCIPAL_POINT_OUT_OF_FRAME,
            f"camera {camera} intrinsic principal point ({cx:.1f},{cy:.1f}) "
            f"lies outside the {width}x{height} image",
            observed={
                "camera": camera,
                "principal_point": [cx, cy],
                "decoded": [width, height],
            },
            suggestion=(
                "Intrinsics do not match the current resolution; check "
                "whether they were updated after scaling/cropping"
            ),
        )
        return
    offset_ratio = max(
        abs(cx - width / 2.0) / width, abs(cy - height / 2.0) / height
    )
    details["principal_offset_ratio"] = offset_ratio
    if offset_ratio > max_offset_ratio:
        findings.add(
            "warn",
            reasons.EXT_CAMERA_PRINCIPAL_POINT_OFF_CENTER,
            f"camera {camera} principal point is {offset_ratio:.1%} off the "
            "image center; intrinsics likely not updated after cropping",
            observed={"camera": camera, "principal_offset_ratio": offset_ratio},
            thresholds={"max_principal_offset_ratio": max_offset_ratio},
        )


def _check_display_tags(
    camera: str, probe: dict[str, Any], findings: common.Findings
) -> None:
    """Flags a display rotation tag and non-square pixels for review."""
    if probe.get("rotation"):
        findings.add(
            "warn",
            reasons.EXT_CAMERA_ORIENTATION_TAGGED,
            f"camera {camera} video carries a display rotation of "
            f"{probe['rotation']}°; confirm the geometry mapping was updated",
            observed={"camera": camera, "rotation_deg": probe["rotation"]},
        )
    sar = probe.get("sar")
    if sar and fractions.Fraction(sar) not in (0, 1):
        findings.add(
            "warn",
            reasons.EXT_CAMERA_PIXEL_ASPECT_NONSQUARE,
            f"camera {camera} pixel aspect ratio {sar} is non-square; confirm "
            "the intrinsics are expressed on the pixel grid",
            observed={"camera": camera, "sar": sar},
        )
