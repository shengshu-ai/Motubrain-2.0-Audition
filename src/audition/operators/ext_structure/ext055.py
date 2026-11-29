# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-055: conformance of videos to the capture baseline.

Applies to MBDF episodes after conversion. Video codec, pixel format,
sampling rate and resolution should agree with the device protocol, the
needs of the task and the metadata. Native data should be kept; downsampling
requires a separate declaration of the method and a verification that key
events are preserved. Rate and codec are determined by task and device, so a
fixed capture configuration is no substitute for checking that events remain
distinguishable.

Only the stream header of each video container is read (codec name, pixel
format, width, height, average frame rate); frames are not decoded. The
header is compared with two kinds of baseline:

1.  The plan baseline, which reflects the device protocol and the needs of
    the task: `codecs`, `pix_fmts`, `fps` (within `fps_rel_tol`), `width`
    and `height`.
2.  The metadata declaration: `codec`, `pix_fmt`, `fps`, `width` and
    `height` under ``videos.<camera>`` in ``quality_manifest.json`` or under
    ``quality_context.cameras.<camera>`` in ``meta.json``.

The actual sampling rate is by default derived from the median interval of
the video timeline ``timestamps/video_<camera>.json``, which holds the real
capture instants. The container frame rate is the fallback when the timeline
is missing. Remuxed MP4 files often carry no reliable frame rate; one
dataset reported 25.01 fps in the container against 29.97 fps on the
timeline. Agreement between the container rate and the timeline is checked
separately when `check_container_rate` is enabled.

Verifying that key events survive downsampling requires event annotations.
"""

import dataclasses
import itertools
import pathlib
import statistics
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_structure import _common
from audition.operators.ext_structure import reasons

# Video parameters that the metadata may declare per camera.
_DECLARED_KEYS = ("codec", "pix_fmt", "fps", "width", "height")
# Plan parameters echoed in the thresholds of the report.
_THRESHOLD_KEYS = (
    "codecs",
    "pix_fmts",
    "fps",
    "fps_rel_tol",
    "width",
    "height",
    "native_fps",
)
_DEFAULT_FPS_REL_TOL = 0.01
# Number of mismatches named in the failure message.
_MAX_NAMED_MISMATCHES = 8


@dataclasses.dataclass
class _Comparisons:
    """Collects the comparisons made for one camera.

    Attributes:
        camera: Camera name.
        mismatches: List shared by all cameras that receives every failed
            comparison.
        checks: Every comparison made for this camera.
    """

    camera: str
    mismatches: list[dict[str, Any]]
    checks: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def add(
        self, source: str, key: str, expected: Any, actual: Any, ok: bool
    ) -> None:
        """Records a comparison and, when it failed, a mismatch.

        Args:
            source: Origin of the expectation: ``params``, ``metadata`` or
                ``timeline``.
            key: Compared video parameter.
            expected: Expected value.
            actual: Value found in the video.
            ok: Whether the two agree.
        """
        self.checks.append(
            {
                "source": source,
                "key": key,
                "expected": expected,
                "actual": actual,
                "ok": ok,
            }
        )
        if not ok:
            self.mismatches.append(
                {
                    "camera": self.camera,
                    "source": source,
                    "key": key,
                    "expected": expected,
                    "actual": actual,
                }
            )


class CaptureBaselineCheck(protocols.Operator):
    """Checks video capture parameters against the baseline.

    The first rule that applies decides the verdict:
        warn: The video container of a camera cannot be read or has no
            video stream.
        fail (``EXT_BASELINE_UNDECLARED_DOWNSAMPLING``): `native_fps` is
            given, the actual rate of a video is below it, and neither
            ``quality_manifest.json`` nor ``quality_context`` in
            ``meta.json`` declares ``downsampling``.
        fail (``EXT_BASELINE_MISMATCH``): A video parameter differs from the
            plan baseline or the metadata declaration.
        warn: A camera has no video, or nothing could be compared because
            the plan gives no baseline, the metadata declares no video
            parameters and no comparison with the timeline was made.
        pass: Every comparison agrees.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check, matched by video file name. Mandatory.
        codecs: Allowed codec names; empty allows any.
        pix_fmts: Allowed pixel formats; empty allows any.
        fps: Frame rate of the protocol; null skips the comparison.
        fps_rel_tol: Relative tolerance of every frame rate comparison.
        width: Width of the protocol; null skips the comparison.
        height: Height of the protocol; null skips the comparison.
        native_fps: Native frame rate of the device.
        check_declared: Whether to compare with the metadata declaration.
        rate_source: ``timeline`` takes the actual rate from the video
            timeline and falls back to the container; ``container`` always
            takes the container frame rate.
        check_container_rate: Whether the container frame rate must also
            agree with the timeline rate.
    """

    operator_id = "EXT-055"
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
            "properties": {
                "cameras": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": (
                        "Cameras to check (matched by video file name); "
                        "required"
                    ),
                },
                "codecs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": (
                        "Allowed codecs (ffmpeg codec name, e.g. h264/hevc); "
                        "empty = any"
                    ),
                },
                "pix_fmts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": (
                        "Allowed pixel formats (e.g. yuv420p); empty = any"
                    ),
                },
                "fps": {
                    "exclusiveMinimum": 0,
                    "default": None,
                    "description": (
                        "Protocol frame rate; null = not checked against params"
                    ),
                },
                "fps_rel_tol": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_FPS_REL_TOL,
                    "description": (
                        "Relative frame-rate tolerance (shared by param, "
                        "declaration and timeline checks)"
                    ),
                },
                "width": {
                    "minimum": 1,
                    "default": None,
                    "description": "Protocol width; null = not checked",
                },
                "height": {
                    "minimum": 1,
                    "default": None,
                    "description": "Protocol height; null = not checked",
                },
                "native_fps": {
                    "exclusiveMinimum": 0,
                    "default": None,
                    "description": (
                        "Native device frame rate; actual rate below it "
                        "without a downsampling declaration -> fail"
                    ),
                },
                "check_declared": {
                    "type": "boolean",
                    "default": True,
                    "description": (
                        "Compare against video parameters declared in metadata"
                    ),
                },
                "rate_source": {
                    "type": "string",
                    "enum": ["timeline", "container"],
                    "default": "timeline",
                    "description": (
                        "Source of the actual sample rate: timeline = median "
                        "interval of the video timeline (falls back to the "
                        "container frame rate); container = stream header "
                        "frame rate"
                    ),
                },
                "check_container_rate": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Also check that the container frame rate matches "
                        "the timeline rate (they differ when remuxing "
                        "omitted the frame rate)"
                    ),
                },
            },
            "required": ["cameras"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check needs the video modality."""
        return protocols.AssetRequirements(
            modalities=(protocols.MODALITY_VIDEO,),
            note=(
                "Reads video stream header metadata (no decoding) and the "
                "video timeline"
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the video of every camera with the baseline.

        Args:
            ctx: Evaluation context holding the MBDF view.

        Returns:
            A passing report when every comparison agrees.

        Raises:
            status.DataDefectError: If a video is downsampled without a
                declaration, or a parameter differs from the baseline.
            status.EvidenceInsufficientError: If a camera has no video, a
                video cannot be read, or there is nothing to compare with.
            status.DependencyMissingError: If the `av` package is not
                installed.
        """
        params = self.params
        cameras = list(params.get("cameras") or [])
        tolerance = float(params.get("fps_rel_tol", _DEFAULT_FPS_REL_TOL))
        root = _common.mbdf_root(ctx)
        videos = ctx.view.list_videos()
        declarations, downsampling = _declarations(ctx)
        if not params.get("check_declared", True):
            declarations = {}

        per_camera: dict[str, dict[str, Any]] = {}
        mismatches: list[dict[str, Any]] = []
        undeclared_downsampling = []
        absent = []
        compared = 0
        for camera in cameras:
            relative_path = _find_video(videos, camera)
            if relative_path is None:
                absent.append(camera)
                continue
            info = _measure_video(
                ctx,
                root / relative_path,
                camera,
                params.get("rate_source", "timeline"),
            )
            comparisons = _Comparisons(camera=camera, mismatches=mismatches)
            _compare_with_plan(comparisons, params, info, tolerance)
            _compare_with_declaration(
                comparisons, declarations.get(camera) or {}, info, tolerance
            )
            if params.get("check_container_rate", False):
                _compare_container_rate(comparisons, info, tolerance)
            downsampled = _check_native_rate(
                comparisons,
                params.get("native_fps"),
                info,
                tolerance,
                declared=downsampling is not None,
            )
            if downsampled is not None:
                undeclared_downsampling.append(downsampled)
            compared += len(comparisons.checks)
            per_camera[camera] = {"video": info, "checks": comparisons.checks}

        observed = {
            "cameras": per_camera,
            "mismatches": mismatches,
            "absent": absent,
            "undeclared_downsampling": undeclared_downsampling,
            "downsampling_declared": downsampling,
        }
        thresholds = {key: params.get(key) for key in _THRESHOLD_KEYS}
        if undeclared_downsampling:
            raise status.DataDefectError(
                f"{len(undeclared_downsampling)} videos run below the "
                "native frame rate without a declared downsampling method",
                reason_code=reasons.EXT_BASELINE_UNDECLARED_DOWNSAMPLING,
                observed=observed,
                thresholds=thresholds,
                suggestion=(
                    "Keep native data; downsampling must declare its method "
                    "in quality_manifest.downsampling and verify that key "
                    "events are preserved"
                ),
            )
        if mismatches:
            named = [
                (mismatch["camera"], mismatch["key"])
                for mismatch in mismatches[:_MAX_NAMED_MISMATCHES]
            ]
            raise status.DataDefectError(
                f"{len(mismatches)} capture parameters differ from the "
                f"baseline/declaration: {named}",
                reason_code=reasons.EXT_BASELINE_MISMATCH,
                observed=observed,
                thresholds=thresholds,
                suggestion="Check the device capture protocol, transcoding "
                "params and metadata declarations",
            )
        if absent:
            raise status.EvidenceInsufficientError(
                f"cameras {absent} have no video; cannot check the "
                "capture baseline (missing video is judged by FLT-001)",
                observed=observed,
                thresholds=thresholds,
            )
        if compared == 0:
            raise status.EvidenceInsufficientError(
                "no protocol baseline in params, no video parameters "
                "declared in metadata and no video timeline; nothing to "
                "compare against",
                observed=observed,
                thresholds=thresholds,
                suggestion=(
                    "Set codecs / pix_fmts / fps / resolution in params, "
                    "or have the converter declare video parameters"
                ),
            )
        return _common.passed(
            f"capture parameters match the baseline for "
            f"{len(per_camera)} videos ({compared} checks)",
            observed=observed,
            thresholds=thresholds,
        )


def probe_video(path: pathlib.Path) -> dict[str, Any]:
    """Reads the stream header of a video container without decoding frames.

    Args:
        path: Path of the video file.

    Returns:
        Codec name, pixel format, width, height and frame rate of the first
        video stream, plus the file name. The frame rate is None when the
        container declares none.

    Raises:
        status.DependencyMissingError: If the `av` package is not installed.
        status.EvidenceInsufficientError: If the file has no video stream or
            the container cannot be read.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            "EXT-055 needs av to read video container metadata "
            "(pip install ss-audition / PyAV)"
        ) from exc
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise status.EvidenceInsufficientError(
                    f"video file has no video stream; cannot read capture "
                    f"parameters: {path.name}",
                    observed={"path": str(path)},
                    suggestion="For video integrity see FMT-008 / VID checks",
                )
            stream = container.streams.video[0]
            codec_context = stream.codec_context
            rate = (
                stream.average_rate or stream.guessed_rate or stream.base_rate
            )
            return {
                "codec": codec_context.name,
                "pix_fmt": codec_context.pix_fmt,
                "width": int(codec_context.width),
                "height": int(codec_context.height),
                "fps": float(rate) if rate else None,
                "path": path.name,
            }
    except av.error.FFmpegError as exc:
        raise status.EvidenceInsufficientError(
            f"video container unreadable; cannot read capture "
            f"parameters: {path.name}: {exc}",
            observed={"path": str(path), "error": str(exc)},
            suggestion="For video integrity see FMT-008 / VID checks",
        ) from exc


def _find_video(videos: list[str], camera: str) -> str | None:
    """Returns the video of a camera, or None when there is none.

    A file whose stem equals the camera name is preferred over a file whose
    stem merely contains it.
    """
    for relative_path in videos:
        if pathlib.Path(relative_path).stem == camera:
            return relative_path
    for relative_path in videos:
        if camera in pathlib.Path(relative_path).stem:
            return relative_path
    return None


def _timeline_fps(
    ctx: protocols.EvaluationContext, camera: str
) -> float | None:
    """Derives the sampling rate of a camera from its video timeline.

    Args:
        ctx: Evaluation context holding the MBDF view.
        camera: Camera name; the timeline id is ``video_<camera>``.

    Returns:
        The rate in Hz given by the median positive interval between
        consecutive timestamps, or None when the timeline is missing,
        unreadable or has fewer than three timestamps.
    """
    try:
        timeline = ctx.view.load_timestamps(f"video_{camera}")
    except (status.InfrastructureError, ValueError):
        return None
    timestamps = (
        timeline.get("timestamp_ns") if isinstance(timeline, dict) else None
    )
    if not isinstance(timestamps, list) or len(timestamps) < 3:
        return None
    gaps = [
        later - earlier
        for earlier, later in itertools.pairwise(timestamps)
        if isinstance(earlier, (int, float))
        and isinstance(later, (int, float))
        and later > earlier
    ]
    if not gaps:
        return None
    return 1e9 / statistics.median(gaps)


def _fps_close(actual: float, expected: float, tolerance: float) -> bool:
    """Returns whether two rates agree within a relative tolerance."""
    return abs(actual - expected) <= tolerance * max(abs(expected), 1e-9)


def _declarations(
    ctx: protocols.EvaluationContext,
) -> tuple[dict[str, dict[str, Any]], Any]:
    """Collects the video parameters and downsampling the metadata declares.

    Video parameters are read from ``quality_context.cameras`` in
    ``meta.json`` and from ``videos`` in ``quality_manifest.json``; the
    manifest wins when both declare the same key. Blank values are ignored.

    Args:
        ctx: Evaluation context holding the MBDF view.

    Returns:
        A ``(declarations, downsampling)`` pair: the declared parameters per
        camera, and the ``downsampling`` declaration of the manifest or of
        ``quality_context``, or None when neither declares one.
    """
    manifest, _ = _common.read_mbdf_json(ctx, "quality_manifest.json")
    manifest = manifest if isinstance(manifest, dict) else {}
    quality_context = ctx.view.meta.get("quality_context") or {}
    quality_context = (
        quality_context if isinstance(quality_context, dict) else {}
    )
    declarations: dict[str, dict[str, Any]] = {}
    for source in (
        quality_context.get("cameras") or {},
        manifest.get("videos") or {},
    ):
        if not isinstance(source, dict):
            continue
        for camera, declaration in source.items():
            if isinstance(declaration, dict):
                declarations.setdefault(camera, {}).update(
                    {
                        key: declaration[key]
                        for key in _DECLARED_KEYS
                        if not _common.is_blank(declaration.get(key))
                    }
                )
    downsampling = manifest.get("downsampling") or quality_context.get(
        "downsampling"
    )
    return declarations, (
        downsampling if not _common.is_blank(downsampling) else None
    )


def _measure_video(
    ctx: protocols.EvaluationContext,
    path: pathlib.Path,
    camera: str,
    rate_source: str,
) -> dict[str, Any]:
    """Reads the parameters of a video and settles its actual frame rate.

    Args:
        ctx: Evaluation context holding the MBDF view.
        path: Path of the video file.
        camera: Camera name, used to find the video timeline.
        rate_source: ``timeline`` to prefer the timeline rate, ``container``
            to use the container frame rate.

    Returns:
        The result of `probe_video` with ``fps`` set to the actual rate and
        ``fps_container``, ``fps_timeline`` and ``fps_source`` added.
    """
    info = probe_video(path)
    timeline_rate = _timeline_fps(ctx, camera)
    info["fps_container"] = info["fps"]
    info["fps_timeline"] = timeline_rate
    use_timeline = rate_source == "timeline" and timeline_rate is not None
    info["fps"] = timeline_rate if use_timeline else info["fps_container"]
    info["fps_source"] = "timeline" if use_timeline else "container"
    return info


def _compare_with_plan(
    comparisons: _Comparisons,
    params: dict[str, Any],
    info: dict[str, Any],
    tolerance: float,
) -> None:
    """Compares a video with the baseline given by the plan parameters."""
    if params.get("codecs"):
        comparisons.add(
            "params",
            "codec",
            params["codecs"],
            info["codec"],
            info["codec"] in params["codecs"],
        )
    if params.get("pix_fmts"):
        comparisons.add(
            "params",
            "pix_fmt",
            params["pix_fmts"],
            info["pix_fmt"],
            info["pix_fmt"] in params["pix_fmts"],
        )
    if params.get("fps") is not None:
        comparisons.add(
            "params",
            "fps",
            params["fps"],
            info["fps"],
            info["fps"] is not None
            and _fps_close(info["fps"], float(params["fps"]), tolerance),
        )
    for key in ("width", "height"):
        if params.get(key) is not None:
            comparisons.add(
                "params",
                key,
                params[key],
                info[key],
                info[key] == int(params[key]),
            )


def _compare_with_declaration(
    comparisons: _Comparisons,
    declaration: dict[str, Any],
    info: dict[str, Any],
    tolerance: float,
) -> None:
    """Compares a video with the parameters its metadata declares."""
    for key, value in declaration.items():
        if key == "fps":
            ok = info["fps"] is not None and _fps_close(
                info["fps"], float(value), tolerance
            )
        elif key in ("width", "height"):
            ok = info[key] == int(value)
        else:
            ok = str(info[key]) == str(value)
        comparisons.add("metadata", key, value, info[key], ok)


def _compare_container_rate(
    comparisons: _Comparisons, info: dict[str, Any], tolerance: float
) -> None:
    """Compares the container frame rate with the timeline rate.

    Nothing is recorded when either rate is unknown.
    """
    timeline_rate = info["fps_timeline"]
    if timeline_rate is None or info["fps_container"] is None:
        return
    comparisons.add(
        "timeline",
        "fps_container",
        round(timeline_rate, 4),
        info["fps_container"],
        _fps_close(info["fps_container"], timeline_rate, tolerance),
    )


def _check_native_rate(
    comparisons: _Comparisons,
    native_fps: float | None,
    info: dict[str, Any],
    tolerance: float,
    *,
    declared: bool,
) -> dict[str, Any] | None:
    """Checks whether a video below the native rate declares downsampling.

    A comparison is recorded only when the actual rate is below the native
    rate by more than the tolerance. It does not count as a baseline
    mismatch; undeclared downsampling is reported on its own.

    Args:
        comparisons: Comparisons of the camera.
        native_fps: Native frame rate of the device, or None to skip.
        info: Video parameters as returned by `_measure_video`.
        tolerance: Relative tolerance of the frame rate.
        declared: Whether the metadata declares downsampling.

    Returns:
        A description of the undeclared downsampling, or None when the
        video is not downsampled or the downsampling is declared.
    """
    below_native = (
        native_fps is not None
        and info["fps"] is not None
        and info["fps"] < float(native_fps) * (1 - tolerance)
    )
    if not below_native:
        return None
    comparisons.checks.append(
        {
            "source": "native",
            "key": "fps",
            "expected": native_fps,
            "actual": info["fps"],
            "ok": declared,
        }
    )
    if declared:
        return None
    return {
        "camera": comparisons.camera,
        "native_fps": native_fps,
        "actual_fps": info["fps"],
    }
