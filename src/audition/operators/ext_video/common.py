# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers of the video audit operators.

Videos are decoded as a stream and in full by default; ``max_frames=0`` means
no limit. A check that inspects only a prefix of a video records the partial
coverage in its report. Only small bounded per-frame features are cached,
never the decoded frames. The spatial ``pixel_stride`` subsampling does not
affect temporal continuity, and continuity metrics never sample frames
sparsely in time.
"""

import collections
from collections.abc import Callable, Iterator
import dataclasses
import logging
import pathlib
import threading
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs
from audition.operators.ext_video import reasons

_LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_FRAMES = 0
DEFAULT_PIXEL_STRIDE = 4
VIDEO_FEATURE_CACHE_BYTES = 1024 * 1024
VIDEO_FEATURE_CACHE_ENTRIES = 64

_MAX_REPORTED_INTERVALS = 20

Roi = tuple[float, float, float, float]


class _VideoFeatureCache:
    """Least-recently-used store of small video features of one view.

    Attributes:
        values: Read-only feature arrays keyed by asset identity, camera and
            feature key, least recently used first.
        nbytes: Total size of the stored arrays in bytes.
        lock: Lock that guards lookups and updates.
    """

    def __init__(self) -> None:
        self.values: collections.OrderedDict[tuple, np.ndarray] = (
            collections.OrderedDict()
        )
        self.nbytes = 0
        self.lock = threading.RLock()


def _video_identity(view: Any, camera: str) -> tuple | None:
    """Returns a key identifying the local video file of a camera.

    Only videos backed by an identifiable local file are eligible for
    caching. Returns None for every other view, which then keeps the uncached
    behaviour.
    """
    try:
        path = view.video_info(camera).get("path")
        if not isinstance(path, (str, pathlib.Path)) or not str(path):
            return None
        path = pathlib.Path(path).resolve(strict=True)
        stat = path.stat()
        return (
            str(path),
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    except Exception:  # noqa: BLE001
        # A failed cache lookup must not change how the operator reports the
        # underlying read error, so the caller simply computes uncached.
        return None


def find_video_feature(
    view: Any, camera: str, feature_key: tuple
) -> np.ndarray | None:
    """Returns a copy of a previously computed feature, if still current."""
    cache = getattr(view, "_audition_video_feature_cache", None)
    if not isinstance(cache, _VideoFeatureCache):
        return None
    with cache.lock:
        key = (_video_identity(view, camera), camera, feature_key)
        if key not in cache.values:
            return None
        cache.values.move_to_end(key)
        return cache.values[key].copy()


def cached_video_feature(
    view: Any,
    camera: str,
    feature_key: tuple,
    compute: Callable[[], np.ndarray],
) -> np.ndarray:
    """Memoizes a small per-frame feature of one camera video on the view.

    Only successful results are stored, and never decoded pixel frames. The
    asset identity is checked before and after the computation, so a file
    replaced during decoding is not cached. Returned arrays are independent
    of the stored copy. Views that do not accept new attributes and videos
    without an identifiable local file fall back to the plain computation.
    The byte bound covers all keys of the view, and the number of entries is
    bounded separately.

    Args:
        view: Episode view that owns the video; the cache is attached to it.
        camera: Camera whose video the feature is computed from.
        feature_key: Hashable key naming the algorithm and its parameters.
        compute: Callable that computes the feature when it is not cached.

    Returns:
        The feature array, either freshly computed or a copy of the cached
        one.
    """
    try:
        cache = getattr(view, "_audition_video_feature_cache", None)
        if cache is None:
            cache = _VideoFeatureCache()
            view._audition_video_feature_cache = cache
    except (AttributeError, TypeError):
        return compute()
    if not isinstance(cache, _VideoFeatureCache):
        return compute()
    with cache.lock:
        identity = _video_identity(view, camera)
        if identity is None:
            return compute()
        key = (identity, camera, feature_key)
        if key in cache.values:
            cache.values.move_to_end(key)
            return cache.values[key].copy()
        # An exception propagates from here, so neither failures nor partial
        # results ever enter the cache.
        result = compute()
        if (
            not isinstance(result, np.ndarray)
            or result.nbytes > VIDEO_FEATURE_CACHE_BYTES
            or identity != _video_identity(view, camera)
        ):
            return result
        while cache.values and (
            cache.nbytes + result.nbytes > VIDEO_FEATURE_CACHE_BYTES
            or len(cache.values) >= VIDEO_FEATURE_CACHE_ENTRIES
        ):
            _, evicted = cache.values.popitem(last=False)
            cache.nbytes -= evicted.nbytes
        frozen = result.copy()
        frozen.setflags(write=False)
        cache.values[key] = frozen
        cache.nbytes += frozen.nbytes
        return result


def rois_spec() -> dict[str, Any]:
    """Returns the JSON schema of the optional ``rois`` parameter.

    The value maps a camera to ``[x0, y0, x1, y1]`` in image coordinates
    normalised to [0, 1]. ``null`` audits the full frame.
    """
    return {"type": ["object", "null"], "default": None}


def make_spec(extra: dict[str, Any], *, decode: bool = True) -> dict[str, Any]:
    """Builds the parameter schema of a video operator.

    Args:
        extra: Operator-specific properties, added after the shared ones.
        decode: Whether the operator decodes frames and therefore accepts
            ``max_frames`` and ``pixel_stride``.

    Returns:
        A JSON schema that requires ``cameras`` and rejects unknown keys.
    """
    properties: dict[str, Any] = {
        "cameras": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        }
    }
    if decode:
        properties["max_frames"] = {
            "type": "integer",
            "minimum": 0,
            "default": DEFAULT_MAX_FRAMES,
        }
        properties["pixel_stride"] = {
            "type": "integer",
            "minimum": 1,
            "default": DEFAULT_PIXEL_STRIDE,
        }
    properties.update(extra)
    return {
        "type": "object",
        "required": ["cameras"],
        "properties": properties,
        "additionalProperties": False,
    }


class VideoOperator(protocols.Operator):
    """Base class of the per-episode video audits on converted episodes.

    Subclasses share the variant, format, scope and stage declared here,
    require the ``cameras`` plan parameter and declare the video modality.
    """

    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the camera videos and the video modality."""
        cameras = tuple(self.params.get("cameras") or ())
        return protocols.AssetRequirements(
            videos=cameras, modalities=(protocols.MODALITY_VIDEO,)
        )

    def param(self, key: str, default: Any = None) -> Any:
        """Returns a plan parameter, using the default when it is null.

        Args:
            key: Parameter name.
            default: Value used when the parameter is absent or null. It
                must match the default declared in `params_spec`.

        Returns:
            The configured value or the default.
        """
        value = self.params.get(key, default)
        return default if value is None and default is not None else value

    def decode_limits(self) -> tuple[int, int]:
        """Returns the ``max_frames`` and ``pixel_stride`` parameters."""
        return (
            int(self.param("max_frames", DEFAULT_MAX_FRAMES)),
            int(self.param("pixel_stride", DEFAULT_PIXEL_STRIDE)),
        )

    def cameras(self) -> list[str]:
        """Returns the configured cameras.

        Raises:
            status.EvidenceInsufficientError: If no camera is configured.
        """
        cameras = list(self.params.get("cameras") or [])
        if not cameras:
            raise status.EvidenceInsufficientError(
                "cameras parameter not configured; cannot locate videos",
                reason_code=reasons.EXT_VIDEO_PIXELS_UNAVAILABLE,
                observed={"operator": self.operator_id},
            )
        return cameras


def require_view(ctx: protocols.EvaluationContext) -> protocols.EpisodeView:
    """Returns the episode view of the context.

    Raises:
        status.EvidenceInsufficientError: If the context has no view.
    """
    if ctx.view is None:
        raise status.EvidenceInsufficientError(
            "no EpisodeView; cannot read videos",
            reason_code=reasons.EXT_VIDEO_PIXELS_UNAVAILABLE,
        )
    return ctx.view


def iter_frames(
    view: protocols.EpisodeView, camera: str, max_frames: int, stride: int = 1
) -> Iterator[np.ndarray]:
    """Iterates over the decoded frames of a camera video.

    Args:
        view: Episode view that opens the video.
        camera: Camera whose video is decoded.
        max_frames: Maximum number of frames to yield; 0 means no limit.
        stride: Spatial subsampling step applied to rows and columns.

    Yields:
        RGB uint8 frames, spatially subsampled by `stride`.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
        status.EvidenceInsufficientError: If the video cannot be opened or a
            frame cannot be decoded.
    """
    try:
        frames = iter(
            view.open_video(
                camera, max_frames=int(max_frames) if max_frames else None
            )
        )
    except status.DependencyMissingError:
        raise
    except Exception as exc:
        raise status.EvidenceInsufficientError(
            f"video pixel stream unavailable: {camera} ({exc})",
            reason_code=reasons.EXT_VIDEO_PIXELS_UNAVAILABLE,
            observed={"camera": camera, "error": str(exc)},
        ) from exc
    count = 0
    while True:
        try:
            frame = next(frames)
        except StopIteration:
            break
        except status.DependencyMissingError:
            raise
        except Exception as exc:
            raise status.EvidenceInsufficientError(
                f"video decode error: {camera} frame {count} ({exc})",
                reason_code=reasons.EXT_VIDEO_PIXELS_UNAVAILABLE,
                observed={
                    "camera": camera,
                    "frame_index": count,
                    "error": str(exc),
                },
            ) from exc
        count += 1
        # Guards against a view that ignores the frame limit.
        if max_frames and count > max_frames:
            break
        pixels = np.asarray(frame)
        if stride > 1:
            pixels = pixels[::stride, ::stride]
        yield pixels


def empty_video(camera: str) -> status.EvidenceInsufficientError:
    """Returns the error for a video that decoded to no frames."""
    return status.EvidenceInsufficientError(
        f"video decoded no frames: {camera}",
        reason_code=reasons.EXT_VIDEO_FRAMES_EMPTY,
        observed={"camera": camera},
    )


def luma(frame: np.ndarray) -> np.ndarray:
    """Returns the BT.601 luma of a frame as float32.

    A frame without at least three colour channels is returned unchanged
    apart from the conversion to float32.
    """
    pixels = np.asarray(frame)
    if pixels.ndim >= 3 and pixels.shape[-1] >= 3:
        pixels = pixels.astype(np.float32, copy=False)
        return (
            0.299 * pixels[..., 0]
            + 0.587 * pixels[..., 1]
            + 0.114 * pixels[..., 2]
        )
    return pixels.astype(np.float32, copy=False)


def parse_roi(rois: Any, camera: str) -> Roi | None:
    """Returns the region of interest configured for a camera.

    Args:
        rois: Value of the ``rois`` parameter: a mapping from camera to
            ``[x0, y0, x1, y1]``, or a falsy value for no regions.
        camera: Camera to look up.

    Returns:
        The normalised box, or None when the camera has no region.

    Raises:
        TypeError: If `rois` is not a mapping.
        ValueError: If the box is not four numbers, is not normalised to
            [0, 1], or is empty.
    """
    if not rois:
        return None
    if not isinstance(rois, dict):
        raise TypeError("rois must be a {camera: [x0, y0, x1, y1]} mapping")
    box = rois.get(camera)
    if box is None:
        return None
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(isinstance(value, (int, float)) for value in box)
    ):
        raise ValueError(f"rois[{camera}] must be 4 numbers [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(value) for value in box)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(
            f"rois[{camera}] must be normalized to [0,1] with x0<x1 "
            f"and y0<y1: {box}"
        )
    return x0, y0, x1, y1


def crop(pixels: np.ndarray, roi: Roi | None) -> np.ndarray:
    """Crops an image to a normalised region, keeping at least one pixel.

    Args:
        pixels: Image whose first two axes are rows and columns.
        roi: Normalised ``(x0, y0, x1, y1)`` box, or None for the full image.

    Returns:
        A view of the image restricted to the region.
    """
    if roi is None:
        return pixels
    height, width = pixels.shape[:2]
    x0, y0, x1, y1 = roi
    top = int(np.floor(y0 * height))
    bottom = max(int(np.ceil(y1 * height)), top + 1)
    left = int(np.floor(x0 * width))
    right = max(int(np.ceil(x1 * width)), left + 1)
    return pixels[top:bottom, left:right]


def video_timestamps(
    view: protocols.EpisodeView, camera: str
) -> np.ndarray | None:
    """Returns the ``video_<camera>`` timeline in nanoseconds.

    The timeline is optional evidence, so None is returned when it is
    missing, empty or cannot be parsed.
    """
    try:
        timeline = view.load_timestamps(f"video_{camera}")
        timestamps = np.asarray(
            timeline.get("timestamp_ns") or [], dtype=np.float64
        )
    # Views are plugins, so any failure only means the evidence is missing.
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "video_%s timeline unreadable; skipped", camera, exc_info=True
        )
        return None
    return timestamps if timestamps.size else None


def video_info(view: protocols.EpisodeView, camera: str) -> dict[str, Any]:
    """Returns the container metadata of a camera video, if readable.

    The metadata is optional here, so an unreadable container yields an empty
    dict.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
    """
    try:
        return dict(view.video_info(camera))
    except status.DependencyMissingError:
        raise
    # Views are plugins, so any failure only means the evidence is missing.
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "video metadata of %s unreadable; skipped", camera, exc_info=True
        )
        return {}


def video_path(view: protocols.EpisodeView, camera: str) -> str:
    """Returns the file path of a camera video from its container metadata.

    Unlike `video_info`, this lookup treats the metadata as required.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
        status.EvidenceInsufficientError: If the container cannot be read.
    """
    try:
        info = dict(view.video_info(camera))
    except status.DependencyMissingError:
        raise
    except Exception as exc:
        raise status.EvidenceInsufficientError(
            f"video container unreadable: {camera} ({exc})",
            reason_code=reasons.EXT_VIDEO_CONTAINER_UNREADABLE,
            observed={"camera": camera, "error": str(exc)},
        ) from exc
    return str(info["path"])


def estimate_fps(
    view: protocols.EpisodeView, camera: str, timestamps: np.ndarray | None
) -> float | None:
    """Estimates the frame rate of a camera video.

    The median positive interval of the timeline is preferred; the nominal
    rate of the container is the fallback.

    Returns:
        The frame rate in Hz, or None when neither source provides one.
    """
    if timestamps is not None and timestamps.size >= 2:
        dt = np.diff(timestamps)
        dt = dt[dt > 0]
        if dt.size:
            return float(1e9 / np.median(dt))
    fps = video_info(view, camera).get("fps")
    return float(fps) if fps else None


def axis_length(
    timestamps: np.ndarray | None,
    decoded: int,
    view: protocols.EpisodeView,
    camera: str,
) -> int:
    """Returns the length of the ``video_<camera>`` mask axis.

    The axis is as long as the timeline when there is one, and otherwise as
    long as the frame count of the container. It is never shorter than the
    number of decoded frames. When decoding was bounded, the frames past the
    limit stay False in a mask of this length.
    """
    if timestamps is not None:
        return max(int(timestamps.size), decoded)
    container_frames = int(video_info(view, camera).get("n_frames") or 0)
    return max(container_frames, decoded)


def pad(mask: np.ndarray, length: int) -> np.ndarray:
    """Returns the mask truncated or zero-padded to the given length."""
    padded = np.zeros(length, dtype=bool)
    padded[: min(length, mask.size)] = mask[:length]
    return padded


def flagged_intervals(mask: np.ndarray) -> list[list[int]]:
    """Returns the first runs of True frames as closed ``[start, end]`` pairs.

    At most `_MAX_REPORTED_INTERVALS` runs are returned, in frame order.
    """
    return [
        [start, end - 1]
        for start, end in runs.true_runs(mask)[:_MAX_REPORTED_INTERVALS]
    ]


def video_mask(
    operator_id: str, camera: str, mask: np.ndarray, tag: str
) -> reporting.MaskEvidence:
    """Wraps a per-frame mask as audit evidence on the video timeline.

    Args:
        operator_id: Operator that produced the mask.
        camera: Camera whose frames the mask indexes.
        mask: Boolean mask over the ``video_<camera>`` axis.
        tag: Short name of the flagged condition; it completes the mask id.

    Returns:
        An audit mask that does not take part in the defect gate.
    """
    timeline_id = f"video_{camera}"
    return reporting.MaskEvidence(
        mask_id=f"{operator_id}:{camera}:{tag}",
        asset_id=f"video:{camera}",
        domain="video_frame",
        timeline_id=timeline_id,
        time_base="frame_index",
        length=int(mask.size),
        usage="audit",
        denominator_ref=reporting.full_axis_denominator(timeline_id),
        rle=runs.bool_to_rle(mask),
        participates_in_gate=False,
        affected_targets=["observation"],
    )


@dataclasses.dataclass
class Finding:
    """One problem found by a video operator.

    Attributes:
        verdict: Severity, either ``"fail"`` or ``"warn"``.
        reason_code: Stable machine-readable code.
        summary: One-sentence description shown to the user.
        detail: Longer explanation; the summary is used when it is empty.
        observed: Measured values.
        thresholds: Thresholds the values were compared with.
        evidence: Where the problem was observed, such as camera and frames.
        impact: Quantified extent, such as affected frames and their ratio.
        suggestion: Recommended follow-up action.
    """

    verdict: str
    reason_code: str
    summary: str
    detail: str = ""
    observed: dict[str, Any] | None = None
    thresholds: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    impact: dict[str, Any] | None = None
    suggestion: str = ""

    def to_failure(self) -> reporting.FailureDescription:
        """Converts the finding to a report failure description."""
        return reporting.FailureDescription(
            summary=self.summary,
            detail=self.detail or self.summary,
            reason_code=self.reason_code,
            observed=self.observed,
            thresholds=self.thresholds,
            evidence=self.evidence,
            impact=self.impact,
            quantification_note=None
            if (self.observed or self.impact)
            else "no quantitative data",
            suggestion=self.suggestion,
        )


@dataclasses.dataclass
class Outcome:
    """Results an operator accumulates while it walks over the cameras.

    Attributes:
        findings: Problems found, in detection order.
        masks: Per-frame audit masks.
        per_camera: Observed values keyed by camera. The entries
            ``decoded_frames`` and ``axis_frames`` drive the coverage check
            in `build_report`.
    """

    findings: list[Finding] = dataclasses.field(default_factory=list)
    masks: list[reporting.MaskEvidence] = dataclasses.field(
        default_factory=list
    )
    per_camera: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )


def _frame_coverage(
    per_camera: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Returns decoded versus total frame counts for each decoded camera."""
    coverage = {}
    for camera, observed in per_camera.items():
        decoded = observed.get("decoded_frames")
        total = observed.get("axis_frames")
        if decoded is not None and total is not None:
            coverage[camera] = {
                "decoded_frames": decoded,
                "axis_frames": total,
                "ratio": decoded / total if total else None,
            }
    return coverage


def _coverage_findings(coverage: dict[str, dict[str, Any]]) -> list[Finding]:
    """Returns a warning for each camera of which only a prefix was decoded."""
    findings = []
    for camera, entry in coverage.items():
        decoded, total = entry["decoded_frames"], entry["axis_frames"]
        if decoded < total:
            findings.append(
                Finding(
                    "warn",
                    reasons.VIDEO_COVERAGE_INCOMPLETE,
                    f"camera {camera}: only the first {decoded}/{total} "
                    "frames checked; tail not verified",
                    observed=entry,
                    suggestion=(
                        "Extend the check to cover the tail and key events"
                    ),
                )
            )
    return findings


def build_report(
    operator_id: str,
    outcome: Outcome,
    *,
    thresholds: dict[str, Any],
    pass_summary: str,
) -> reporting.OperatorReport:
    """Builds the operator report from the accumulated outcome.

    A camera of which only a prefix was decoded adds a coverage warning and
    marks the evidence as incomplete. The verdict is ``fail`` when any
    finding is a failure, ``warn`` when there are only warnings and ``pass``
    without findings. Failures are listed before warnings, and the first of
    them provides the reason code and the summary of the report.

    Args:
        operator_id: Operator the report belongs to.
        outcome: Findings, masks and observed values of the evaluation.
        thresholds: Effective thresholds, echoed in the report.
        pass_summary: Summary used when there are no findings.

    Returns:
        The completed operator report.
    """
    coverage = _frame_coverage(outcome.per_camera)
    coverage_findings = _coverage_findings(coverage)
    evidence = None
    if coverage:
        evidence = {
            "coverage": coverage,
            "coverage_complete": not coverage_findings,
        }
        if coverage_findings:
            evidence.update(
                verification_performed=False, acceptance_status="incomplete"
            )
    findings = [*outcome.findings, *coverage_findings]
    failures = [item for item in findings if item.verdict == "fail"]
    warnings = [item for item in findings if item.verdict == "warn"]
    ordered = failures + warnings
    observed = {"cameras": outcome.per_camera}
    details = {"operator": operator_id}
    if not ordered:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=pass_summary,
            observed=observed,
            thresholds=thresholds,
            masks=outcome.masks,
            details=details,
            evidence=evidence,
        )
    lead = ordered[0]
    summary = lead.summary
    if len(ordered) > 1:
        summary = f"{lead.summary} (+{len(ordered) - 1} more)"
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="fail" if failures else "warn",
        disposition="rework" if failures else "warn",
        reason_code=lead.reason_code,
        summary=summary,
        failures=[item.to_failure() for item in ordered],
        observed=observed,
        thresholds=thresholds,
        masks=outcome.masks,
        details=details,
        evidence=evidence,
    )


def frame_diffs(
    view: protocols.EpisodeView, camera: str, max_frames: int, stride: int
) -> np.ndarray:
    """Returns the mean absolute luma difference between adjacent frames.

    The result is cached on the view, see `cached_video_feature`.

    Args:
        view: Episode view that opens the video.
        camera: Camera whose video is decoded.
        max_frames: Maximum number of frames to decode; 0 means no limit.
        stride: Spatial subsampling step applied to rows and columns.

    Returns:
        A float64 array with one value per decoded frame. The first frame,
        which has no predecessor, and a frame whose shape differs from its
        predecessor are set to ``+inf``.

    Raises:
        status.EvidenceInsufficientError: If the video cannot be decoded or
            has no frames.
    """
    return cached_video_feature(
        view,
        camera,
        ("frame_diffs/bt601-f32/1", max_frames, stride),
        lambda: _frame_diffs_uncached(view, camera, max_frames, stride),
    )


def mean_frame_diff(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Measures adjacent luma change or marks an incomparable transition."""
    if previous is None or previous.shape != current.shape:
        return float("inf")
    return float(np.abs(current - previous).mean())


def _frame_diffs_uncached(
    view: protocols.EpisodeView, camera: str, max_frames: int, stride: int
) -> np.ndarray:
    """Computes `frame_diffs` by decoding the video."""
    diffs: list[float] = []
    previous = None
    for frame in iter_frames(view, camera, max_frames, stride):
        current = luma(frame)
        diffs.append(mean_frame_diff(previous, current))
        previous = current
    if not diffs:
        raise empty_video(camera)
    return np.asarray(diffs, dtype=np.float64)
