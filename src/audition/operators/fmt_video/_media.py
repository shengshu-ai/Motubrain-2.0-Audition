# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers of the converted video artifact audits.

The module wraps the optional PyAV dependency, probes containers, counts
decoded frames, maps cameras to video files and reads shared parameters.

A missing PyAV installation always raises `status.DependencyMissingError`
and is never reported as a data defect. A container that cannot be opened or
a decoding error is not judged here: it reaches the caller as a
`MediaReadError` or as a ``(count, error)`` pair, and each operator reports
it under its own reason code.
"""

import pathlib
import types
from typing import Any

from audition import protocols
from audition import status


class MediaReadError(Exception):
    """A container cannot be opened or has no video stream.

    Callers convert this error into a structured defect.
    """


def require_av() -> types.ModuleType:
    """Returns the PyAV module.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            "Video probe/decode requires PyAV (pip install av)"
        ) from exc
    return av


def probe(path: str | pathlib.Path) -> dict[str, Any]:
    """Reads the metadata of the first video stream without decoding.

    Args:
        path: Path of the video file.

    Returns:
        A dict with ``width``, ``height``, ``header_frames`` (frame count
        declared in the stream header, 0 when the container omits it),
        ``packets`` (number of non-empty packets) and ``fps`` (None when
        unknown).

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
        MediaReadError: If the container cannot be opened or parsed, or has
            no video stream.
    """
    av = require_av()
    name = pathlib.Path(path).name
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise MediaReadError(f"{name} has no video stream")
            stream = container.streams.video[0]
            header_frames = int(stream.frames or 0)
            packets = sum(
                1 for packet in container.demux(stream) if packet.size
            )
            rate = stream.average_rate or stream.guessed_rate
            return {
                "width": int(stream.codec_context.width or 0),
                "height": int(stream.codec_context.height or 0),
                "header_frames": header_frames,
                "packets": packets,
                "fps": float(rate) if rate else None,
            }
    except MediaReadError:
        raise
    except Exception as exc:
        raise MediaReadError(f"{name} cannot be opened/parsed: {exc}") from exc


def decode_count(path: str | pathlib.Path) -> tuple[int, str | None]:
    """Decodes the first video stream to the end and counts the frames.

    Args:
        path: Path of the video file.

    Returns:
        The number of frames decoded and the error that stopped decoding,
        or None when the end of the stream was reached. A container that
        cannot be opened yields ``(0, error)``.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    av = require_av()
    count = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return 0, "no video stream"
            for _ in container.decode(container.streams.video[0]):
                count += 1
    except Exception as exc:  # noqa: BLE001
        # Where decoding broke off is the evidence for a premature end of
        # stream, so the error is returned instead of raised.
        return count, f"{type(exc).__name__}: {exc}"
    return count, None


def camera_videos(view: protocols.EpisodeView, camera: str) -> list[str]:
    """Returns the relative paths of the videos that belong to a camera.

    A video belongs to a camera when its file name without the extension
    equals the camera name exactly; substrings do not match.
    """
    return [
        relative_path
        for relative_path in view.list_videos()
        if pathlib.Path(relative_path).stem == camera
    ]


def required_cameras(params: dict[str, Any], operator_id: str) -> list[str]:
    """Returns the configured cameras without duplicates, in plan order.

    Args:
        params: Operator parameters.
        operator_id: Operator named in the error message.

    Raises:
        status.InfrastructureError: If ``cameras`` is not a non-empty list of
            non-empty strings. There is no default camera.
    """
    cameras = params.get("cameras")
    if (
        not isinstance(cameras, (list, tuple))
        or not cameras
        or not all(isinstance(camera, str) and camera for camera in cameras)
    ):
        raise status.InfrastructureError(
            f"{operator_id} requires an explicit non-empty cameras param "
            f"(no default camera), got: {cameras!r}"
        )
    return list(dict.fromkeys(cameras))


def cameras_spec() -> dict[str, Any]:
    """Returns the JSON schema of the required ``cameras`` parameter."""
    return {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "description": "camera/video streams to check (required, no default)",
    }


def require_view(
    ctx: protocols.EvaluationContext, operator_id: str
) -> protocols.EpisodeView:
    """Returns the converted episode view of the context.

    Args:
        ctx: Evaluation context.
        operator_id: Operator named in the error message.

    Raises:
        status.InfrastructureError: If the context has no view.
    """
    if ctx.view is None:
        raise status.InfrastructureError(
            f"{operator_id} requires an MBDF view (ctx.view is None)"
        )
    return ctx.view


def resolve_video(view: protocols.EpisodeView, camera: str) -> pathlib.Path:
    """Returns the path of the video of a camera.

    When several videos match, the first in sorted order is used; FMT-024
    is the check that judges uniqueness.

    Raises:
        status.DataDefectError: If the camera has no video. The reason code
            is ``MISSING_REQUIRED_ASSET``.
    """
    relative_paths = camera_videos(view, camera)
    if not relative_paths:
        raise status.DataDefectError(
            f"camera {camera} video artifact missing (expected {camera}.mp4)",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"camera": camera, "videos": view.list_videos()},
            impact={"affected_camera": camera},
            suggestion="check the conversion output or fix the cameras param",
        )
    return pathlib.Path(view.uri) / min(relative_paths)


def unreadable_asset(
    camera: str, path: pathlib.Path, exc: Exception
) -> status.DataDefectError:
    """Returns the defect for a camera video that cannot be read.

    Args:
        camera: Camera the video belongs to.
        path: Path of the video file.
        exc: Error raised while reading the video.

    Returns:
        A data defect with the reason code ``MISSING_REQUIRED_ASSET``.
    """
    return status.DataDefectError(
        f"camera {camera} video artifact unreadable: {exc}",
        reason_code=status.MISSING_REQUIRED_ASSET,
        observed={"camera": camera, "path": str(path), "error": str(exc)},
        impact={"affected_camera": camera},
        suggestion="re-convert or re-encode the video",
    )


def problem(camera: str, kind: str, detail: str) -> dict[str, str]:
    """Returns one entry of the ``problems`` list of a defect report.

    Args:
        camera: Camera, or comma-separated cameras, the problem concerns.
        kind: Machine-readable problem category.
        detail: Human-readable description.
    """
    return {"camera": camera, "kind": kind, "detail": detail}
