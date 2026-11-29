# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-044: plausibility of encoded bitrate and file size.

The check reads container metadata only and never decodes frames: file size,
duration, bitrate, codec, profile, pixel format, resolution and frame rate.
The bitrate is taken from the container, then from the video stream, and is
otherwise derived from file size and duration. From these the check derives
the bits per pixel, defined as bitrate / (width x height x frame rate).

A low bitrate only triggers an audit; it does not prove low quality on its
own, and a high bitrate does not guarantee information content. Scene
complexity and the decoded quality of key regions are not measured here.
"""

import os
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_video import common
from audition.operators.ext_video import reasons

DEFAULT_MIN_BPP = 0.02


class BitrateVolumeCheck(common.VideoOperator):
    """Checks that the bitrate of each camera video is above a baseline.

    The verdict is ``warn`` when the bits per pixel fall below
    ``min_bits_per_pixel``, when the bitrate falls below
    ``min_bitrate_kbps``, or when the container metadata does not yield a
    bitrate or the bits per pixel. Otherwise the verdict is ``pass``. The
    check never fails an episode, and it applies to every episode with the
    configured videos.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose videos are checked. Required.
        min_bits_per_pixel: Smallest acceptable bits per pixel.
        min_bitrate_kbps: Smallest acceptable bitrate in kbit/s; null
            disables this bound.
    """

    operator_id = "EXT-044"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return common.make_spec(
            {
                "min_bits_per_pixel": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": DEFAULT_MIN_BPP,
                },
                "min_bitrate_kbps": {
                    "type": ["number", "null"],
                    "minimum": 0.0,
                    "default": None,
                },
            },
            decode=False,
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Derives bitrate and bits per pixel of each camera video.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A report with the container metadata of each camera and a
            warning for each camera with a low or unknown bitrate.

        Raises:
            status.DependencyMissingError: If PyAV is not installed.
            status.EvidenceInsufficientError: If the view or the cameras are
                missing, or a container cannot be read.
        """
        view = common.require_view(ctx)
        min_bpp = float(self.param("min_bits_per_pixel", DEFAULT_MIN_BPP))
        min_kbps = self.params.get("min_bitrate_kbps")
        min_kbps = None if min_kbps is None else float(min_kbps)
        thresholds = {
            "min_bits_per_pixel": min_bpp,
            "min_bitrate_kbps": min_kbps,
        }
        outcome = common.Outcome()
        for camera in self.cameras():
            path = common.video_path(view, camera)
            metadata = _measure(path)
            outcome.per_camera[camera] = metadata
            bitrate = metadata["bit_rate"]
            bits_per_pixel = metadata["bits_per_pixel"]
            if bitrate is None or bits_per_pixel is None:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_BITRATE_METADATA_MISSING,
                        f"camera {camera}: cannot derive bitrate/bits per "
                        "pixel from container metadata",
                        detail="container lacks bitrate and duration, or fps "
                        "is unknown",
                        observed=metadata,
                        thresholds=thresholds,
                        evidence={"camera": camera},
                        suggestion=(
                            "Fill in container duration/fps metadata "
                            "and re-check"
                        ),
                    )
                )
                continue
            low = bits_per_pixel < min_bpp or (
                min_kbps is not None and bitrate / 1000 < min_kbps
            )
            if low:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_BITRATE_LOW,
                        f"camera {camera} bitrate is low "
                        f"({bitrate / 1000:.0f} kbps, "
                        f"{bits_per_pixel:.4f} bit/px)",
                        detail="low bitrate only triggers an audit and does "
                        "not prove low quality on its own; review together "
                        "with scene complexity and key-region quality",
                        observed=metadata,
                        thresholds=thresholds,
                        evidence={"camera": camera, "path": path},
                        suggestion=(
                            "Spot-check decoded quality of key regions "
                            "and check encoding parameters"
                        ),
                    )
                )
        return common.build_report(
            self.operator_id,
            outcome,
            thresholds=thresholds,
            pass_summary="bitrate and file size are above baseline",
        )


def _measure(path: str) -> dict[str, Any]:
    """Returns container metadata extended with size and bitrate figures.

    Args:
        path: Path of the video file.

    Returns:
        The metadata of `_probe_container` plus ``file_size_bytes``,
        ``bit_rate``, ``bits_per_pixel``, ``bytes_per_frame`` (only when the
        frame count is known) and ``scene_complexity``. ``bit_rate`` and
        ``bits_per_pixel`` are None when they cannot be derived.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
        status.EvidenceInsufficientError: If the container cannot be read.
    """
    metadata = _probe_container(path)
    size = os.path.getsize(path)
    metadata["file_size_bytes"] = size
    duration = metadata["duration_s"]
    bitrate = (
        metadata["container_bit_rate"]
        or metadata["stream_bit_rate"]
        or (size * 8 / duration if duration else None)
    )
    metadata["bit_rate"] = bitrate
    pixel_rate = metadata["width"] * metadata["height"] * (metadata["fps"] or 0)
    metadata["bits_per_pixel"] = (
        bitrate / pixel_rate if bitrate and pixel_rate else None
    )
    if metadata["n_frames"]:
        metadata["bytes_per_frame"] = size / metadata["n_frames"]
    metadata["scene_complexity"] = "not assessed (metadata only, no decoding)"
    return metadata


def _probe_container(path: str) -> dict[str, Any]:
    """Reads container and video stream metadata without decoding.

    Args:
        path: Path of the video file.

    Returns:
        Codec, profile, pixel format, resolution, frame rate, frame count,
        duration in seconds, container and stream bitrate, and the number of
        audio streams. Values the container does not declare are None.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
        status.EvidenceInsufficientError: If the container cannot be read.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            "Video metadata requires PyAV (pip install av)"
        ) from exc
    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            codec = stream.codec_context
            rate = stream.average_rate or stream.guessed_rate
            fps = float(rate) if rate else None
            duration = None
            if container.duration:
                # Container durations are in microseconds.
                duration = float(container.duration) / 1e6
            elif stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            frames = int(stream.frames or 0)
            if not duration and frames and fps:
                duration = frames / fps
            return {
                "codec": codec.name,
                "profile": getattr(codec, "profile", None),
                "pix_fmt": getattr(codec, "pix_fmt", None)
                or getattr(stream, "pix_fmt", None),
                "width": int(codec.width),
                "height": int(codec.height),
                "fps": fps,
                "n_frames": frames or None,
                "duration_s": duration,
                "container_bit_rate": int(container.bit_rate)
                if container.bit_rate
                else None,
                "stream_bit_rate": int(codec.bit_rate)
                if codec.bit_rate
                else None,
                "audio_streams": len(container.streams.audio),
            }
    except status.DependencyMissingError:
        raise
    except Exception as exc:
        raise status.EvidenceInsufficientError(
            f"video container unreadable: {path} ({exc})",
            reason_code=reasons.EXT_VIDEO_CONTAINER_UNREADABLE,
            observed={"path": path, "error": str(exc)},
        ) from exc
