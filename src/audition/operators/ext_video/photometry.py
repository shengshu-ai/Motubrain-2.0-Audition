# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared per-frame brightness and colour measurements for video audits."""

import numpy as np

from audition import protocols
from audition import status
from audition.operators.ext_video import common
from audition.operators.ext_video import reasons


def _feature_key(roi: common.Roi | None, limit: int, stride: int) -> tuple:
    return ("photometry/bt601-f32/2", roi, limit, stride)


def _measure_photometry(
    view: protocols.EpisodeView,
    camera: str,
    roi: common.Roi | None,
    max_frames: int,
    stride: int,
) -> np.ndarray:
    """Caches both operators' statistics without retaining pixel frames."""

    def measure() -> np.ndarray:
        rows = []
        for frame in common.iter_frames(view, camera, max_frames, stride):
            luma = common.luma(frame)
            full_mean = float(luma.mean())
            roi_mean = (
                float(common.crop(luma, roi).mean()) if roi else full_mean
            )
            low, high = np.percentile(luma, [5, 95])
            region = common.crop(frame, roi)
            # The colour check reduces a contiguous ROI luma image. A
            # strided slice of the full luma image can round differently.
            color_luma = float(common.luma(region).mean()) if roi else full_mean
            if region.ndim == 2 or (region.ndim == 3 and region.shape[-1] == 1):
                rgb = [color_luma] * 3
            elif region.ndim == 3 and region.shape[-1] >= 3:
                rgb = [
                    float(region[..., channel].mean()) for channel in range(3)
                ]
            else:
                rgb = [np.nan] * 3
            rows.append(
                (
                    full_mean,
                    roi_mean,
                    float(high) - float(low),
                    color_luma,
                    *rgb,
                )
            )
        if not rows:
            raise common.empty_video(camera)
        return np.asarray(rows)

    return common.cached_video_feature(
        view, camera, _feature_key(roi, max_frames, stride), measure
    )


def luma_statistics(
    view: protocols.EpisodeView,
    camera: str,
    roi: common.Roi | None,
    max_frames: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns full-frame and ROI mean luma, and the P95-P5 luma range."""
    measured = _measure_photometry(view, camera, roi, max_frames, stride)
    return (
        measured[:, 0],
        measured[:, 1] if roi else np.empty(0),
        measured[:, 2],
    )


def frame_colors(
    view: protocols.EpisodeView,
    camera: str,
    roi: common.Roi | None,
    max_frames: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decodes a video and measures brightness and colour of every frame.

    Args:
        view: Episode view that opens the video.
        camera: Camera whose video is decoded.
        roi: Normalised region that restricts the measurement, or None.
        max_frames: Maximum number of frames to decode; 0 means no limit.
        stride: Spatial subsampling step applied to each frame.

    Returns:
        The mean luma of each frame, and the mean RGB of each frame with
        shape ``[frames, 3]``. Channel means are clamped to at least 1 so
        that the channel ratios stay finite.

    Raises:
        status.EvidenceInsufficientError: If the video cannot be decoded or
            has no frames.
    """
    measured = _measure_photometry(view, camera, roi, max_frames, stride)
    rgb = measured[:, 4:]
    if not np.isfinite(rgb).all():
        raise status.EvidenceInsufficientError(
            f"video has no usable grayscale or RGB values: {camera}",
            reason_code=reasons.EXT_VIDEO_PIXELS_UNAVAILABLE,
            observed={"camera": camera},
        )
    return measured[:, 3], np.maximum(rgb, 1.0)
