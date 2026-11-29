# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Per-frame exposure measurements shared by the video exposure checks."""

import numpy as np

from audition import protocols
from audition.operators.ext_video import common

_DEFAULT_LEVELS = (10.0, 16.0, 240.0, 0.9, 0.9)


def _test_pixels(
    luma: np.ndarray, levels: tuple[float, float, float, float, float]
) -> tuple[bool, bool, bool]:
    """Tests the nearest-rank black percentile and exposure fractions."""
    black_max, dark, bright, under_fraction, over_fraction = levels
    return (
        np.count_nonzero(luma <= black_max) >= (99 * luma.size + 99) // 100,
        np.mean(luma <= dark) >= under_fraction,
        np.mean(luma >= bright) >= over_fraction,
    )


def _full_scan_key(max_frames: int) -> tuple[str, int]:
    return ("default_exposure_and_sampled_diffs/bt601/1", max_frames)


def _full_scan(
    view: protocols.EpisodeView, camera: str, max_frames: int
) -> np.ndarray:
    """Measures full and sampled exposure plus sampled frame differences."""
    rows = []
    previous = None
    stride = common.DEFAULT_PIXEL_STRIDE
    for frame in common.iter_frames(view, camera, max_frames):
        full = common.luma(frame)
        if not full.size:
            raise common.empty_video(camera)
        sampled = common.luma(frame[::stride, ::stride])
        rows.append(
            (
                *_test_pixels(full, _DEFAULT_LEVELS),
                *_test_pixels(sampled, _DEFAULT_LEVELS),
                common.mean_frame_diff(previous, sampled),
            )
        )
        previous = sampled
    if not rows:
        raise common.empty_video(camera)
    return np.asarray(rows, dtype=np.float64)


def full_scan_planned(
    ctx: protocols.EvaluationContext, camera: str, max_frames: int
) -> bool:
    """Finds a scheduled default full-resolution scan of the same video."""
    if ctx.episode is None:
        return False
    black_max, _, _, under_fraction, over_fraction = _DEFAULT_LEVELS
    return any(
        operator.operator_id == "VID-002"
        and camera in (operator.params.get("cameras") or ())
        and (operator.params.get("max_frames") or 0) == max_frames
        and operator.params.get("black_p99_max", black_max) == black_max
        and operator.params.get("underexposed_fraction", under_fraction)
        == under_fraction
        and operator.params.get("overexposed_fraction", over_fraction)
        == over_fraction
        for operator in ctx.episode._post_convert_operators
    )


def _cached_full_scan(
    view: protocols.EpisodeView, camera: str, max_frames: int, *, needed: bool
) -> np.ndarray | None:
    """Reads or lazily computes a shared full-resolution scan."""
    key = _full_scan_key(max_frames)
    if needed:
        return common.cached_video_feature(
            view, camera, key, lambda: _full_scan(view, camera, max_frames)
        )
    return common.find_video_feature(view, camera, key)


def flags(
    view: protocols.EpisodeView,
    camera: str,
    max_frames: int,
    stride: int,
    *,
    black_p99_max: float,
    dark_level: float,
    bright_level: float,
    underexposed_fraction: float,
    overexposed_fraction: float,
    full_scan: bool = False,
) -> np.ndarray:
    """Returns black, underexposed and overexposed flags for each frame."""
    levels = (
        black_p99_max,
        dark_level,
        bright_level,
        underexposed_fraction,
        overexposed_fraction,
    )
    sampled = stride == common.DEFAULT_PIXEL_STRIDE
    if levels == _DEFAULT_LEVELS and (stride == 1 or sampled):
        measured = _cached_full_scan(
            view, camera, max_frames, needed=stride == 1 or full_scan
        )
        if measured is not None:
            flags_slice = slice(3, 6) if sampled else slice(0, 3)
            return measured[:, flags_slice].astype(bool)

    def measure() -> np.ndarray:
        values = []
        for frame in common.iter_frames(view, camera, max_frames, stride):
            pixels = common.luma(frame)
            if not pixels.size:
                raise common.empty_video(camera)
            values.append(_test_pixels(pixels, levels))
        if not values:
            raise common.empty_video(camera)
        return np.asarray(values, dtype=bool)

    key = ("exposure_flags/bt601/1", max_frames, stride, *levels)
    return common.cached_video_feature(view, camera, key, measure)


def frame_diffs(
    view: protocols.EpisodeView,
    camera: str,
    max_frames: int,
    stride: int,
    *,
    full_scan: bool = False,
) -> np.ndarray:
    """Uses adjacent-frame differences from a compatible exposure scan."""
    if stride == common.DEFAULT_PIXEL_STRIDE:
        measured = _cached_full_scan(view, camera, max_frames, needed=full_scan)
        if measured is not None:
            return measured[:, 6]
    return common.frame_diffs(view, camera, max_frames, stride)
