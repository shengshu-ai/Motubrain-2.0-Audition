# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Length tolerance and alignment for multi-stream signals.

Streams whose lengths differ by a relative amount of at most three parts in
ten thousand are accepted as consistent. They are aligned at the head and
truncated to the shortest length.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

DEFAULT_LENGTH_TOLERANCE_RATIO = 3e-4

LENGTH_TOLERANCE_PARAM_SPEC: dict[str, Any] = {
    "type": "number",
    "minimum": 0,
    "maximum": 1,
    "default": DEFAULT_LENGTH_TOLERANCE_RATIO,
}


def length_spread_ratio(lengths: Iterable[int]) -> float:
    """Returns the relative spread `(max - min) / max` of the lengths.

    Args:
        lengths: Stream lengths.

    Returns:
        The relative spread, or 0.0 when there are no lengths or the longest
        one is 0.
    """
    values = [int(length) for length in lengths]
    if not values or max(values) == 0:
        return 0.0
    return (max(values) - min(values)) / max(values)


def align_lengths(
    lengths: Mapping[str, int],
    tolerance_ratio: float = DEFAULT_LENGTH_TOLERANCE_RATIO,
) -> tuple[int | None, float]:
    """Decides the common length of several streams.

    Args:
        lengths: Length of each stream by name.
        tolerance_ratio: Largest accepted relative spread of the lengths.

    Returns:
        A `(common_length, ratio)` pair. `common_length` is the shortest
        length when the relative spread `ratio` is within the tolerance, and
        None otherwise.
    """
    ratio = length_spread_ratio(lengths.values())
    if ratio > float(tolerance_ratio):
        return None, ratio
    shortest = min(int(length) for length in lengths.values()) if lengths else 0
    return shortest, ratio


def length_alignment_record(
    lengths: Mapping[str, int],
    ratio: float,
    tolerance_ratio: float,
    common_len: int | None,
) -> dict[str, Any]:
    """Builds the length alignment record written into reports.

    Args:
        lengths: Length of each stream by name.
        ratio: Relative spread of the lengths.
        tolerance_ratio: Largest accepted relative spread.
        common_len: Length the streams were truncated to.

    Returns:
        A dict with the keys `lengths`, `ratio`, `tolerance` and
        `truncated_to`. `truncated_to` is None when all lengths are equal.
    """
    values = {name: int(length) for name, length in lengths.items()}
    truncated = common_len if len(set(values.values())) > 1 else None
    return {
        "lengths": values,
        "ratio": float(ratio),
        "tolerance": float(tolerance_ratio),
        "truncated_to": truncated,
    }


def pad_mask(mask: np.ndarray, length: int) -> np.ndarray:
    """Pads a boolean mask with False at the tail up to `length`.

    Tail frames that were dropped by truncation were never checked, so they
    are not counted as defects. Padding keeps the mask as long as the longest
    signal.

    Args:
        mask: Boolean mask.
        length: Target length.

    Returns:
        The mask itself when it is already long enough, otherwise a padded
        copy.
    """
    flags = np.asarray(mask, dtype=bool)
    if flags.shape[0] >= length:
        return flags
    return np.concatenate(
        [flags, np.zeros(length - flags.shape[0], dtype=bool)]
    )


def align_by_timestamps(
    timestamps: Mapping[str, np.ndarray],
    reference: str,
    tolerance_ratio: float = DEFAULT_LENGTH_TOLERANCE_RATIO,
) -> dict[str, Any]:
    """Aligns streams that have independent timelines by time.

    This is equivalent to resampling every stream to one timeline first. The
    common time window is `[max(first sample), min(last sample)]`. The streams
    can be aligned only when the relative spread of their sample counts inside
    the window is within the tolerance. The samples of `reference` inside the
    window are the base; every other stream contributes its sample nearest in
    time.

    Args:
        timestamps: Timestamps of each stream in nanoseconds, by name.
        reference: Name of the stream the others are aligned to.
        tolerance_ratio: Largest accepted relative spread of the in-window
            sample counts.

    Returns:
        A dict with the keys:
            ok: Whether the streams can be aligned.
            ratio: Relative spread of the in-window sample counts.
            in_window: Number of samples inside the window per stream.
            window_ns: The `[start, end]` of the common window.
            ref_index: Indices of the in-window samples of `reference` on its
                own timeline, or None when `ok` is False.
            index: Matching indices per stream, or None when `ok` is False.
    """
    series = {
        name: np.asarray(values, dtype=np.int64)
        for name, values in timestamps.items()
    }
    window_start = max(int(stamps[0]) for stamps in series.values())
    window_end = min(int(stamps[-1]) for stamps in series.values())
    in_window = {
        name: int(
            np.count_nonzero((stamps >= window_start) & (stamps <= window_end))
        )
        for name, stamps in series.items()
    }
    ratio = length_spread_ratio(in_window.values())
    result = {
        "ok": False,
        "ratio": float(ratio),
        "in_window": in_window,
        "window_ns": [window_start, window_end],
        "ref_index": None,
        "index": None,
    }
    if (
        window_end < window_start
        or min(in_window.values(), default=0) == 0
        or ratio > float(tolerance_ratio)
    ):
        return result
    ref_stamps = series[reference]
    ref_index = np.flatnonzero(
        (ref_stamps >= window_start) & (ref_stamps <= window_end)
    )
    targets = ref_stamps[ref_index]
    index = {}
    for name, stamps in series.items():
        if name == reference:
            index[name] = ref_index
            continue
        pos = np.clip(np.searchsorted(stamps, targets), 1, len(stamps) - 1)
        left, right = stamps[pos - 1], stamps[pos]
        index[name] = np.where(
            np.abs(targets - left) <= np.abs(right - targets), pos - 1, pos
        )
    result.update(ok=True, ref_index=ref_index, index=index)
    return result
