# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Runs of True in boolean sequences and closed-interval RLE.

The RLE form follows the convention of `MaskEvidence.rle`: closed intervals,
sorted and non-overlapping.
"""

import numpy as np


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Returns the runs of True as half-open intervals `[start, end)`.

    Args:
        mask: Boolean sequence; it is flattened first.

    Returns:
        The `(start, end)` pairs in ascending order.
    """
    flags = np.asarray(mask, dtype=bool).ravel()
    if flags.size == 0:
        return []
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [
        (int(start), int(end)) for start, end in zip(starts, ends, strict=True)
    ]


def bool_to_rle(mask: np.ndarray, origin: int = 0) -> list[list[int]]:
    """Encodes a boolean mask as closed intervals `[[start, end], ...]`.

    Args:
        mask: Boolean mask.
        origin: Offset added to every index.

    Returns:
        One closed interval per run of True.
    """
    return [
        [start + origin, end - 1 + origin] for start, end in true_runs(mask)
    ]


def rle_to_bool(
    rle: list[list[int]], length: int, origin: int = 0
) -> np.ndarray:
    """Decodes closed intervals into a boolean mask.

    Args:
        rle: Closed intervals `[[start, end], ...]`.
        length: Length of the mask.
        origin: Offset that was added to the indices when encoding.

    Returns:
        A boolean mask that is True inside the intervals.
    """
    mask = np.zeros(length, dtype=bool)
    for start, end in rle:
        mask[start - origin : end - origin + 1] = True
    return mask


def drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Clears the runs of True shorter than `min_len`; used for smoothing.

    Args:
        mask: Boolean mask.
        min_len: Shortest run that is kept.

    Returns:
        A copy of the mask without the short runs.
    """
    kept = np.asarray(mask, dtype=bool).copy()
    for start, end in true_runs(kept):
        if end - start < min_len:
            kept[start:end] = False
    return kept
