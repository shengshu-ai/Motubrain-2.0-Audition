# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Robust statistics: MAD-based z-scores and nearest-rank percentiles."""

import numpy as np

MAD_SCALE = 1.4826
MAD_FLOOR = 1e-8


def robust_z(x: np.ndarray) -> np.ndarray:
    """Returns the robust z-score of every value.

    The score is `|x - median| / max(MAD_SCALE * MAD, MAD_FLOOR)`, where MAD
    is the median absolute deviation.

    Args:
        x: Input values.

    Returns:
        Scores with the shape of `x`; an empty array for empty input.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    return np.abs(x - median) / max(MAD_SCALE * mad, MAD_FLOOR)


def nearest_rank_percentile(x: np.ndarray, q: float) -> float:
    """Returns the nearest-rank percentile `sorted[ceil(q / 100 * n) - 1]`.

    Args:
        x: Input values; they are flattened first.
        q: Percentile in [0, 100].

    Returns:
        The value at the nearest rank.

    Raises:
        ValueError: If `x` is empty.
    """
    ordered = np.sort(np.asarray(x, dtype=np.float64).ravel())
    if ordered.size == 0:
        raise ValueError("empty sequence has no percentile")
    rank = max(int(np.ceil(q / 100.0 * ordered.size)) - 1, 0)
    return float(ordered[rank])
