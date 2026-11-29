# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Explicit time and scale contracts for numerical motion checks.

Motion checks differentiate signals over time and compare signals with each
other. Both steps need evidence: real timestamps (or an explicitly nominal
frame rate) for the time step, and declared units or explicit scales for the
comparison. The helpers here resolve that evidence and raise
`EvidenceInsufficientError` instead of guessing when it is absent.
"""

from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

import numpy as np

from audition import dataview
from audition import protocols
from audition import status

TIME_SPEC: dict[str, Any] = {
    "time_mode": {
        "type": "string",
        "enum": ["timestamp", "nominal"],
        "default": "timestamp",
    },
    "gap_factor": {"type": "number", "exclusiveMinimum": 1, "default": 1.5},
    "signal_scales": {
        "type": "object",
        "default": {},
        "description": (
            "Positive per-signal scalar or per-channel characteristic scales"
        ),
    },
}


def insufficient(
    message: str, observed: dict[str, Any] | None = None
) -> NoReturn:
    """Raises an evidence-insufficient error marked as not verified.

    Args:
        message: User-facing explanation.
        observed: Measurements that explain what is absent.

    Raises:
        status.EvidenceInsufficientError: Always.
    """
    raise status.EvidenceInsufficientError(
        message,
        observed=observed,
        evidence={
            "verification_performed": False,
            "acceptance_status": "incomplete",
        },
    )


def motion_intervals(
    view: protocols.EpisodeView,
    names: Sequence[str],
    arrays: Sequence[np.ndarray],
    aligned: Any,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Resolves the time step between consecutive aligned samples.

    With `time_mode` set to `nominal` the step is `1 / fps_nominal` and no
    timeline is read. Otherwise every signal must be bound to a real timeline.
    Signals on different timelines are accepted only when the timelines share
    one clock, the alignment was made by timestamp and no matched sample
    crosses an unobserved gap. In timestamp mode `aligned.timeline_id` and
    `aligned.axis_len` are overwritten with the timeline of the first signal.

    Args:
        view: Episode view that describes the signals and loads timelines.
        names: Signal names, in the order of `arrays`.
        arrays: Signal arrays, one per name.
        aligned: Alignment result with the attributes `n`, `offset`, `record`,
            `timeline_id` and `axis_len`.
        params: Operator parameters; reads `time_mode`, `fps_nominal` and
            `gap_factor`.

    Returns:
        A `(dt, connected, timing)` tuple. `dt` holds the `n - 1` steps in
        seconds, `connected` flags the steps that do not span a gap, and
        `timing` describes the time source for the report.

    Raises:
        ValueError: If `fps_nominal` is not positive.
        status.EvidenceInsufficientError: If a signal has no real timeline or
            the timelines cannot be compared.
        status.DataDefectError: If an existing timeline has an invalid shape,
            length, value or order.
    """
    n = aligned.n
    if params.get("time_mode", "timestamp") == "nominal":
        return _nominal_intervals(n, params)
    axes, timelines, clocks = [], [], []
    for name, array in zip(names, arrays, strict=True):
        axis, stamps, clock = _signal_timeline(view, name, array)
        axes.append(axis)
        timelines.append(stamps)
        clocks.append(clock)
    if len(set(axes)) != 1:
        _require_cross_axis_alignment(axes, timelines, clocks, aligned, params)
    aligned.timeline_id = axes[0]
    aligned.axis_len = len(timelines[0])
    stamps = timelines[0][aligned.offset : aligned.offset + n]
    dt = np.diff(stamps) / 1e9
    period = float(np.median(dt)) if dt.size else 0.0
    connected = dt <= float(params.get("gap_factor", 1.5)) * period
    return (
        dt,
        connected,
        {
            "time_source": "timestamp",
            "timeline_id": axes[0],
            "duration_s": float(np.sum(dt)),
            "gap_count": int((~connected).sum()),
            "real_time_verified": True,
        },
    )


def observed_channel_scales(name: str, array: np.ndarray) -> list[float]:
    """Estimates positive column scales from one observed signal.

    Args:
        name: Signal name, used in diagnostics.
        array: Aligned samples with shape [frames, channels].

    Returns:
        Per-column P95 minus P5, with the full observed span as a fallback
        for sparse motion. Constant columns use 1 and have zero change.

    Raises:
        status.DataDefectError: If samples are non-finite or lack channels.
    """
    if array.ndim != 2 or array.shape[1] == 0:
        raise status.DataDefectError(
            "motion signal must have shape [frames, nonempty channels]",
            observed={"signal": name, "shape": list(array.shape)},
        )
    _require_finite_motion(array, name)
    lower, upper = np.percentile(array, [5, 95], axis=0)
    span = upper - lower
    extent = np.ptp(array, axis=0)
    return np.where(span > 0, span, np.where(extent > 0, extent, 1)).tolist()


def _require_finite_motion(array: np.ndarray, name: str) -> None:
    """Raises a data defect when a motion signal contains non-finite values."""
    if not np.isfinite(array).all():
        raise status.DataDefectError(
            "motion signal contains non-finite values",
            observed={"signal": name},
        )


def scaled_motion(
    view: protocols.EpisodeView,
    names: Sequence[str],
    arrays: Sequence[np.ndarray],
    params: Mapping[str, Any],
) -> np.ndarray:
    """Stacks the continuous signals after dividing each by its scale.

    Signals listed in `discrete_signals` are left out. Without explicit
    `signal_scales` the signals must declare one common unit, unless the time
    mode is nominal.

    Args:
        view: Episode view that provides the signal specifications.
        names: Signal names, in the order of `arrays`.
        arrays: Signal arrays of shape `[T, D]`, one per name.
        params: Operator parameters; reads `signal_scales`,
            `discrete_signals` and `time_mode`.

    Returns:
        The scaled signals stacked along the channel axis.

    Raises:
        ValueError: If a scale has the wrong shape or is not positive and
            finite.
        status.EvidenceInsufficientError: If no continuous signal is
            configured, units cannot be compared or a scale is absent.
        status.DataDefectError: If a signal holds non-finite values.
    """
    scales = params.get("signal_scales") or {}
    continuous = [
        (name, array)
        for name, array in zip(names, arrays, strict=True)
        if name not in (params.get("discrete_signals") or [])
    ]
    if not continuous:
        insufficient("no comparable continuous motion signal is configured")
    units = [view.signal_spec(name).unit for name, _ in continuous]
    if (
        not scales
        and params.get("time_mode", "timestamp") != "nominal"
        and (any(not unit for unit in units) or len(set(units)) != 1)
    ):
        insufficient(
            "units are undeclared or incomparable; provide per-signal "
            "normalization scales",
            {"units": units},
        )
    scaled = []
    for name, array in continuous:
        if scales and name not in scales:
            insufficient(
                "normalization scale missing for the selected signal",
                {"signal": name},
            )
        scale = np.asarray(scales.get(name, 1.0), dtype=float)
        if (
            scale.ndim > 1
            or (scale.ndim == 1 and scale.size != array.shape[1])
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError(f"Invalid signal_scales for {name}")
        _require_finite_motion(array, name)
        scaled.append(array / scale)
    return np.hstack(scaled)


def _nominal_intervals(
    n: int, params: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Returns constant steps derived from the nominal frame rate."""
    fps = float(params.get("fps_nominal", 30.0))
    if fps <= 0:
        raise ValueError("fps_nominal must be positive")
    return (
        np.full(max(n - 1, 0), 1 / fps),
        np.ones(max(n - 1, 0), bool),
        {
            "time_source": "explicit_nominal",
            "fps_nominal": fps,
            "real_time_verified": False,
        },
    )


def _signal_timeline(
    view: protocols.EpisodeView, name: str, array: np.ndarray
) -> tuple[str, np.ndarray, Any]:
    """Loads and validates the real timeline a signal is bound to.

    Args:
        view: Episode view.
        name: Signal name.
        array: Signal array; its length must match the timeline.

    Returns:
        A `(timeline_id, timestamps, clock_id)` tuple with the timestamps in
        nanoseconds as float64.

    Raises:
        status.EvidenceInsufficientError: If the signal has no timeline or the
            timeline cannot be read.
        status.DataDefectError: If the timeline is not one-dimensional, has
            another length than the signal, or is not finite and strictly
            increasing.
    """
    axis = view.describe_data(dataview.DataRef("signal", name)).timeline_id
    if not axis:
        insufficient("signal is not bound to a real timeline", {"signal": name})
    if axis not in view.list_timelines():
        insufficient(
            "required real timeline is missing",
            {"signal": name, "timeline": axis},
        )
    raw = view.load_timestamps(axis)
    values = raw.get("timestamp_ns") if isinstance(raw, dict) else None
    if values is None:
        insufficient(
            "timeline lacks the timestamp_ns field", {"timeline": axis}
        )
    stamps = np.asarray(values, dtype=np.float64)
    if (
        stamps.ndim != 1
        or len(stamps) != len(array)
        or not np.isfinite(stamps).all()
        or np.any(np.diff(stamps) <= 0)
    ):
        raise status.DataDefectError(
            "timeline has an invalid shape, length, finiteness or order",
            observed={
                "timeline": axis,
                "samples": len(stamps),
                "signal_length": len(array),
            },
        )
    return axis, stamps, raw.get("clock_id")


def _require_cross_axis_alignment(
    axes: list[str],
    timelines: list[np.ndarray],
    clocks: list[Any],
    aligned: Any,
    params: Mapping[str, Any],
) -> None:
    """Checks that signals on different timelines were aligned in real time.

    Index-based concatenation across timelines is rejected. The timelines
    must share one clock, the alignment must have been made by timestamp, and
    every reference sample must have a neighbour on each other timeline that
    is closer than `gap_factor` median periods.

    Args:
        axes: Timeline id of every signal.
        timelines: Timestamps of every signal.
        clocks: Clock id of every timeline.
        aligned: Alignment result with `n`, `offset` and `record`.
        params: Operator parameters; reads `gap_factor`.

    Raises:
        status.EvidenceInsufficientError: If any of the conditions fails.
    """
    if (
        not clocks[0]
        or len(set(clocks)) != 1
        or not aligned.record
        or aligned.record.get("mode") != "timestamp"
    ):
        insufficient(
            "cross-timeline motion check lacks same-clock real-time "
            "alignment; cannot concatenate by index",
            {"axes": axes},
        )
    reference = timelines[0][aligned.offset : aligned.offset + aligned.n]
    for other in timelines[1:]:
        right = np.minimum(np.searchsorted(other, reference), other.size - 1)
        left = np.maximum(right - 1, 0)
        error = np.minimum(
            abs(other[left] - reference), abs(other[right] - reference)
        )
        if np.any(
            error
            > float(params.get("gap_factor", 1.5)) * np.median(np.diff(other))
        ):
            insufficient(
                "cross-timeline alignment spans an unobserved gap",
                {"axes": axes},
            )
