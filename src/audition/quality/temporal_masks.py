# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Projection of defect masks between timelines using declared time support.

Every sample of a timeline covers a half-open interval ``[start, end)`` in
nanoseconds. The interval is taken from declared support only: a per-sample
duration, the duration of the last sample, or an end time. Masks are never
mapped by index ratio, and the duration of the last sample is never guessed
from earlier spacing. Times stay in nanoseconds until they are reported, which
preserves sub-microsecond differences on epoch-scale timestamps.
"""

from collections.abc import Iterable, Mapping
import dataclasses
from typing import Any, NoReturn

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status

_CLOCK_MAP_KEYS = (
    "source_clock",
    "target_clock",
    "scale",
    "offset_ns",
    "max_error_ns",
    "max_allowed_error_ns",
    "valid_range_ns",
)


def insufficient(message: str, **observed: Any) -> NoReturn:
    """Raises an error stating that the evidence does not allow a verdict.

    Args:
        message: User-facing description of what is missing.
        **observed: Values recorded as the observed data of the error.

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


def axis_intervals(
    view: protocols.EpisodeView,
    axis: str,
    *,
    axis_support: Mapping[str, Mapping[str, Any]] | None = None,
    domain: str = "state_frame",
    length: int | None = None,
) -> tuple[np.ndarray, str | None]:
    """Returns the time interval covered by every sample of a timeline.

    The support of a sample comes from the timeline payload, overridden by
    ``axis_support[axis]``. Recognised keys are ``sample_duration_ns`` (scalar
    or one value per sample), ``last_duration_ns``, ``end_time_ns`` and
    ``max_gap_ns``. Without a per-sample duration, a sample lasts until the
    next one and only the last sample needs declared support.

    Args:
        view: Episode view that provides `load_timestamps`.
        axis: Timeline id.
        axis_support: Declared time support per timeline id.
        domain: Mask domain. For ``action_transition`` the intervals are the
            transitions between consecutive samples.
        length: Expected number of intervals, or None to skip the check.

    Returns:
        A pair of an ``[N, 2]`` array of ``[start, end)`` nanosecond intervals
        and the clock id of the timeline (None when undeclared).

    Raises:
        status.EvidenceInsufficientError: If the timeline is unavailable, has
            no timestamps, lacks declared support for the last sample, or
            cannot be represented with nanosecond precision.
        reporting.MaskMergeError: If the timestamps are empty, non-finite or
            not increasing, if the intervals are empty or overlap, or if
            their number differs from `length`.
    """
    raw = _load_timeline(view, axis)
    timestamps = _timestamps_ns(raw, axis)
    config = {**raw, **((axis_support or {}).get(axis) or {})}
    if domain == "action_transition" and length in (None, len(timestamps) - 1):
        starts, ends = timestamps[:-1], timestamps[1:]
    else:
        starts = timestamps
        ends = _sample_ends(timestamps, config, axis)
    if length is not None and len(starts) != length:
        raise reporting.MaskMergeError(
            f"mask length {length} does not match time support "
            f"{len(starts)}: {axis}"
        )
    if not np.isfinite(ends).all() or np.any(ends <= starts):
        raise reporting.MaskMergeError(
            f"timeline {axis} sample support must be a finite positive interval"
        )
    # Overlapping supports would give one physical duration several weights.
    if len(starts) > 1 and np.any(ends[:-1] > starts[1:]):
        raise reporting.MaskMergeError(
            f"timeline {axis} gate support intervals overlap"
        )
    return np.column_stack((starts, ends)), raw.get("clock_id")


def _load_timeline(view: protocols.EpisodeView, axis: str) -> dict[str, Any]:
    """Loads a timeline payload, requiring real timestamps."""
    try:
        raw = view.load_timestamps(axis)
    except dataview.DataAccessError as exc:
        if exc.availability in ("missing", "unbound", "unsupported"):
            insufficient(
                "gating timeline unavailable",
                timeline=axis,
                availability=exc.availability,
            )
        raise
    except (KeyError, FileNotFoundError) as exc:
        insufficient("gating timeline missing", timeline=axis, error=str(exc))
    if not isinstance(raw, dict) or "timestamp_ns" not in raw:
        insufficient("timeline lacks real-time support", timeline=axis)
    return raw


def _timestamps_ns(raw: Mapping[str, Any], axis: str) -> np.ndarray:
    """Returns the timestamps of a payload as an exact, increasing array."""
    source = np.asarray(raw["timestamp_ns"])
    if np.issubdtype(source.dtype, np.integer):
        # Keep integer epoch timestamps exact even on platforms where
        # longdouble has the same precision as float64.
        timestamps = source.astype(np.int64)
    else:
        timestamps = np.asarray(raw["timestamp_ns"], dtype=np.longdouble)
        if _lacks_ns_precision(timestamps):
            insufficient(
                "float timestamps cannot guarantee nanosecond precision",
                timeline=axis,
            )
    if (
        timestamps.ndim != 1
        or not timestamps.size
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise reporting.MaskMergeError(
            f"timeline {axis} is empty, non-finite, or not increasing"
        )
    return timestamps


def _lacks_ns_precision(values: np.ndarray) -> bool:
    """Returns whether float arithmetic on the values may lose nanoseconds.

    This happens on platforms whose long double is no wider than float64,
    once a magnitude reaches 2**53.
    """
    return bool(
        np.finfo(np.longdouble).nmant <= 52 and np.any(np.abs(values) >= 2**53)
    )


def _sample_ends(
    timestamps: np.ndarray, config: Mapping[str, Any], axis: str
) -> np.ndarray:
    """Returns the end of every sample interval from the declared support."""
    duration = config.get("sample_duration_ns")
    if duration is not None:
        return _ends_from_sample_duration(timestamps, duration, axis)
    return _ends_from_next_sample(timestamps, config, axis)


def _ends_from_sample_duration(
    timestamps: np.ndarray, duration: Any, axis: str
) -> np.ndarray:
    """Returns sample ends for a declared scalar or per-sample duration."""
    dtype = (
        np.int64
        if np.issubdtype(timestamps.dtype, np.integer)
        and np.issubdtype(np.asarray(duration).dtype, np.integer)
        else np.longdouble
    )
    if dtype is np.longdouble and _lacks_ns_precision(timestamps):
        insufficient(
            "non-integer time support cannot guarantee nanosecond precision",
            timeline=axis,
        )
    durations = np.broadcast_to(
        np.asarray(duration, dtype=dtype), timestamps.shape
    )
    return timestamps + durations


def _ends_from_next_sample(
    timestamps: np.ndarray, config: Mapping[str, Any], axis: str
) -> np.ndarray:
    """Returns sample ends when each sample lasts until the next one.

    The last sample needs ``last_duration_ns`` or ``end_time_ns``. When
    ``max_gap_ns`` is declared, a larger gap between samples is not bridged.
    """
    last = config.get("last_duration_ns")
    if last is None and config.get("end_time_ns") is not None:
        last = config["end_time_ns"] - timestamps[-1]
    if last is None:
        insufficient(
            "time support of the last sample is undeclared; not guessed "
            "from past intervals",
            timeline=axis,
        )
    if np.issubdtype(timestamps.dtype, np.integer) and isinstance(
        last, (int, np.integer)
    ):
        ends = np.r_[timestamps[1:], timestamps[-1] + np.int64(last)]
    else:
        if _lacks_ns_precision(timestamps):
            insufficient(
                "non-integer last-sample support cannot guarantee "
                "nanosecond precision",
                timeline=axis,
            )
        ends = np.r_[timestamps[1:], timestamps[-1] + np.longdouble(last)]
    max_gap = config.get("max_gap_ns")
    if max_gap is not None and np.any(np.diff(timestamps) > max_gap):
        insufficient(
            "sampling gap lacks per-sample durations; coverage cannot be "
            "extended",
            timeline=axis,
        )
    return ends


def map_clock(
    intervals: np.ndarray,
    source_axis: str,
    source_clock: str | None,
    target_clock: str | None,
    clock_maps: Mapping[str, Mapping[str, Any]] | None = None,
) -> np.ndarray:
    """Maps intervals from the clock of one timeline to another clock.

    Args:
        intervals: ``[N, 2]`` array of intervals on the source clock.
        source_axis: Timeline id of the intervals; key into `clock_maps`.
        source_clock: Clock id of the source timeline.
        target_clock: Clock id of the target timeline.
        clock_maps: Declared linear clock mappings per source timeline. A
            mapping has the keys ``source_clock``, ``target_clock``,
            ``scale``, ``offset_ns``, ``max_error_ns``,
            ``max_allowed_error_ns`` and ``valid_range_ns``.

    Returns:
        The intervals themselves when both timelines share a declared clock.
        Otherwise the mapped intervals, widened on both sides by the declared
        mapping error.

    Raises:
        status.EvidenceInsufficientError: If no verifiable mapping between
            the two clocks is declared, if its error exceeds the allowed
            bound, if the intervals leave its valid range, or if the mapping
            cannot be applied with nanosecond precision.
        ValueError: If the declared mapping is malformed.
    """
    if source_clock and source_clock == target_clock:
        return intervals
    mapping = (clock_maps or {}).get(source_axis) or {}
    if (
        any(key not in mapping for key in _CLOCK_MAP_KEYS)
        or not source_clock
        or not target_clock
    ):
        insufficient(
            "no verifiable shared clock or clock mapping declared across "
            "timelines",
            timeline=source_axis,
        )
    if (
        mapping["source_clock"] != source_clock
        or mapping["target_clock"] != target_clock
    ):
        insufficient(
            "clock mapping does not match the source and target clocks",
            timeline=source_axis,
        )
    scale = np.longdouble(mapping["scale"])
    offset = np.longdouble(mapping["offset_ns"])
    error = mapping["max_error_ns"]
    allowed_error = mapping["max_allowed_error_ns"]
    lo, hi = mapping["valid_range_ns"]
    if (
        not np.isfinite([scale, offset, error, allowed_error, lo, hi]).all()
        or scale <= 0
        or error < 0
        or allowed_error < 0
        or hi <= lo
    ):
        raise ValueError("Invalid clock mapping contract")
    if error > allowed_error or intervals[0, 0] < lo or intervals[-1, 1] > hi:
        insufficient(
            "clock mapping error exceeds the bound or coverage is "
            "insufficient; extrapolation refused",
            timeline=source_axis,
        )
    if _lacks_ns_precision(intervals):
        insufficient(
            "cross-clock mapping cannot guarantee nanosecond precision "
            "on this platform",
            timeline=source_axis,
        )
    mapped = intervals * scale + offset
    # Include the declared error envelope instead of hiding timing uncertainty.
    mapped[:, 0] -= error
    mapped[:, 1] += error
    return mapped


def union_intervals(intervals: Iterable[Any]) -> list[list[Any]]:
    """Merges overlapping or touching intervals.

    Args:
        intervals: ``(start, end)`` pairs in any order.

    Returns:
        The merged ``[start, end]`` pairs sorted by start.
    """
    merged = []
    for lo, hi in sorted(intervals, key=lambda span: span[0]):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def bool_rle(flags: np.ndarray) -> list[list[int]]:
    """Encodes a boolean array as closed ``[first, last]`` index runs."""
    changes = np.diff(np.r_[False, flags, False].astype(int))
    return [
        [int(start), int(stop - 1)]
        for start, stop in zip(
            np.flatnonzero(changes == 1),
            np.flatnonzero(changes == -1),
            strict=True,
        )
    ]


def project_mask(
    view: protocols.EpisodeView,
    mask: reporting.MaskEvidence,
    target_axis: Mapping[str, str],
    *,
    axis_support: Mapping[str, Mapping[str, Any]] | None = None,
    clock_maps: Mapping[str, Mapping[str, Any]] | None = None,
    overlap_ratio: float = 0.0,
) -> reporting.MaskEvidence:
    """Projects a mask onto another timeline by overlap in time.

    A target sample is flagged when the flagged source intervals overlap it
    for a positive duration that is at least `overlap_ratio` of the target
    sample's own duration. Intervals that only touch do not overlap.

    Args:
        view: Episode view that provides both timelines.
        mask: Mask to project. It must be valid and use closed intervals.
        target_axis: Target ``timeline_id`` and optional ``domain`` (default
            ``state_frame``).
        axis_support: Declared time support per timeline (see
            `axis_intervals`).
        clock_maps: Declared clock mappings per source timeline (see
            `map_clock`). Needed when the timelines differ and do not share
            a clock.
        overlap_ratio: Minimum overlap as a fraction of the target sample
            duration, in ``[0, 1]``.

    Returns:
        A copy of the mask on the target timeline. Its
        ``projection_coverage`` records how much of the target timeline the
        source timeline observes and which target samples it does not fully
        cover.

    Raises:
        reporting.MaskMergeError: If the mask is invalid or a timeline has
            no usable intervals.
        ValueError: If `overlap_ratio` is outside ``[0, 1]``.
        status.EvidenceInsufficientError: If time support or a clock mapping
            is not declared.
    """
    if mask.validate() or mask.interval != "closed":
        raise reporting.MaskMergeError("invalid masks cannot be time-mapped")
    if not 0 <= overlap_ratio <= 1:
        raise ValueError("overlap_ratio must be in [0, 1]")
    source, source_clock = axis_intervals(
        view,
        mask.timeline_id,
        axis_support=axis_support,
        domain=mask.domain,
        length=mask.length,
    )
    target_id = target_axis["timeline_id"]
    domain = target_axis.get("domain", "state_frame")
    target, target_clock = axis_intervals(
        view, target_id, axis_support=axis_support, domain=domain
    )
    if mask.timeline_id != target_id:
        source = map_clock(
            source, mask.timeline_id, source_clock, target_clock, clock_maps
        )
    flagged = np.zeros(len(source), dtype=bool)
    for lo, hi in mask.rle:
        flagged[lo - mask.index_origin : hi - mask.index_origin + 1] = True
    amounts = _overlap_durations(union_intervals(source[flagged]), target)
    coverage = _overlap_durations(union_intervals(source), target)
    durations = target[:, 1] - target[:, 0]
    projection_coverage = {
        "coverage_ratio": float(coverage.sum() / durations.sum()),
        "uncovered_target_frames": bool_rle(coverage < durations),
        "source_timeline": mask.timeline_id,
        "target_timeline": target_id,
    }
    flags = (amounts > 0) & (
        amounts >= overlap_ratio * (target[:, 1] - target[:, 0])
    )
    return dataclasses.replace(
        mask,
        timeline_id=target_id,
        domain=domain,
        time_base="transition_index"
        if domain == "action_transition"
        else "frame_index",
        length=len(target),
        index_origin=0,
        interval="closed",
        rle=bool_rle(flags),
        denominator_ref=reporting.full_axis_denominator(target_id),
        maps_to=f"{mask.timeline_id}->{target_id}",
        affected_targets=list(mask.affected_targets),
        projection_coverage=projection_coverage,
    )


def _overlap_durations(spans: Iterable[Any], target: np.ndarray) -> np.ndarray:
    """Returns, for every target interval, the time the spans overlap it.

    Args:
        spans: Disjoint ``(start, end)`` intervals.
        target: ``[N, 2]`` array of sorted, non-overlapping intervals.

    Returns:
        An array of N overlap durations.
    """
    amounts = np.zeros(len(target), dtype=np.longdouble)
    for lo, hi in spans:
        first = np.searchsorted(target[:, 1], lo, side="right")
        last = np.searchsorted(target[:, 0], hi, side="left")
        amounts[first:last] += np.maximum(
            0,
            np.minimum(hi, target[first:last, 1])
            - np.maximum(lo, target[first:last, 0]),
        )
    return amounts


def duration_metrics(
    intervals: np.ndarray, rle: Iterable[Iterable[int]]
) -> dict[str, float | None]:
    """Measures how much of a timeline a mask flags, by duration.

    Args:
        intervals: ``[N, 2]`` array of sample intervals in nanoseconds.
        rle: Closed ``[first, last]`` runs of flagged sample indices.

    Returns:
        ``duration_s``, ``invalid_duration_s``, ``invalid_ratio`` (None for a
        zero total duration) and ``longest_invalid_duration_s``.
    """
    flags = np.zeros(len(intervals), dtype=bool)
    for lo, hi in rle:
        flags[lo : hi + 1] = True
    total = sum(hi - lo for lo, hi in union_intervals(intervals))
    defects = union_intervals(intervals[flags])
    invalid = sum(hi - lo for lo, hi in defects)
    return {
        "duration_s": float(total / 1e9),
        "invalid_duration_s": float(invalid / 1e9),
        "invalid_ratio": float(invalid / total) if total else None,
        "longest_invalid_duration_s": float(
            max((hi - lo for lo, hi in defects), default=0) / 1e9
        ),
    }
