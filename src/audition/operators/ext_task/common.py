# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers of the task and sample validity operators.

Contains metadata accessors, loaders for timelines, time bases and motion
signals, and builders for the reports these operators return. The module
depends only on the framework core and imports no other operator package.
"""

from collections.abc import Sequence
import json
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs

# Frame-axis fallback. Some MBDF exports keep no per-frame native timestamps;
# their signals and videos are already aligned to one common frame axis, so
# time can only be derived from the nominal frame rate.
FPS_SPEC = {
    "type": ["number", "null"],
    "exclusiveMinimum": 0,
    "default": None,
    "description": (
        "Nominal frame rate; when the configured timeline is missing, "
        "frame-axis time is derived as t_i = i / fps (for production MBDF "
        "without native timestamps); null = no fallback, missing timeline -> "
        "warn"
    ),
}
FRAME_AXIS_SOURCE = "frame_axis_fps"
FRAME_AXIS_NOTE = (
    "derived from the nominal frame rate (production MBDF keeps no native "
    "timestamps); not native time"
)

_NS_PER_SECOND = 1e9


def require_view(ctx: protocols.EvaluationContext) -> protocols.EpisodeView:
    """Returns the episode view of an evaluation context.

    Args:
        ctx: Evaluation context passed to the operator.

    Returns:
        The episode view.

    Raises:
        status.EvidenceInsufficientError: If the context carries no view.
    """
    if ctx.view is None:
        raise status.EvidenceInsufficientError(
            "MBDF view context missing",
            reason_code=status.EVIDENCE_INSUFFICIENT,
        )
    return ctx.view


def load_meta(view: protocols.EpisodeView) -> dict[str, Any]:
    """Returns the episode metadata, or an empty dict if it is no mapping."""
    meta = view.meta
    return meta if isinstance(meta, dict) else {}


def quality_context(meta: dict[str, Any]) -> dict[str, Any]:
    """Returns `meta["quality_context"]`, or an empty dict if it is absent."""
    context = meta.get("quality_context")
    return context if isinstance(context, dict) else {}


def task_context(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Returns `quality_context.task`, or None if it is no mapping."""
    task = quality_context(meta).get("task")
    return task if isinstance(task, dict) else None


def is_int(value: Any) -> bool:
    """Returns whether `value` is an integer and not a boolean."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def task_bounds_ns(task: dict[str, Any] | None) -> tuple[int, int] | None:
    """Returns the task start and end timestamps in nanoseconds.

    Args:
        task: The `quality_context.task` mapping, or None.

    Returns:
        `(start, end)`, or None when either bound is absent, not an integer
        or the start does not precede the end.
    """
    if not task:
        return None
    start = task.get("start_timestamp_ns")
    end = task.get("end_timestamp_ns")
    if is_int(start) and is_int(end) and int(start) < int(end):
        return int(start), int(end)
    return None


def try_load_json(view: protocols.EpisodeView, name: str) -> Any | None:
    """Loads an optional JSON file of the episode.

    Args:
        view: Episode view.
        name: File name relative to the episode root.

    Returns:
        The parsed content, or None if the file is absent.

    Raises:
        status.EvidenceInsufficientError: If the file exists but cannot be
            parsed, which leaves the evidence unusable.
    """
    try:
        return view.load_json(name)
    except status.InfrastructureError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise status.EvidenceInsufficientError(
            f"{name} cannot be parsed: {exc}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"file": name},
        ) from exc


def load_timeline(view: protocols.EpisodeView, timeline_id: str) -> np.ndarray:
    """Loads the timestamps of a timeline.

    Args:
        view: Episode view.
        timeline_id: Identifier of the timeline to load.

    Returns:
        Strictly increasing timestamps in nanoseconds as `int64[T]`.

    Raises:
        status.EvidenceInsufficientError: If the timeline is absent, cannot
            be parsed, holds non-integer values, is empty, is not
            one-dimensional or does not strictly increase. An absent
            timeline is recognisable by an `InfrastructureError` cause.
    """
    try:
        payload = view.load_timestamps(timeline_id)
    except status.InfrastructureError as exc:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} missing",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"timeline_id": timeline_id},
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} cannot be parsed: {exc}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"timeline_id": timeline_id},
        ) from exc
    raw = payload.get("timestamp_ns") if isinstance(payload, dict) else payload
    try:
        timestamps = np.asarray(raw, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} timestamps are not integers",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"timeline_id": timeline_id},
        ) from exc
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} is empty or has invalid dimensions",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={
                "timeline_id": timeline_id,
                "shape": list(timestamps.shape),
            },
        )
    if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} is not strictly increasing; cannot "
            "compute duration",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={
                "timeline_id": timeline_id,
                "n_non_increasing": int(np.sum(np.diff(timestamps) <= 0)),
            },
        )
    return timestamps


def timeline_requirements(
    timeline_id: str, fps: float | None
) -> tuple[str, ...]:
    """Returns the timelines an operator declares in its requirements.

    When `fps` is configured the operator can fall back to a frame axis, so
    the timeline is not declared. Declaring it would let the native-timeline
    gate of the chain report the operator as not applicable.

    Args:
        timeline_id: Identifier of the configured timeline.
        fps: Nominal frame rate from the plan, or None.

    Returns:
        `(timeline_id,)` without a frame rate, otherwise an empty tuple.
    """
    return () if fps is not None else (timeline_id,)


def load_time_base(
    view: protocols.EpisodeView,
    timeline_id: str,
    *,
    fps: float | None = None,
    signal: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Loads the time base of an episode, preferring the native timeline.

    The frame axis `t_i = round(i / fps * 1e9)` is used only when the
    timeline file is absent and `fps` is given. A timeline that exists but
    cannot be parsed or does not increase still raises, so a frame rate
    never hides a broken timeline. Without `fps` the function behaves like
    `load_timeline`.

    Args:
        view: Episode view.
        timeline_id: Identifier of the native timeline.
        fps: Nominal frame rate used for the fallback, or None to disable it.
        signal: Signal whose length sets the number of frames of the frame
            axis. None uses the frame count of the view.

    Returns:
        A pair of the timestamps in nanoseconds as `int64[T]` and a dict
        describing where the time came from (`time_source`, `timeline_id`
        and, for the fallback, `fps` and `time_note`).

    Raises:
        status.EvidenceInsufficientError: If the timeline is unusable and no
            fallback applies, or if the frame axis cannot be built because
            the frame count is unavailable or not positive.
    """
    try:
        return load_timeline(view, timeline_id), {
            "time_source": f"timeline:{timeline_id}",
            "timeline_id": timeline_id,
        }
    except status.EvidenceInsufficientError as exc:
        # Only an absent timeline file may fall back to the frame axis.
        timeline_absent = isinstance(exc.__cause__, status.InfrastructureError)
        if fps is None or not timeline_absent:
            raise
    try:
        n_frames = int(view.frame_count(signal))
    except (status.InfrastructureError, IndexError) as exc:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline_id} missing and the signal frame count is "
            "unavailable to derive a frame axis from fps",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"timeline_id": timeline_id, "signal": signal},
        ) from exc
    if n_frames <= 0:
        raise status.EvidenceInsufficientError(
            "signal is empty; cannot derive a frame axis from fps",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={
                "timeline_id": timeline_id,
                "signal": signal,
                "n_frames": n_frames,
            },
        )
    frame_indices = np.arange(n_frames, dtype=np.float64)
    timestamps = np.round(frame_indices * (_NS_PER_SECOND / float(fps))).astype(
        np.int64
    )
    return timestamps, {
        "time_source": FRAME_AXIS_SOURCE,
        "timeline_id": timeline_id,
        "fps": float(fps),
        "time_note": FRAME_AXIS_NOTE,
    }


def check_lengths(
    view: protocols.EpisodeView,
    signals: list[str],
    reference: int,
    tolerance_ratio: float,
) -> int:
    """Checks that independently recorded signals have compatible lengths.

    Streams recorded independently may differ slightly in length. Signals
    the view does not list are ignored here; `load_motion` reports them.

    Args:
        view: Episode view.
        signals: Names of the signals to compare.
        reference: Length of the reference axis.
        tolerance_ratio: Largest accepted length difference relative to
            `reference`.

    Returns:
        The common length, which is the shortest of the signal lengths and
        `reference`.

    Raises:
        status.EvidenceInsufficientError: If a signal length differs from
            `reference` by more than `tolerance_ratio`.
    """
    available = set(view.list_signals())
    lengths = {
        name: int(view.frame_count(name))
        for name in signals
        if name in available
    }
    if not lengths:
        return reference
    worst = max(abs(length - reference) for length in lengths.values()) / max(
        reference, 1
    )
    if worst > tolerance_ratio:
        raise status.EvidenceInsufficientError(
            f"selected signal length difference {worst:.2%} exceeds the "
            f"allowed ratio {tolerance_ratio:.0%}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={
                "lengths": lengths,
                "reference_length": reference,
                "max_length_mismatch_ratio": worst,
            },
            thresholds={"length_tolerance_ratio": tolerance_ratio},
            suggestion=(
                "Check that each capture stream is complete, or select "
                "signals on one timeline"
            ),
        )
    return min([reference, *lengths.values()])


def signal_timeline(
    view: protocols.EpisodeView, name: str
) -> np.ndarray | None:
    """Returns the timeline a signal is recorded on.

    The timeline is the one named by the `frame` field of the signal spec.

    Args:
        view: Episode view.
        name: Signal name.

    Returns:
        The timestamps in nanoseconds, or None when the spec names no
        timeline or the timeline is unusable.
    """
    timeline_id = getattr(view.signal_spec(name), "frame", None)
    if not timeline_id:
        return None
    try:
        return load_timeline(view, timeline_id)
    except status.EvidenceInsufficientError:
        return None


def load_motion(
    view: protocols.EpisodeView,
    signals: list[str],
    expected_len: int | None = None,
    truncate: bool = False,
) -> np.ndarray:
    """Loads signals and concatenates them along the feature axis.

    Args:
        view: Episode view.
        signals: Names of the signals to load.
        expected_len: Number of frames every signal must have, or None to
            require only that the signals agree with each other.
        truncate: Whether to cut every signal to `expected_len` first. The
            caller is expected to have checked the length tolerance with
            `check_lengths`.

    Returns:
        The concatenated signals as `float64[T, D]`.

    Raises:
        status.EvidenceInsufficientError: If a signal is absent, the lengths
            disagree or a value is not finite.
    """
    available = set(view.list_signals())
    missing = [name for name in signals if name not in available]
    if missing:
        raise status.EvidenceInsufficientError(
            f"selected signals missing: {missing}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"missing_signals": missing},
        )
    arrays = []
    for name in signals:
        values = np.asarray(view.load_signal(name).numpy(), dtype=np.float64)
        if values.ndim != 1:
            values = values.reshape(values.shape[0], -1)
        else:
            values = values[:, None]
        if truncate and expected_len is not None:
            values = values[:expected_len]
        arrays.append(values)
    lengths = {
        name: int(values.shape[0])
        for name, values in zip(signals, arrays, strict=True)
    }
    if len(set(lengths.values())) > 1 or (
        expected_len is not None
        and next(iter(lengths.values())) != expected_len
    ):
        raise status.EvidenceInsufficientError(
            "selected signals differ in length or do not match the timeline "
            "length",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"lengths": lengths, "timeline_length": expected_len},
            suggestion=(
                "Select signals on one timeline and set the matching "
                "timeline_id"
            ),
        )
    stacked = np.hstack(arrays)
    if not np.all(np.isfinite(stacked)):
        raise status.EvidenceInsufficientError(
            "selected signals contain NaN/Inf; cannot tell rest from motion",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"n_non_finite": int(np.sum(~np.isfinite(stacked)))},
        )
    return stacked


def static_transitions(stacked: np.ndarray, threshold: float) -> np.ndarray:
    """Flags the transitions between adjacent frames that show no motion.

    Args:
        stacked: Signal values as `float64[T, D]`.
        threshold: A transition is static when every dimension changes by
            less than this amount.

    Returns:
        A `bool[T - 1]` array, empty when there are fewer than two frames.
    """
    if stacked.shape[0] < 2:
        return np.zeros(0, dtype=bool)
    return np.all(np.abs(np.diff(stacked, axis=0)) < threshold, axis=1)


def audit_mask(
    mask_id: str, asset_id: str, timeline_id: str, flags: np.ndarray
) -> reporting.MaskEvidence:
    """Builds an audit mask over the full frame axis of a timeline.

    Args:
        mask_id: Identifier of the mask.
        asset_id: Identifier of the asset the mask refers to.
        timeline_id: Timeline whose frame axis the mask covers.
        flags: `bool[T]` array marking the flagged frames.

    Returns:
        A mask with usage `audit` that does not take part in the gate.
    """
    return reporting.MaskEvidence(
        mask_id=mask_id,
        asset_id=asset_id,
        domain="state_frame",
        timeline_id=timeline_id,
        time_base="frame_index",
        length=int(flags.shape[0]),
        usage="audit",
        denominator_ref=reporting.full_axis_denominator(timeline_id),
        rle=runs.bool_to_rle(flags),
        participates_in_gate=False,
    )


def not_applicable(
    summary: str, details: dict[str, Any] | None = None
) -> reporting.OperatorReport:
    """Builds a report saying the check does not apply to the episode."""
    return reporting.OperatorReport.make(
        execution_status="not_applicable",
        reason_code=status.NOT_APPLICABLE,
        summary=summary,
        details=details,
    )


def passed(
    summary: str,
    *,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    masks: Sequence[reporting.MaskEvidence] = (),
    details: dict[str, Any] | None = None,
) -> reporting.OperatorReport:
    """Builds a passing report."""
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=summary,
        observed=observed,
        thresholds=thresholds,
        masks=masks,
        details=details,
    )


def judged(
    verdict: str,
    reason_code: str,
    summary: str,
    *,
    detail: str = "",
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    impact: dict[str, Any] | None = None,
    masks: Sequence[reporting.MaskEvidence] = (),
    details: dict[str, Any] | None = None,
    suggestion: str = "",
) -> reporting.OperatorReport:
    """Builds a warn or fail report that can carry masks.

    An operator that has no mask to attach can raise a structured exception
    from `audition.status` instead.

    Args:
        verdict: Either `warn` or `fail`.
        reason_code: Reason code of the report and of its failure.
        summary: One-sentence description of the finding.
        detail: Longer description; defaults to `summary`.
        observed: Measured values.
        thresholds: Thresholds the values were compared with.
        impact: Extent of the finding, for example the affected ratio.
        masks: Masks attached to the report.
        details: Diagnostic details.
        suggestion: Suggested follow-up action.

    Returns:
        A completed report with one failure description. A warn verdict is
        dispositioned as `warn`, any other verdict as `quarantine`.
    """
    failure = reporting.FailureDescription(
        summary=summary,
        detail=detail or summary,
        reason_code=reason_code,
        observed=observed,
        thresholds=thresholds,
        impact=impact,
        quantification_note=None
        if (observed or impact)
        else "no quantifiable data",
        suggestion=suggestion,
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="warn" if verdict == "warn" else "quarantine",
        reason_code=reason_code,
        summary=summary,
        failures=[failure],
        observed=observed,
        thresholds=thresholds,
        masks=masks,
        details=details,
    )
