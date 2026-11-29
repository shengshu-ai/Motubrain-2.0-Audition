# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Timeline loading and report helpers shared by the timeline operators.

These helpers read episode timelines and their quality manifest.

Timestamps are converted to integer nanoseconds and keep the origin they
were recorded with. Epoch-domain nanoseconds (about 1.7e18) lie outside the
range in which float64 represents integers exactly, so a raw time axis stays
int64 throughout. Only differences, such as intervals and offsets, are
converted to float.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs
from audition.operators.ext_timeline import reasons

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
# Maximum number of positions listed in observed values.
MAX_LISTED = 20

_UNIT_TO_NS = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}
# A clock id containing one of these fragments names a time axis that was
# derived, resampled or synthesised during conversion. Such an axis is not
# evidence of native sampling.
_DERIVED_CLOCK_MARKERS = ("derived", "resampl", "synth", "interp", "uniform")


@dataclasses.dataclass
class Timeline:
    """One timeline of an episode.

    Attributes:
        timeline_id: Id of the timeline.
        timestamps_ns: Timestamps as int64 nanoseconds with their recorded
            origin.
        clock_id: Id of the clock that produced the timestamps, or None
            when undeclared.
        manifest_entry: Entry of the timeline in the quality manifest.
    """

    timeline_id: str
    timestamps_ns: np.ndarray
    clock_id: str | None
    manifest_entry: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def size(self) -> int:
        """Number of samples on the timeline."""
        return int(self.timestamps_ns.size)


@dataclasses.dataclass
class Violation:
    """A finding that turns into a failure description.

    Attributes:
        level: Severity, either `fail` or `warn`.
        reason_code: Stable machine-readable code.
        summary: One-sentence statement of the finding.
        detail: How the finding was established.
        observed: Measured values that support the finding.
        thresholds: Thresholds the measured values were compared with.
        impact: Quantified impact of the finding.
        suggestion: Recommended handling.
    """

    level: str
    reason_code: str
    summary: str
    detail: str
    observed: dict[str, Any] | None = None
    thresholds: dict[str, Any] | None = None
    impact: dict[str, Any] | None = None
    suggestion: str = ""

    def describe(self) -> reporting.FailureDescription:
        """Converts the violation into a failure description."""
        return reporting.FailureDescription(
            summary=self.summary,
            detail=self.detail,
            reason_code=self.reason_code,
            observed=self.observed,
            thresholds=self.thresholds,
            impact=self.impact,
            suggestion=self.suggestion,
            quantification_note=None
            if (self.observed or self.impact)
            else "no quantitative data",
        )


def load_manifest(view: protocols.EpisodeView) -> dict[str, Any]:
    """Loads the quality manifest of an episode.

    Args:
        view: Episode view to read from.

    Returns:
        The manifest, or an empty dict when the episode has none or the
        manifest is not an object.

    Raises:
        status.DataDefectError: If the manifest cannot be parsed. The
            reason code is ``EXT_TIMELINE_MALFORMED``.
        dataview.DataAccessError: If the manifest exists but cannot be
            read.
    """
    try:
        data = view.read_data(dataview.DataRef("metadata", "quality")).value
    except dataview.DataAccessError as exc:
        if exc.availability in ("missing", "unbound", "unsupported"):
            return {}
        raise
    except ValueError as exc:
        raise status.DataDefectError(
            f"quality_manifest.json cannot be parsed: {exc}",
            reason_code=reasons.EXT_TIMELINE_MALFORMED,
            observed={"file": "quality_manifest.json"},
        ) from exc
    return data if isinstance(data, dict) else {}


def _malformed(
    timeline_id: str, message: str, problem: str
) -> status.DataDefectError:
    """Builds the defect raised for a damaged timeline file."""
    return status.DataDefectError(
        f"timeline {timeline_id} {message}",
        reason_code=reasons.EXT_TIMELINE_MALFORMED,
        observed={"timeline": timeline_id, "problem": problem},
        suggestion=(
            "Check the timeline files written by the converter "
            "(timestamps/{id}.json)"
        ),
    )


def load_timeline(
    view: protocols.EpisodeView, timeline_id: str, manifest: dict[str, Any]
) -> Timeline:
    """Loads one timeline and converts its timestamps to nanoseconds.

    Clock semantics that the timeline file does not state are taken from
    the timeline's entry in the quality manifest.

    Args:
        view: Episode view to read from.
        timeline_id: Id of the timeline.
        manifest: Quality manifest of the episode.

    Returns:
        The timeline.

    Raises:
        status.DataDefectError: If the timeline is absent
            (``EXT_TIMELINE_MISSING``) or its content is damaged
            (``EXT_TIMELINE_MALFORMED``).
        dataview.DataAccessError: If the timeline exists but cannot be
            read.
    """
    try:
        payload = view.read_data(
            dataview.DataRef("timeline", timeline_id)
        ).value
    except dataview.DataAccessError as exc:
        if exc.availability != "missing":
            raise
        raise status.DataDefectError(
            f"timeline {timeline_id} missing (no such file in timestamps/)",
            reason_code=reasons.EXT_TIMELINE_MISSING,
            observed={"timeline": timeline_id},
            suggestion=(
                "Check whether the converter wrote this stream, or "
                "fix the timeline id in the parameters"
            ),
        ) from None
    except ValueError as exc:
        raise _malformed(
            timeline_id, f"JSON cannot be parsed: {exc}", "corrupt_json"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(
        payload.get("timestamp_ns"), list
    ):
        raise _malformed(timeline_id, "lacks a timestamp_ns list", "malformed")
    unit = payload.get("unit", "ns")
    if unit not in _UNIT_TO_NS:
        raise _malformed(
            timeline_id, f"unsupported time unit: {unit!r}", "bad_unit"
        )
    raw = payload["timestamp_ns"]
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in raw
    ):
        raise _malformed(
            timeline_id, "contains non-numeric timestamps", "non_numeric"
        )
    scale = _UNIT_TO_NS[unit]
    if all(isinstance(value, int) for value in raw):
        # Integer input never passes through float64, which cannot hold
        # epoch nanoseconds exactly.
        timestamps_ns = np.asarray(raw, dtype=np.int64) * np.int64(scale)
    else:
        values = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise _malformed(
                timeline_id, "contains non-finite timestamps", "non_finite"
            )
        timestamps_ns = np.rint(values * scale).astype(np.int64)
    entry = (manifest.get("timelines") or {}).get(timeline_id) or {}
    entry = entry if isinstance(entry, dict) else {}
    return Timeline(
        timeline_id=timeline_id,
        timestamps_ns=timestamps_ns,
        clock_id=payload.get("clock_id", entry.get("clock_id")),
        manifest_entry=entry,
    )


def require_samples(timeline: Timeline, minimum: int = 2) -> None:
    """Checks that a timeline has enough samples for statistics.

    Args:
        timeline: Timeline to check.
        minimum: Smallest acceptable number of samples.

    Raises:
        status.EvidenceInsufficientError: If the timeline is shorter. The
            reason code is ``EXT_TIMELINE_INSUFFICIENT_SAMPLES``.
    """
    if timeline.size < minimum:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline.timeline_id} has only {timeline.size} "
            f"samples, too few for statistics (minimum {minimum})",
            reason_code=reasons.EXT_TIMELINE_INSUFFICIENT_SAMPLES,
            observed={
                "timeline": timeline.timeline_id,
                "samples": timeline.size,
            },
            thresholds={"min_samples": minimum},
        )


def require_non_decreasing(timeline: Timeline) -> None:
    """Checks that the timestamps of a timeline never go backwards.

    Args:
        timeline: Timeline to check.

    Raises:
        status.EvidenceInsufficientError: If a timestamp is smaller than
            its predecessor. The reason code is
            ``EXT_TIMELINE_NON_MONOTONIC``.
    """
    backward = np.nonzero(np.diff(timeline.timestamps_ns) < 0)[0] + 1
    if backward.size:
        raise status.EvidenceInsufficientError(
            f"timeline {timeline.timeline_id} goes backwards at "
            f"{backward.size} position(s); cannot compute timing "
            "statistics",
            reason_code=reasons.EXT_TIMELINE_NON_MONOTONIC,
            observed={
                "timeline": timeline.timeline_id,
                "backward_positions": backward[:MAX_LISTED].tolist(),
                "backward_count": int(backward.size),
            },
            suggestion="Fix the backward timestamps reported by FMT-010 first",
        )


def is_derived_clock(timeline: Timeline) -> bool:
    """Returns whether a timeline was derived rather than natively sampled.

    A timeline is derived when its clock id carries a derivation marker or
    its manifest entry is flagged as resampled.
    """
    clock_id = (timeline.clock_id or "").lower()
    return any(marker in clock_id for marker in _DERIVED_CLOCK_MARKERS) or bool(
        timeline.manifest_entry.get("resampled")
    )


def _mask_domain(timeline_id: str) -> str:
    """Returns the mask domain of a timeline, by its naming convention."""
    return "video_frame" if timeline_id.startswith("video_") else "state_frame"


def frame_mask(
    mask_id: str, timeline_id: str, flags: np.ndarray, *, defect: bool = False
) -> reporting.MaskEvidence:
    """Wraps per-sample flags of a timeline as mask evidence.

    Args:
        mask_id: Id of the mask.
        timeline_id: Timeline the flags belong to.
        flags: Boolean array with one entry per sample.
        defect: Whether the mask marks defects that take part in gating.
            An audit mask is produced otherwise.

    Returns:
        The mask evidence, with the whole timeline as denominator.
    """
    return reporting.MaskEvidence(
        mask_id=mask_id,
        asset_id=f"timestamps/{timeline_id}.json",
        domain=_mask_domain(timeline_id),
        timeline_id=timeline_id,
        time_base="frame_index",
        length=int(flags.size),
        usage="defect" if defect else "audit",
        denominator_ref=reporting.full_axis_denominator(timeline_id),
        rle=runs.bool_to_rle(flags),
        participates_in_gate=defect,
    )


def finish(
    violations: list[Violation],
    *,
    pass_summary: str,
    observed: dict[str, Any],
    thresholds: dict[str, Any],
    masks: list[reporting.MaskEvidence],
) -> reporting.OperatorReport:
    """Builds the report of a timeline operator from its violations.

    Failures take precedence over warnings. The reason code and the summary
    of the report come from the first violation of the highest level.

    Args:
        violations: Findings in the order they were made.
        pass_summary: Summary used when there is no violation.
        observed: Observed values of the report.
        thresholds: Thresholds of the report.
        masks: Mask evidence of the report.

    Returns:
        A pass report without violations, a fail report when any violation
        fails, and a warn report otherwise.
    """
    failing = [item for item in violations if item.level == "fail"]
    warning = [item for item in violations if item.level == "warn"]
    if not failing and not warning:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=pass_summary,
            observed=observed,
            thresholds=thresholds,
            masks=masks,
        )
    top = (failing or warning)[0]
    ordered = failing + warning
    summary = (
        top.summary
        if len(ordered) == 1
        else f"{top.summary} (+{len(ordered) - 1} more)"
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="fail" if failing else "warn",
        disposition="reject" if failing else "warn",
        reason_code=top.reason_code,
        summary=summary,
        failures=[item.describe() for item in ordered],
        observed=observed,
        thresholds=thresholds,
        masks=masks,
    )
