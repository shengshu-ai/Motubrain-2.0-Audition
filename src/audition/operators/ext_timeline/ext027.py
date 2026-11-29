# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-027: multi-stream time coverage and start offset.

The time range used as denominator is explicit: the `[first, last]`
timestamps of `reference_stream` when one is given, otherwise the union of
all streams, `[earliest first, latest last]`.

The common valid period is `[latest first, earliest last]` over the
streams, and the coverage ratio is the length of the common period divided
by the length of the denominator. For every stream the start offset (its
first timestamp minus the denominator start) and the tail gap (the
denominator end minus its last timestamp) are reported. Samples outside
the common period are recorded as an audit mask per stream.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_timeline import _common
from audition.operators.ext_timeline import reasons


def _optional_limit(**extra: Any) -> dict[str, Any]:
    """Returns the schema of a non-negative limit that defaults to null."""
    return {"type": ["number", "null"], "default": None, "minimum": 0, **extra}


@dataclasses.dataclass(frozen=True)
class _Periods:
    """Denominator range and common valid period, in nanoseconds.

    Attributes:
        kind: How the denominator was chosen: `union` or
            `reference:<stream>`.
        start_ns: Start of the denominator range.
        end_ns: End of the denominator range.
        common_start_ns: Latest first timestamp over the streams.
        common_end_ns: Earliest last timestamp over the streams.
    """

    kind: str
    start_ns: int
    end_ns: int
    common_start_ns: int
    common_end_ns: int

    def as_observed(self) -> dict[str, Any]:
        """Returns both periods in the form used by the observed values."""
        return {
            "denominator": {
                "kind": self.kind,
                "start_ns": self.start_ns,
                "end_ns": self.end_ns,
                "duration_ms": (self.end_ns - self.start_ns)
                / _common.NS_PER_MS,
            },
            "common": {
                "start_ns": self.common_start_ns,
                "end_ns": self.common_end_ns,
                "duration_ms": max(self.common_end_ns - self.common_start_ns, 0)
                / _common.NS_PER_MS,
            },
        }

    def coverage_ratio(self) -> float:
        """Returns the share of the denominator the common period covers.

        A denominator of zero length counts as fully covered.
        """
        if self.end_ns <= self.start_ns:
            return 1.0
        covered = min(self.common_end_ns, self.end_ns) - max(
            self.common_start_ns, self.start_ns
        )
        return max(covered, 0) / (self.end_ns - self.start_ns)


class MultiStreamCoverageCheck(protocols.Operator):
    """Checks how well several streams overlap in time.

    Verdict:
        pass: The streams share a common period and no declared limit is
            exceeded. Without declared limits the coverage, start offsets
            and tail gaps are only reported.
        fail: The coverage ratio is below `min_common_coverage_ratio`, or
            a stream exceeds `max_start_offset_ms` or `max_tail_gap_ms`.

    The check never warns by itself. Streams without any common period,
    meaning no time at which all of them have valid samples, raise a data
    defect, as does a missing or damaged timeline. An empty timeline or
    timestamps that go backwards raise an insufficient-evidence error.

    Plan parameters (see `params_spec`):
        streams: Ids of the timelines to compare; at least two.
        reference_stream: Stream whose range is the denominator; null uses
            the union of all streams.
        min_common_coverage_ratio: Smallest acceptable coverage ratio.
        max_start_offset_ms: Largest acceptable start offset of a stream.
        max_tail_gap_ms: Largest acceptable tail gap of a stream.
    """

    operator_id = "EXT-027"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("*",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "streams": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                },
                "reference_stream": {
                    "type": ["string", "null"],
                    "default": None,
                },
                "min_common_coverage_ratio": _optional_limit(maximum=1),
                "max_start_offset_ms": _optional_limit(),
                "max_tail_gap_ms": _optional_limit(),
            },
            "required": ["streams"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the timelines of the streams and of the reference."""
        timeline_ids = list(self.params.get("streams") or ())
        reference = self.params.get("reference_stream")
        if reference and reference not in timeline_ids:
            timeline_ids.append(reference)
        return protocols.AssetRequirements(
            objects=tuple(
                dataview.DataRef("timeline", timeline_id)
                for timeline_id in timeline_ids
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the common period, start offsets and tail gaps.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass or fail report as described in the class docstring.

        Raises:
            status.DataDefectError: If a timeline is missing or damaged, or
                the streams have no common period
                (``EXT_STREAM_NO_COMMON_COVERAGE``).
            status.EvidenceInsufficientError: If a timeline is empty or its
                timestamps go backwards.
        """
        streams = list(dict.fromkeys(self.params["streams"]))
        reference = self.params.get("reference_stream")
        min_coverage = self.params.get("min_common_coverage_ratio")
        max_start = self.params.get("max_start_offset_ms")
        max_tail = self.params.get("max_tail_gap_ms")
        timelines = _load_timelines(ctx.view, streams, reference)
        starts = {
            stream: int(timelines[stream].timestamps_ns[0])
            for stream in streams
        }
        ends = {
            stream: int(timelines[stream].timestamps_ns[-1])
            for stream in streams
        }
        periods = _resolve_periods(timelines, streams, reference, starts, ends)
        base = periods.as_observed()
        common_start, common_end = (
            periods.common_start_ns,
            periods.common_end_ns,
        )
        # Periods that merely touch in one instant do not overlap, unless
        # the denominator itself has zero length.
        touches_only = (
            common_end == common_start
            and len(streams) > 1
            and periods.end_ns > periods.start_ns
        )
        if common_end < common_start or touches_only:
            late_ms = (common_start - common_end) / _common.NS_PER_MS
            raise status.DataDefectError(
                f"{streams} have no common valid period (common start "
                f"is {late_ms:.1f} ms after common end)",
                reason_code=reasons.EXT_STREAM_NO_COMMON_COVERAGE,
                observed={**base, "starts_ns": starts, "ends_ns": ends},
                suggestion=(
                    "Check each stream's recording start/end and clock domain"
                ),
            )
        coverage = periods.coverage_ratio()

        per_stream: dict[str, dict[str, Any]] = {}
        masks: list[reporting.MaskEvidence] = []
        violations: list[_common.Violation] = []
        for stream in streams:
            timestamps = timelines[stream].timestamps_ns
            per_stream[stream] = {
                "start_ns": starts[stream],
                "end_ns": ends[stream],
                "start_offset_ms": max(starts[stream] - periods.start_ns, 0)
                / _common.NS_PER_MS,
                "tail_gap_ms": max(periods.end_ns - ends[stream], 0)
                / _common.NS_PER_MS,
                "samples": timelines[stream].size,
            }
            outside = (timestamps < common_start) | (timestamps > common_end)
            if outside.any():
                masks.append(
                    _common.frame_mask(
                        f"ext027_outside_common_{stream}", stream, outside
                    )
                )
            violations.extend(
                _limit_violations(
                    stream,
                    per_stream[stream],
                    periods.kind,
                    max_start,
                    max_tail,
                )
            )
        if min_coverage is not None and coverage < float(min_coverage):
            duration_ms = (
                periods.end_ns - periods.start_ns
            ) / _common.NS_PER_MS
            # Insufficient coverage concerns all streams, so it is listed
            # before the per-stream findings.
            violations.insert(
                0,
                _common.Violation(
                    level="fail",
                    reason_code=reasons.EXT_STREAM_COVERAGE_INSUFFICIENT,
                    summary=(
                        f"common valid period ratio {coverage:.2%} is below "
                        f"the required {float(min_coverage):.2%}"
                    ),
                    detail=(
                        f"denominator {periods.kind}, duration "
                        f"{duration_ms:.1f} ms"
                    ),
                    observed={**base, "coverage_ratio": coverage},
                    thresholds={"min_common_coverage_ratio": min_coverage},
                    suggestion=(
                        "Check each stream's start/end; usability also "
                        "depends on the task window and key-event "
                        "coverage"
                    ),
                ),
            )
        return _common.finish(
            violations,
            pass_summary=(
                f"{len(streams)} streams, common valid period ratio "
                f"{coverage:.2%}"
            ),
            observed={
                **base,
                "coverage_ratio": float(np.clip(coverage, 0, 1)),
                "streams": per_stream,
            },
            thresholds={
                "reference_stream": reference,
                "min_common_coverage_ratio": min_coverage,
                "max_start_offset_ms": max_start,
                "max_tail_gap_ms": max_tail,
            },
            masks=masks,
        )


def _load_timelines(
    view: protocols.EpisodeView, streams: list[str], reference: str | None
) -> dict[str, _common.Timeline]:
    """Loads the timelines of the streams and of the reference stream.

    Args:
        view: Episode view to read from.
        streams: Ids of the streams to compare.
        reference: Id of the reference stream, if any.

    Returns:
        Timeline id to timeline; every timeline has at least one sample and
        non-decreasing timestamps.

    Raises:
        status.DataDefectError: If a timeline is missing or damaged.
        status.EvidenceInsufficientError: If a timeline is empty or its
            timestamps go backwards.
    """
    manifest = _common.load_manifest(view)
    timeline_ids = list(streams)
    if reference and reference not in streams:
        timeline_ids.append(reference)
    timelines = {}
    for timeline_id in timeline_ids:
        timeline = _common.load_timeline(view, timeline_id, manifest)
        _common.require_samples(timeline, 1)
        _common.require_non_decreasing(timeline)
        timelines[timeline_id] = timeline
    return timelines


def _resolve_periods(
    timelines: dict[str, _common.Timeline],
    streams: list[str],
    reference: str | None,
    starts: dict[str, int],
    ends: dict[str, int],
) -> _Periods:
    """Determines the denominator range and the common valid period.

    Args:
        timelines: Loaded timelines, including the reference stream.
        streams: Ids of the streams to compare.
        reference: Id of the reference stream, if any.
        starts: Stream id to first timestamp.
        ends: Stream id to last timestamp.

    Returns:
        The denominator, taken from the reference stream when one is given
        and from the union of the streams otherwise, and the common period.
    """
    if reference:
        reference_ns = timelines[reference].timestamps_ns
        start_ns, end_ns = int(reference_ns[0]), int(reference_ns[-1])
        kind = f"reference:{reference}"
    else:
        start_ns, end_ns = min(starts.values()), max(ends.values())
        kind = "union"
    return _Periods(
        kind=kind,
        start_ns=start_ns,
        end_ns=end_ns,
        common_start_ns=max(starts.values()),
        common_end_ns=min(ends.values()),
    )


def _limit_violations(
    stream: str,
    measured: dict[str, Any],
    denominator_kind: str,
    max_start: Any,
    max_tail: Any,
) -> list[_common.Violation]:
    """Judges the start offset and the tail gap of one stream.

    Args:
        stream: Id of the stream.
        measured: Observed values of the stream.
        denominator_kind: How the denominator range was chosen.
        max_start: Largest acceptable start offset in ms, or None.
        max_tail: Largest acceptable tail gap in ms, or None.

    Returns:
        The start-offset violation, the tail-gap violation, both or
        neither, in that order.
    """
    start_offset_ms = measured["start_offset_ms"]
    tail_gap_ms = measured["tail_gap_ms"]
    violations = []
    if max_start is not None and start_offset_ms > float(max_start):
        violations.append(
            _common.Violation(
                level="fail",
                reason_code=reasons.EXT_STREAM_START_OFFSET_EXCEEDED,
                summary=(
                    f"{stream} start offset {start_offset_ms:.1f} ms "
                    f"exceeds the allowed {max_start} ms"
                ),
                detail=(
                    "computed relative to the denominator "
                    f"({denominator_kind}) start"
                ),
                observed={"stream": stream, **measured},
                thresholds={"max_start_offset_ms": max_start},
                suggestion="Check this stream's startup timing",
            )
        )
    if max_tail is not None and tail_gap_ms > float(max_tail):
        violations.append(
            _common.Violation(
                level="fail",
                reason_code=reasons.EXT_STREAM_TAIL_GAP_EXCEEDED,
                summary=(
                    f"{stream} tail gap {tail_gap_ms:.1f} ms "
                    f"exceeds the allowed {max_tail} ms"
                ),
                detail=(
                    "computed relative to the denominator "
                    f"({denominator_kind}) end"
                ),
                observed={"stream": stream, **measured},
                thresholds={"max_tail_gap_ms": max_tail},
                suggestion=(
                    "Check whether this stream stopped early or was truncated"
                ),
            )
        )
    return violations
