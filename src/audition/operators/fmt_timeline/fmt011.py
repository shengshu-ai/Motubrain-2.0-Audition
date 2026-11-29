# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-011: common time range of several sources.

The overlap starts at the latest first timestamp of the streams and ends at
the earliest last timestamp. The check rejects an episode when the overlap is
empty or too short, or when the master stream has no frame inside it.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons


class MultiSourceCommonTimeRangeCheck(protocols.Operator):
    """Checks that the timelines of several streams overlap long enough.

    Only the first and last timestamps of each stream are compared; gaps
    inside the overlap are not examined.

    The check fails with ``FMT_TIMELINE_NO_OVERLAP`` when the streams share
    no time range, the shared range is shorter than the minimum, or the
    master stream has no frame inside it while that is required. It fails
    with ``FMT_TIMESTAMP_NON_MONOTONIC`` when a timeline is not strictly
    increasing. A timeline that is absent, empty or unreadable is reported as
    ``FMT_TIMESTAMP_INPUT_MISSING``; the framework treats that code as
    missing evidence and downgrades it to an unverified warning, except when
    a read actually failed. Otherwise the check passes.

    Plan parameters (see `params_spec`):
        master_stream: Timeline id of the master stream.
        streams: Timeline ids to compare with the master stream. When empty,
            every timeline that the conversion output declares or contains
            is used.
        min_overlap_duration_ms: Shortest accepted overlap in milliseconds.
        require_master_in_overlap: Whether the master stream must have at
            least one frame inside the overlap.
    """

    operator_id = "FMT-011"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "master_stream": {"type": "string"},
                # Empty means every declared timeline.
                "streams": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "min_overlap_duration_ms": {
                    "type": "number",
                    "minimum": 0,
                    "default": 100.0,
                },
                "require_master_in_overlap": {
                    "type": "boolean",
                    "default": True,
                },
            },
            "required": ["master_stream"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the timelines of the master and the configured streams."""
        master = self.params.get("master_stream", "")
        return protocols.AssetRequirements(
            timelines=tuple(
                dict.fromkeys([master, *self.params.get("streams", [])])
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the common time range of the streams.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the overlap and the range of every stream.

        Raises:
            status.DataDefectError: If a timeline cannot be loaded or is not
                strictly increasing, or the overlap is insufficient.
        """
        view = ctx.view
        master = self.params["master_stream"]
        min_overlap_ms = float(
            self.params.get("min_overlap_duration_ms", 100.0)
        )
        need_master = bool(self.params.get("require_master_in_overlap", True))
        configured = list(self.params.get("streams") or [])
        streams = configured or _common.declared_timelines(view)
        streams = list(dict.fromkeys([master, *streams]))
        series = {
            timeline_id: _common.require_timeline(view, timeline_id)
            for timeline_id in streams
        }
        for timeline_id, stamps in series.items():
            _common.require_strictly_increasing(timeline_id, stamps)
        observed = _measure_overlap(series, master)
        overlap_ms = observed["overlap_ms"]
        in_overlap = observed["master_frames_in_overlap"]
        thresholds = {
            "min_overlap_duration_ms": min_overlap_ms,
            "require_master_in_overlap": need_master,
        }
        problem = None
        if observed["overlap_end_ns"] <= observed["overlap_start_ns"]:
            problem = "multi-source timelines have no common overlap"
        elif overlap_ms < min_overlap_ms:
            problem = (
                f"common overlap {overlap_ms:.3f}ms below the minimum "
                f"{min_overlap_ms}ms"
            )
        elif need_master and in_overlap == 0:
            problem = (
                f"master stream {master} has no frames in the common overlap"
            )
        if problem:
            raise status.DataDefectError(
                problem,
                reason_code=reasons.FMT_TIMELINE_NO_OVERLAP,
                observed=observed,
                thresholds=thresholds,
                suggestion="check each stream's clock domain and start/end; "
                "do not shift origins to force an overlap",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"{len(series)} streams overlap for {overlap_ms:.1f}ms, "
                f"master stream has {in_overlap} frames"
            ),
            observed=observed,
            thresholds=thresholds,
        )


def _measure_overlap(
    series: dict[str, np.ndarray], master: str
) -> dict[str, Any]:
    """Measures the time range shared by all streams.

    Args:
        series: Non-empty, strictly increasing timestamps in nanoseconds by
            timeline id.
        master: Timeline id of the master stream.

    Returns:
        The observed values of the report: start, end and duration of the
        overlap, the number of master frames inside it and the time range of
        every stream. The duration is negative when the streams are disjoint.
    """
    overlap_start = max(int(stamps[0]) for stamps in series.values())
    overlap_end = min(int(stamps[-1]) for stamps in series.values())
    master_stamps = series[master]
    in_overlap = (
        int(
            np.count_nonzero(
                (master_stamps >= overlap_start)
                & (master_stamps <= overlap_end)
            )
        )
        if overlap_end >= overlap_start
        else 0
    )
    ranges = {
        timeline_id: {
            "start_ns": int(stamps[0]),
            "end_ns": int(stamps[-1]),
            "count": int(stamps.size),
        }
        for timeline_id, stamps in series.items()
    }
    return {
        "overlap_start_ns": overlap_start,
        "overlap_end_ns": overlap_end,
        "overlap_ms": (overlap_end - overlap_start) / _common.NS_PER_MS,
        "master_frames_in_overlap": in_overlap,
        "streams": ranges,
    }
