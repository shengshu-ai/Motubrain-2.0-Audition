# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-010: validity of timestamp sequences.

Detects timestamps that go backwards, repeated timestamps and timelines with
too few points for interpolation.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons


class TimestampMonotonicityCheck(protocols.Operator):
    """Checks that every timeline is monotonic and has enough points.

    Each timeline must be strictly increasing, or non-decreasing when
    duplicates are allowed, and hold a minimum number of points. The check
    is read-only and never repairs timestamps.

    The check is not applicable when the conversion output provides no
    timeline. A timeline that is absent, empty or unreadable is reported as
    ``FMT_TIMESTAMP_INPUT_MISSING``; the framework treats that code as
    missing evidence and downgrades it to an unverified warning, except when
    a read actually failed. The check fails with
    ``FMT_TIMESTAMP_NON_MONOTONIC`` when a timeline goes backwards or
    repeats a timestamp against the configuration, and with
    ``FMT_TIMESTAMP_INSUFFICIENT_POINTS`` when a timeline is too short.
    Otherwise the check passes.

    Plan parameters (see `params_spec`):
        strictly_monotonic: Whether repeated timestamps are violations.
        min_points_for_interpolation: Minimum number of points per timeline.
        timelines: Timeline ids to check. When empty, every timeline that the
            conversion output declares or contains is checked.
    """

    operator_id = "FMT-010"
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
                "strictly_monotonic": {"type": "boolean", "default": True},
                "min_points_for_interpolation": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2,
                },
                # Empty means every timeline that the conversion output
                # declares or contains.
                "timelines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the explicitly configured timelines."""
        return protocols.AssetRequirements(
            timelines=tuple(self.params.get("timelines", ()))
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the order and the number of points of every timeline.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the statistics of every timeline, or a
            not-applicable report when there is no timeline.

        Raises:
            status.DataDefectError: If a timeline cannot be loaded, is not
                monotonic or has too few points.
        """
        strict = bool(self.params.get("strictly_monotonic", True))
        min_points = int(self.params.get("min_points_for_interpolation", 2))
        explicit = list(self.params.get("timelines") or [])
        series = _load_series(ctx.view, explicit)
        if not series:
            return reporting.OperatorReport.make(
                execution_status="not_applicable",
                reason_code=status.NOT_APPLICABLE,
                summary=(
                    "conversion output provides no timelines (timestamps/); "
                    "nothing to check"
                ),
            )

        thresholds = {
            "strictly_monotonic": strict,
            "min_points_for_interpolation": min_points,
        }
        stats: dict[str, dict[str, Any]] = {}
        violations: dict[str, dict[str, Any]] = {}
        short: dict[str, int] = {}
        for timeline_id, stamps in series.items():
            stats[timeline_id] = {
                "count": int(stamps.size),
                "first_ns": int(stamps[0]) if stamps.size else None,
                "last_ns": int(stamps[-1]) if stamps.size else None,
            }
            found = _common.monotonic_violations(stamps, strict=strict)
            if found["backward_count"] or found["duplicate_count"]:
                violations[timeline_id] = found
            if stamps.size < min_points:
                short[timeline_id] = int(stamps.size)
        if violations:
            raise status.DataDefectError(
                f"non-monotonic timestamps: {sorted(violations)}",
                reason_code=reasons.FMT_TIMESTAMP_NON_MONOTONIC,
                observed={"violations": violations, "timelines": stats},
                thresholds=thresholds,
                suggestion=(
                    "check for capture clock rollback/duplicate stamps; "
                    "converters must not silently sort or deduplicate"
                ),
            )
        if short:
            raise status.DataDefectError(
                f"timelines have too few points to interpolate "
                f"(<{min_points}): {short}",
                reason_code=reasons.FMT_TIMESTAMP_INSUFFICIENT_POINTS,
                observed={"short_timelines": short, "timelines": stats},
                thresholds=thresholds,
                suggestion="drop the episode or recapture it",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"all {len(series)} timelines are monotonic and valid",
            observed={"timelines": stats},
            thresholds=thresholds,
        )


def _load_series(
    view: protocols.EpisodeView, explicit: list[str]
) -> dict[str, np.ndarray]:
    """Loads the timelines to check.

    Args:
        view: Episode view.
        explicit: Timeline ids named by the plan. When empty, every timeline
            that the conversion output declares or contains is loaded.

    Returns:
        The timestamps in nanoseconds by timeline id.

    Raises:
        status.DataDefectError: If an explicit timeline is absent or empty,
            a declared timeline has no file, or a timeline is corrupt. The
            reason code is ``FMT_TIMESTAMP_INPUT_MISSING``.
    """
    if explicit:
        return {
            timeline_id: _common.require_timeline(view, timeline_id)
            for timeline_id in explicit
        }
    series: dict[str, np.ndarray] = {}
    for timeline_id in _common.declared_timelines(view):
        try:
            series[timeline_id] = _common.load_timeline_ns(view, timeline_id)
        except _common.TimelineMissingError:
            raise status.DataDefectError(
                f"timeline {timeline_id} declared in the manifest has no file",
                reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
                observed={
                    "timeline": timeline_id,
                    "problem": "declared_but_missing",
                },
                suggestion="check the converter timeline output",
            ) from None
    return series
