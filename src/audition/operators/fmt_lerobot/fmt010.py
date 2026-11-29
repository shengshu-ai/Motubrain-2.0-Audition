# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-010 (LeRobot variant): the timestamp sequence is valid.

This check shares its operator id with the MBDF variant. It runs before
conversion and reads the `timestamp` column of the episode rows directly,
in seconds. The converter neither sorts nor deduplicates timestamps, so a
defect of the source shows up here. In both dataset generations the
column counts from the start of the episode, so a v3.0 episode read out of
a shared Parquet file is checked the same way as a v2.x episode.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_lerobot import _common
from audition.operators.fmt_lerobot import reasons

_MAX_REPORTED_COLUMNS = 50
_MAX_REPORTED_FRAMES = 20


class LerobotTimestampMonotonicityCheck(protocols.Operator):
    """Checks that the timestamps of a LeRobot episode increase.

    The verdict is decided in this order:

    *   fail with `FMT_TIMESTAMP_INPUT_MISSING` when the timestamp column
        is missing or cannot be read;
    *   fail with `FMT_TIMESTAMP_NON_MONOTONIC` when a timestamp is not
        finite or goes backwards, or, with `strictly_monotonic`, repeats;
    *   fail with `FMT_TIMESTAMP_INSUFFICIENT_POINTS` when there are fewer
        timestamps than `min_points_for_interpolation`;
    *   warn when `max_period_deviation` is set and the interval between
        two frames deviates from the nominal period by more than that
        fraction; a statistical anomaly is an audit lead, not a defect;
    *   pass otherwise.

    Plan parameters (see `params_spec`):
        timestamp_column: Name of the timestamp column.
        strictly_monotonic: Whether repeated timestamps are a defect.
        min_points_for_interpolation: Smallest accepted number of
            timestamps.
        max_period_deviation: Largest accepted deviation of a frame
            interval from `1 / fps`, relative to the period; None disables
            the comparison.
    """

    operator_id = "FMT-010"
    variant_id = "lerobot"
    version = "0.2.0"
    supported_formats = ("lerobot",)
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "timestamp_column": {"type": "string", "default": "timestamp"},
                "strictly_monotonic": {"type": "boolean", "default": True},
                "min_points_for_interpolation": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2,
                },
                # No `type` key, so that null (comparison disabled) is
                # accepted; a number must not be negative.
                "max_period_deviation": {
                    "minimum": 0,
                    "default": None,
                    "description": "maximum relative deviation of adjacent "
                    "intervals from 1/fps (e.g. 0.5); exceeded → warn",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the timestamp column the instance reads."""
        column = self.params.get("timestamp_column", "timestamp")
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            columns=(column,),
            note="LerobotView.read_timestamps",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the timestamp column of the episode.

        Args:
            ctx: Evaluation context holding the LeRobot source view.

        Returns:
            A passing report with the count and range of the timestamps.

        Raises:
            status.DataDefectError: If the column is missing or unusable,
                the timestamps are not monotonic or finite, or there are
                too few of them.
            status.EvidenceInsufficientError: If a frame interval deviates
                from the nominal period by more than the configured bound.
            status.InfrastructureError: If the context has no LeRobot
                source view.
        """
        view = _common.lerobot_view(ctx, self.operator_id)
        column = self.params.get("timestamp_column", "timestamp")
        strict = bool(self.params.get("strictly_monotonic", True))
        min_points = int(self.params.get("min_points_for_interpolation", 2))
        max_deviation = self.params.get("max_period_deviation")
        thresholds = {
            "timestamp_column": column,
            "strictly_monotonic": strict,
            "min_points_for_interpolation": min_points,
            "max_period_deviation": max_deviation,
        }
        stamps = _read_timestamps(view, column, thresholds)
        stats: dict[str, Any] = {
            "count": int(stamps.size),
            "first_s": float(stamps[0]) if stamps.size else None,
            "last_s": float(stamps[-1]) if stamps.size else None,
        }
        intervals = np.diff(stamps)
        _check_order(stamps, intervals, strict, stats, thresholds)
        if stamps.size < min_points:
            raise status.DataDefectError(
                f"too few timestamps to interpolate (<{min_points}): "
                f"{stamps.size}",
                reason_code=reasons.FMT_TIMESTAMP_INSUFFICIENT_POINTS,
                observed=stats,
                thresholds=thresholds,
                suggestion="drop this episode or re-collect it",
            )
        fps = view.fps() if hasattr(view, "fps") else None
        if fps and intervals.size:
            _check_period(intervals, fps, max_deviation, stats, thresholds)
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"timestamp column: {stamps.size} points, monotonic "
            "and valid",
            observed=stats,
            thresholds=thresholds,
        )


def _read_timestamps(
    view: Any, column: str, thresholds: dict[str, Any]
) -> np.ndarray:
    """Reads the timestamp column as seconds.

    Args:
        view: LeRobot source view.
        column: Name of the timestamp column.
        thresholds: Thresholds to record with a failure.

    Returns:
        A one-dimensional float array.

    Raises:
        status.DataDefectError: If the column does not exist, or holds null
            values or rows of unequal shape. The reason code is
            `FMT_TIMESTAMP_INPUT_MISSING`.
    """
    columns = view.columns()
    if column not in columns:
        raise status.DataDefectError(
            f"parquet lacks timestamp column {column}",
            reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
            observed={
                "column": column,
                "columns": sorted(columns)[:_MAX_REPORTED_COLUMNS],
            },
            thresholds=thresholds,
            suggestion="LeRobot requires a per-frame timestamp column; "
            "re-export",
        )
    try:
        return view.read_timestamps(column)
    except status.DataDefectError as exc:
        raise status.DataDefectError(
            f"timestamp column {column} unusable: {exc.message}",
            reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
            observed={"column": column},
            thresholds=thresholds,
            suggestion="fix null values in the timestamp column and re-export",
        ) from exc


def _check_order(
    stamps: np.ndarray,
    intervals: np.ndarray,
    strict: bool,
    stats: dict[str, Any],
    thresholds: dict[str, Any],
) -> None:
    """Fails when timestamps are not finite, go backwards or repeat.

    Args:
        stamps: Timestamps in seconds.
        intervals: Differences between consecutive timestamps.
        strict: Whether repeated timestamps are a defect.
        stats: Summary of the timestamps to record with a failure.
        thresholds: Thresholds to record with a failure.

    Raises:
        status.DataDefectError: If a defect is found. The reason code is
            `FMT_TIMESTAMP_NON_MONOTONIC`.
    """
    non_finite = np.flatnonzero(~np.isfinite(stamps))
    backward = np.flatnonzero(intervals < 0) + 1
    duplicate = np.flatnonzero(intervals == 0) + 1
    if not (non_finite.size or backward.size or (strict and duplicate.size)):
        return
    raise status.DataDefectError(
        f"timestamps non-monotonic/non-finite: {backward.size} backward, "
        f"{duplicate.size} duplicate, {non_finite.size} non-finite",
        reason_code=reasons.FMT_TIMESTAMP_NON_MONOTONIC,
        observed={
            "backward_count": int(backward.size),
            "backward_frames": backward[:_MAX_REPORTED_FRAMES].tolist(),
            "duplicate_count": int(duplicate.size),
            "duplicate_frames": duplicate[:_MAX_REPORTED_FRAMES].tolist(),
            "nonfinite_count": int(non_finite.size),
            "nonfinite_frames": non_finite[:_MAX_REPORTED_FRAMES].tolist(),
            **stats,
        },
        thresholds=thresholds,
        suggestion="check for capture clock rollback or duplicate stamping; "
        "converters must not silently sort or deduplicate",
    )


def _check_period(
    intervals: np.ndarray,
    fps: float,
    max_deviation: float | None,
    stats: dict[str, Any],
    thresholds: dict[str, Any],
) -> None:
    """Compares the frame intervals with the nominal frame period.

    The frame rate and the largest relative deviation are added to `stats`.

    Args:
        intervals: Differences between consecutive timestamps, in seconds.
        fps: Declared frame rate.
        max_deviation: Largest accepted relative deviation, or None to
            only record the deviation.
        stats: Summary of the timestamps; updated in place.
        thresholds: Thresholds to record with a warning.

    Raises:
        status.EvidenceInsufficientError: If an interval deviates by more
            than `max_deviation`.
    """
    period = 1.0 / fps
    deviation = np.abs(intervals - period) / period
    largest = float(deviation.max())
    stats.update({"fps": fps, "max_period_deviation": largest})
    if max_deviation is None or not largest > float(max_deviation):
        return
    deviating = np.flatnonzero(deviation > float(max_deviation)) + 1
    raise status.EvidenceInsufficientError(
        f"{deviating.size} frame intervals deviate from 1/fps by more "
        f"than {max_deviation} (audit lead, needs review)",
        observed={
            "deviating_frames": deviating[:_MAX_REPORTED_FRAMES].tolist(),
            "deviating_count": int(deviating.size),
            **stats,
        },
        thresholds=thresholds,
        suggestion="check for dropped frames or variable-frame-rate "
        "export; relax max_period_deviation if expected",
    )
