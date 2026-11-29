# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-006 (LeRobot variant): row counts and stacked shapes agree.

All columns of a LeRobot episode share one frame axis, so the consistency
of an episode comes down to three comparisons:

*   length: the number of rows of the episode against the `length` its
    metadata record declares, within `dimension_tolerance`. The record is
    a line of `meta/episodes.jsonl` in v2.x datasets and a row of
    `meta/episodes/chunk-*/file-*.parquet` in v3.0 datasets, where the
    rows of the episode are a slice of a shared Parquet file;
*   rows: the number of non-null rows of every column against the number
    of rows of the episode;
*   shape: the number of elements of every row of a list column is
    constant and equals the product of the shape declared in
    `info.features`.

The check runs before conversion.
"""

import math
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_lerobot import _common
from audition.operators.fmt_lerobot import reasons

_NON_TABULAR_DTYPES = ("video", "image")
_MAX_REPORTED_FRAMES = 20
_MISMATCH_KEYS = ("length_mismatches", "row_mismatches", "shape_mismatches")


class LerobotLengthShapeCheck(protocols.Operator):
    """Checks the length, row counts and row shapes of a LeRobot episode.

    The check fails with `FMT_SHAPE_LENGTH_MISMATCH` when the row count
    differs from the declared episode length by more than the tolerance,
    when a column has null rows, or when a list column has rows of unequal
    or undeclared size. An episode without a declared length is not
    compared and the report says so in a note. Otherwise the check passes.

    Plan parameters (see `params_spec`):
        dimension_tolerance: Accepted difference, in frames, between the
            row count and the declared episode length.
        check_tabular_row_counts: Whether to compare the non-null row count
            of every column with the row count of the episode.
        check_declared_shapes: Whether to compare the row size of list
            columns with the shape declared in `info.features`.
    """

    operator_id = "FMT-006"
    variant_id = "lerobot"
    version = "0.2.1"
    supported_formats = ("lerobot",)
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "dimension_tolerance": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "allowed difference between rows "
                    "and episodes.length (frames)",
                },
                "check_tabular_row_counts": {
                    "type": "boolean",
                    "default": True,
                    "description": "check non-null row counts match across "
                    "columns",
                },
                "check_declared_shapes": {
                    "type": "boolean",
                    "default": True,
                    "description": "check list-column element count = "
                    "features.shape",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check reads the source view only."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="LerobotView: parquet columns and meta (info / episodes)",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the episode rows with the metadata declarations.

        Args:
            ctx: Evaluation context holding the LeRobot source view.

        Returns:
            A passing report with the frame count and the checked columns.

        Raises:
            status.DataDefectError: If a length, row-count or shape
                mismatch is found. The reason code is
                `FMT_SHAPE_LENGTH_MISMATCH`.
            status.InfrastructureError: If the context has no LeRobot
                source view.
        """
        view = _common.lerobot_view(ctx, self.operator_id)
        tolerance = int(self.params.get("dimension_tolerance", 0) or 0)
        check_rows = bool(self.params.get("check_tabular_row_counts", True))
        check_shapes = bool(self.params.get("check_declared_shapes", True))
        thresholds = {
            "dimension_tolerance": tolerance,
            "check_tabular_row_counts": check_rows,
            "check_declared_shapes": check_shapes,
        }
        rows = view.num_rows()
        columns = view.columns()
        length_mismatches, notes = _length_mismatches(view, rows, tolerance)
        observed = {
            "frames": rows,
            "columns_checked": len(columns),
            "length_mismatches": length_mismatches,
            "row_mismatches": (
                _row_mismatches(view, columns, rows) if check_rows else []
            ),
            "shape_mismatches": _shape_mismatches(view, columns, check_shapes),
            "notes": notes,
        }
        found = {key: observed[key] for key in _MISMATCH_KEYS if observed[key]}
        if found:
            raise status.DataDefectError(
                "source length/row/shape mismatch within episode: "
                + ", ".join(
                    f"{key}={len(value)}" for key, value in found.items()
                ),
                reason_code=reasons.FMT_SHAPE_LENGTH_MISMATCH,
                observed=observed,
                thresholds=thresholds,
                suggestion="check whether export truncated or dropped "
                "frames; meta/episodes metadata and info.features must "
                "match actual parquet content",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"{len(columns)} columns share {rows} frames; row "
            "counts and shapes consistent",
            observed=observed,
            thresholds=thresholds,
        )


def _length_mismatches(
    view: Any, rows: int, tolerance: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compares the row count with the declared episode length.

    Args:
        view: LeRobot source view.
        rows: Number of rows of the episode.
        tolerance: Accepted difference in frames.

    Returns:
        The mismatches (at most one) and the notes explaining a comparison
        that could not be made.
    """
    record = view.episode_meta()
    declared = record.get("length") if isinstance(record, dict) else None
    if declared is None:
        return [], [
            "episodes metadata has no length record for this episode; "
            "declared length not checked"
        ]
    if abs(int(declared) - rows) <= tolerance:
        return [], []
    mismatch = {
        "axis": "frames",
        "lengths": {"parquet_rows": rows, "episodes.length": int(declared)},
    }
    return [mismatch], []


def _row_mismatches(
    view: Any, columns: list[str], rows: int
) -> list[dict[str, Any]]:
    """Returns the columns whose non-null row count differs from `rows`."""
    mismatches = []
    for column in columns:
        nulls = view.null_count(column)
        if nulls:
            mismatches.append(
                {"column": column, "rows": rows - nulls, "expected": rows}
            )
    return mismatches


def _shape_mismatches(
    view: Any, columns: list[str], check_declared: bool
) -> list[dict[str, Any]]:
    """Returns the list columns whose rows have an unexpected size.

    A column is reported when its rows differ in size, or, with
    `check_declared` set, when the common size differs from the product of
    the declared feature shape. Scalar columns and image or video features
    are skipped.

    Args:
        view: LeRobot source view.
        columns: Columns of the episode rows.
        check_declared: Whether to compare against the declared shape.

    Returns:
        One entry per offending column with the expected size, the sizes
        found and the first offending frames.
    """
    features = view.features()
    mismatches = []
    for column in columns:
        lengths = view.row_lengths(column)
        if lengths is None:
            continue
        feature = features.get(column)
        feature = feature if isinstance(feature, dict) else {}
        if feature.get("dtype") in _NON_TABULAR_DTYPES:
            continue
        sizes = sorted(set(lengths))
        shape = feature.get("shape")
        expected = None
        if check_declared and isinstance(shape, list) and shape:
            expected = math.prod(int(dimension) for dimension in shape)
        consistent = len(sizes) <= 1
        declared_size_met = (
            expected is None or not sizes or sizes[0] == expected
        )
        if consistent and declared_size_met:
            continue
        reference = expected
        if reference is None:
            reference = max(sizes, key=lengths.count)
        bad_frames = [
            frame for frame, size in enumerate(lengths) if size != reference
        ]
        mismatches.append(
            {
                "column": column,
                "expected": expected,
                "sizes": sizes,
                "bad_frames": bad_frames[:_MAX_REPORTED_FRAMES],
                "bad_count": len(bad_frames),
            }
        )
    return mismatches
