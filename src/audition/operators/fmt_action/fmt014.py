# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-014: action source values, indices and dimensions.

Every action key is validated: the source value has the shape `[T, D]` with
`T >= 1` and `D >= 1`, its last dimension equals `expected_dims`, and
`source_indices` stay in bounds (negative indices are supported). All keys
must have the same number of frames; a relative difference of at most
`length_tolerance_ratio` counts as equal, in which case the keys are aligned
at the head, truncated to the shortest one and the alignment is recorded in
`details.length_alignment`. The last dimensions must add up to
`expected_total_dim`. Any violation is reported as
``FMT_ACTION_DIMENSION_MISMATCH``.

When a mask named `<key><mask_suffix>` exists (0 marks padding), its shape
must equal that of the source value and the padded entries must equal
`padding_value`; otherwise ``FMT_ACTION_PADDING_NOT_DEFAULT`` is reported.
With `enforce_padding_default` disabled the padding finding is only recorded.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.mathutils import lengths as lengths_lib
from audition.operators.fmt_action import _common

FMT_ACTION_DIMENSION_MISMATCH = "FMT_ACTION_DIMENSION_MISMATCH"
FMT_ACTION_PADDING_NOT_DEFAULT = "FMT_ACTION_PADDING_NOT_DEFAULT"


class ActionSourceDimensionCheck(protocols.Operator):
    """Checks the shape, index and dimension contract of action sources.

    The check fails with ``FMT_ACTION_DIMENSION_MISMATCH`` when a source
    value is not `[T, D]`, a last dimension or the total dimension differs
    from the expectation, a source index is out of bounds, the frame counts
    of the keys differ by more than the tolerance, or a padding mask has
    another shape than its source value. It fails with
    ``FMT_ACTION_PADDING_NOT_DEFAULT`` when padded entries differ from the
    padding value and enforcement is on. A missing action key is reported as
    ``MISSING_REQUIRED_ASSET``, which the framework downgrades to an
    unverified warning. Otherwise the check passes.

    Plan parameters (see `params_spec`):
        action_keys: Action signal keys in the state container.
        expected_dims: Expected last dimension per key; keys that are not
            listed are not constrained.
        expected_total_dim: Expected sum of the last dimensions; 0 disables
            the check.
        source_indices: Channel index or list of indices per key that the
            conversion selects; each must address the last dimension.
        enforce_padding_default: Whether padded entries that differ from
            `padding_value` fail the check instead of only being recorded.
        mask_suffix: Suffix appended to an action key to name its padding
            mask.
        padding_value: Value that padded entries must hold.
        length_tolerance_ratio: Largest accepted relative difference between
            the frame counts of the keys.
    """

    operator_id = "FMT-014"
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["action_keys"],
            "properties": {
                "action_keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "default": ["action"],
                },
                "expected_dims": {"type": "object", "default": {}},
                "expected_total_dim": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                },
                "source_indices": {"type": "object", "default": {}},
                "enforce_padding_default": {"type": "boolean", "default": True},
                "mask_suffix": {"type": "string", "default": "_mask"},
                "padding_value": {"type": "number", "default": 0.0},
                "length_tolerance_ratio": dict(
                    lengths_lib.LENGTH_TOLERANCE_PARAM_SPEC
                ),
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the action signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple(self.params.get("action_keys", ()))
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Validates the action sources and their padding masks.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the dimensions, lengths and padding
            statistics of every key.

        Raises:
            status.DataDefectError: If an action key is missing, the
                dimension contract is violated, or padding is not default
                while enforcement is on.
        """
        params = self.params
        keys = list(params.get("action_keys", ["action"]))
        expected_dims = dict(params.get("expected_dims") or {})
        expected_total = params.get("expected_total_dim") or None
        source_indices = dict(params.get("source_indices") or {})
        enforce = bool(params.get("enforce_padding_default", True))
        suffix = params.get("mask_suffix", "_mask")
        pad_value = float(params.get("padding_value", 0.0))
        tolerance = float(
            params.get(
                "length_tolerance_ratio",
                lengths_lib.DEFAULT_LENGTH_TOLERANCE_RATIO,
            )
        )

        arrays = _common.load_required(ctx, keys, self.operator_id)
        problems, dims, lengths = _source_problems(
            keys, arrays, expected_dims, source_indices
        )
        common_length, ratio = lengths_lib.align_lengths(lengths, tolerance)
        if common_length is None:
            problems.append(
                {
                    "kind": "length_mismatch",
                    "lengths": lengths,
                    "ratio": ratio,
                    "tolerance": tolerance,
                }
            )
        length_alignment = None
        if common_length is not None and len(set(lengths.values())) > 1:
            length_alignment = lengths_lib.length_alignment_record(
                lengths, ratio, tolerance, common_length
            )
        total = sum(dims.values())
        if (
            expected_total is not None
            and not problems
            and total != int(expected_total)
        ):
            problems.append(
                {
                    "kind": "total_dim_mismatch",
                    "total_dim": total,
                    "expected": int(expected_total),
                }
            )
        _common.raise_problems(
            FMT_ACTION_DIMENSION_MISMATCH,
            "action source values/indices/dims violate the contract",
            problems,
            observed={"dims": dims, "lengths": lengths},
            suggestion="check the action config source/target dims against "
            "the conversion artifacts",
        )

        mask_problems, padding, pad_problems = _check_padding(
            ctx,
            keys,
            arrays,
            suffix,
            pad_value,
            common_length if length_alignment is not None else None,
        )
        _common.raise_problems(
            FMT_ACTION_DIMENSION_MISMATCH,
            "action mask shape inconsistent with source values",
            mask_problems,
            observed={"dims": dims},
        )
        if enforce:
            _common.raise_problems(
                FMT_ACTION_PADDING_NOT_DEFAULT,
                "padding channels contain non-default values",
                pad_problems,
                observed={"padding": padding},
                suggestion=f"padding positions should hold {pad_value}",
            )
        summary = (
            f"dims compliant for {len(keys)} action keys (total dims {total})"
        )
        if pad_problems:
            summary += (
                f"; {len(pad_problems)} keys have non-default padding "
                "(not enforced, recorded only)"
            )
        details: dict[str, Any] = {"padding_problems": pad_problems}
        if length_alignment is not None:
            details["length_alignment"] = length_alignment
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=summary,
            observed={
                "dims": dims,
                "total_dim": total,
                "lengths": lengths,
                "padding": padding,
            },
            thresholds={
                "expected_dims": expected_dims,
                "expected_total_dim": expected_total,
                "padding_value": pad_value,
            },
            details=details,
        )


def _source_problems(
    keys: list[str],
    arrays: dict[str, np.ndarray],
    expected_dims: dict[str, Any],
    source_indices: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    """Validates the shape, last dimension and indices of every key.

    Args:
        keys: Action keys in plan order.
        arrays: Source value of every key.
        expected_dims: Expected last dimension per key.
        source_indices: Channel index or list of indices per key.

    Returns:
        A `(problems, dims, lengths)` tuple. `dims` and `lengths` hold the
        last dimension and the frame count of the keys with a usable shape.
    """
    problems: list[dict[str, Any]] = []
    dims: dict[str, int] = {}
    lengths: dict[str, int] = {}
    for key in keys:
        values = arrays[key]
        if values.ndim < 2 or values.shape[0] < 1 or values.shape[-1] < 1:
            problems.append(
                {
                    "key": key,
                    "kind": "invalid_source_value",
                    "shape": _common.shape_of(values),
                    "expected": "[T, D], T>=1, D>=1",
                }
            )
            continue
        dim = int(values.shape[-1])
        dims[key] = dim
        lengths[key] = int(values.shape[0])
        expected = expected_dims.get(key)
        if expected is not None and int(expected) != dim:
            problems.append(
                {
                    "key": key,
                    "kind": "dim_mismatch",
                    "dim": dim,
                    "expected": int(expected),
                }
            )
        out_of_bounds = _out_of_bounds_indices(source_indices.get(key), dim)
        if out_of_bounds:
            problems.append(
                {
                    "key": key,
                    "kind": "index_out_of_bounds",
                    "indices": out_of_bounds,
                    "dim": dim,
                }
            )
    return problems, dims, lengths


def _out_of_bounds_indices(indices: Any, dim: int) -> list[Any]:
    """Returns the indices that cannot address a dimension of size `dim`.

    An index is valid when it is an integer (not a bool) in `[-dim, dim)`.
    A scalar is treated as a one-element list and None as no indices.
    """
    if indices is None:
        return []
    index_list = indices if isinstance(indices, (list, tuple)) else [indices]
    return [
        index
        for index in index_list
        if not isinstance(index, int)
        or isinstance(index, bool)
        or not -dim <= index < dim
    ]


def _check_padding(
    ctx: protocols.EvaluationContext,
    keys: list[str],
    arrays: dict[str, np.ndarray],
    suffix: str,
    pad_value: float,
    truncate_to: int | None,
) -> tuple[
    list[dict[str, Any]], dict[str, dict[str, int]], list[dict[str, Any]]
]:
    """Compares the padded entries of every key with the padding value.

    Keys without a mask are skipped.

    Args:
        ctx: Evaluation context holding the episode view.
        keys: Action keys in plan order.
        arrays: Source value of every key.
        suffix: Suffix appended to a key to name its padding mask.
        pad_value: Value that padded entries must hold.
        truncate_to: Number of leading frames to inspect when the keys were
            aligned to a common length, or None to inspect all frames.

    Returns:
        A `(mask_problems, padding, pad_problems)` tuple: the masks whose
        shape differs from the source value, the padding statistics per key,
        and the keys whose padded entries are not default.
    """
    mask_problems: list[dict[str, Any]] = []
    padding: dict[str, dict[str, int]] = {}
    pad_problems: list[dict[str, Any]] = []
    for key in keys:
        mask = _common.try_load(ctx, f"{key}{suffix}")
        if mask is None:
            continue
        values = arrays[key]
        if mask.shape != values.shape:
            mask_problems.append(
                {
                    "key": key,
                    "kind": "mask_shape_mismatch",
                    "mask_shape": _common.shape_of(mask),
                    "shape": _common.shape_of(values),
                }
            )
            continue
        if truncate_to is not None:
            values, mask = values[:truncate_to], mask[:truncate_to]
        is_padding = np.asarray(mask) == 0
        non_default = is_padding & ~np.isclose(
            np.asarray(values, dtype=np.float64), pad_value, equal_nan=False
        )
        padding[key] = {
            "padding_values": int(is_padding.sum()),
            "non_default_values": int(non_default.sum()),
        }
        if non_default.any():
            channels = sorted(
                {
                    int(channel)
                    for channel in np.nonzero(
                        non_default.reshape(-1, values.shape[-1]).any(axis=0)
                    )[0]
                }
            )
            pad_problems.append(
                {
                    "key": key,
                    "kind": "padding_not_default",
                    "channels": channels,
                    "non_default_values": int(non_default.sum()),
                }
            )
    return mask_problems, padding, pad_problems
