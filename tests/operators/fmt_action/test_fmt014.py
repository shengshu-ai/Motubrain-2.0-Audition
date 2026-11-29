# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-014 (action source values, indices and dimensions)."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_action import fmt014
from audition.tools import testing

T = 8

ContextFactory = Callable[..., protocols.EvaluationContext]


def _run(ctx: protocols.EvaluationContext) -> reporting.OperatorReport:
    return fmt014.ActionSourceDimensionCheck(ctx.params).evaluate(ctx)


def _fail(
    ctx: protocols.EvaluationContext,
    code: str = "FMT_ACTION_DIMENSION_MISMATCH",
) -> status.DataDefectError:
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ctx)
    assert excinfo.value.reason_code == code
    return excinfo.value


def test_contract() -> None:
    operator = fmt014.ActionSourceDimensionCheck
    assert (operator.operator_id, operator.stage, operator.scope) == (
        "FMT-014",
        "post_convert",
        "episode",
    )
    testing.assert_valid_operator(operator, {"action_keys": ["a"]})
    assert operator({"action_keys": ["a"]}).requirements().signals == ("a",)


def test_pass(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(
        {
            "action_keys": ["arm", "grip"],
            "expected_dims": {"arm": 7, "grip": 1},
            "source_indices": {"arm": [0, 6, -1]},
            "expected_total_dim": 8,
        },
        tensors={"arm": np.ones((T, 7)), "grip": np.ones((T, 1))},
    )
    report = _run(ctx)
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    assert report.observed["dims"] == {"arm": 7, "grip": 1}
    assert report.observed["total_dim"] == 8
    assert report.validate() == []


def test_dim_mismatch(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["arm"], "expected_dims": {"arm": 9}},
            tensors={"arm": np.ones((T, 7))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "dim_mismatch"


def test_total_dim_mismatch(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["arm"], "expected_total_dim": 14},
            tensors={"arm": np.ones((T, 7))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "total_dim_mismatch"


def test_index_out_of_bounds(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["arm"], "source_indices": {"arm": [0, 7]}},
            tensors={"arm": np.ones((T, 7))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "index_out_of_bounds"


def test_length_mismatch(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["arm", "grip"]},
            tensors={"arm": np.ones((T, 7)), "grip": np.ones((T - 1, 1))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "length_mismatch"


@pytest.mark.parametrize(
    "values", [np.float64(1.0), np.ones((0, 7)), np.ones((T, 0))]
)
def test_degenerate_source_value(make_ctx: ContextFactory, values: Any) -> None:
    error = _fail(make_ctx({"action_keys": ["arm"]}, tensors={"arm": values}))
    assert error.observed["problems"][0]["kind"] == "invalid_source_value"


def test_missing_key(make_ctx: ContextFactory) -> None:
    _fail(make_ctx({"action_keys": ["nope"]}), "MISSING_REQUIRED_ASSET")


def test_padding_default(make_ctx: ContextFactory) -> None:
    values = np.ones((T, 4))
    mask = np.ones((T, 4))
    mask[:, 3] = 0
    tensors = {"arm": values, "arm_mask": mask}
    error = _fail(
        make_ctx({"action_keys": ["arm"]}, tensors=tensors),
        "FMT_ACTION_PADDING_NOT_DEFAULT",
    )
    assert error.observed["problems"][0]["channels"] == [3]
    # With enforcement off the finding is recorded but does not fail.
    report = _run(
        make_ctx(
            {"action_keys": ["arm"], "enforce_padding_default": False},
            tensors=tensors,
        )
    )
    assert report.verdict == "pass"
    assert report.observed["padding"]["arm"]["non_default_values"] == T
    # Padded entries that equal 0 pass.
    values[:, 3] = 0
    report = _run(
        make_ctx(
            {"action_keys": ["arm"]}, tensors={"arm": values, "arm_mask": mask}
        )
    )
    assert report.observed["padding"]["arm"] == {
        "padding_values": T,
        "non_default_values": 0,
    }


def test_mask_shape_mismatch(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["arm"]},
            tensors={"arm": np.ones((T, 4)), "arm_mask": np.ones((T, 3))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "mask_shape_mismatch"


def test_one_dim_and_bad_index_type(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx({"action_keys": ["arm"]}, tensors={"arm": np.ones(T)})
    )
    assert error.observed["problems"][0]["kind"] == "invalid_source_value"
    error = _fail(
        make_ctx(
            {"action_keys": ["arm"], "source_indices": {"arm": ["x", -8]}},
            tensors={"arm": np.ones((T, 7))},
        )
    )
    assert error.observed["problems"][0]["indices"] == ["x", -8]


def test_length_within_tolerance_passes(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(
        {"action_keys": ["left", "right"]},
        tensors={"left": np.ones((8071, 7)), "right": np.ones((8070, 7))},
    )
    report = _run(ctx)
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    alignment = report.details["length_alignment"]
    assert alignment["lengths"] == {"left": 8071, "right": 8070}
    assert alignment["truncated_to"] == 8070
    assert alignment["ratio"] == pytest.approx(1 / 8071)
    assert alignment["tolerance"] == 3e-4
    assert report.validate() == []


def test_length_exceeds_tolerance_fails(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["left", "right"]},
            tensors={"left": np.ones((1000, 7)), "right": np.ones((990, 7))},
        )
    )
    problem = error.observed["problems"][0]
    assert problem["kind"] == "length_mismatch"
    assert problem["ratio"] == pytest.approx(0.01)
    assert problem["tolerance"] == 3e-4


def test_length_zero_tolerance_strict(make_ctx: ContextFactory) -> None:
    error = _fail(
        make_ctx(
            {"action_keys": ["left", "right"], "length_tolerance_ratio": 0},
            tensors={"left": np.ones((8071, 7)), "right": np.ones((8070, 7))},
        )
    )
    assert error.observed["problems"][0]["kind"] == "length_mismatch"


def test_equal_lengths_no_alignment_record(make_ctx: ContextFactory) -> None:
    report = _run(
        make_ctx(
            {"action_keys": ["left", "right"]},
            tensors={"left": np.ones((T, 7)), "right": np.ones((T, 7))},
        )
    )
    assert "length_alignment" not in report.details
