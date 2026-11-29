# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the operator base classes and their validators."""

from typing import Any

import pytest

from audition import protocols
from audition import reporting


class GoodOp(protocols.Operator):
    operator_id = "FLT-001"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="passed",
        )


class NoIdOp(protocols.Operator):
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed", verdict="pass", summary="x"
        )


class BadScopeOp(GoodOp):
    operator_id = "X-1"
    scope = "galaxy"


SPEC = {
    "type": "object",
    "properties": {
        "cameras": {"type": "array", "items": {"type": "string"}},
        "min_fx": {"type": "number", "minimum": 0},
        "label": {"type": "string", "enum": ["a", "b"]},
    },
    "required": ["cameras"],
    "additionalProperties": False,
}


class TestValidateOperatorClass:
    def test_good(self) -> None:
        assert protocols.validate_operator_class(GoodOp) == []

    def test_missing_operator_id(self) -> None:
        errors = protocols.validate_operator_class(NoIdOp)
        assert any("operator_id" in error for error in errors)

    def test_bad_scope(self) -> None:
        errors = protocols.validate_operator_class(BadScopeOp)
        assert any("scope" in error for error in errors)

    def test_abstract_cannot_instantiate(self) -> None:
        with pytest.raises(TypeError):
            protocols.Operator()


class TestParamsSpec:
    def test_valid(self) -> None:
        assert (
            protocols.validate_params_against_spec(
                {"cameras": ["cam_high"], "min_fx": 1.0, "label": "a"}, SPEC
            )
            == []
        )

    def test_missing_required(self) -> None:
        errors = protocols.validate_params_against_spec({"min_fx": 1.0}, SPEC)
        assert any("cameras" in error for error in errors)

    def test_unknown_key_rejected(self) -> None:
        errors = protocols.validate_params_against_spec(
            {"cameras": [], "oops": 1}, SPEC
        )
        assert any("oops" in error for error in errors)

    def test_wrong_type(self) -> None:
        errors = protocols.validate_params_against_spec(
            {"cameras": "cam_high"}, SPEC
        )
        assert errors
        errors = protocols.validate_params_against_spec(
            {"cameras": [], "label": "c"}, SPEC
        )
        assert any("enum" in error or "label" in error for error in errors)

    def test_minimum(self) -> None:
        errors = protocols.validate_params_against_spec(
            {"cameras": [], "min_fx": -1.0}, SPEC
        )
        assert errors


class TestDatasetOperator:
    def test_evaluate_forbidden(self) -> None:
        class DatasetCheck(protocols.DatasetOperator):
            operator_id = "EXT-049"
            variant_id = "mbdf"
            version = "0"
            supported_formats = ("mbdf",)

            def map_episode(
                self, ctx: protocols.EvaluationContext
            ) -> dict[str, Any]:
                return {}

            def reduce(self, partial: dict[str, Any]) -> None:
                pass

            def finalize(self) -> reporting.OperatorReport:
                return reporting.OperatorReport.make(
                    execution_status="completed", verdict="pass", summary="ok"
                )

        with pytest.raises(RuntimeError):
            DatasetCheck({}).evaluate(protocols.EvaluationContext(params={}))
        assert protocols.validate_operator_class(DatasetCheck) == []
