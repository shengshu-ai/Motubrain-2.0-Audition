# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the size, bound and union keywords of parameter schemas.

`minItems`, `maximum`, `exclusiveMinimum` and `minProperties` let
configuration errors be rejected when the plan is resolved.
"""

from typing import Any

import pytest

from audition import protocols

SPEC = {
    "type": "object",
    "properties": {
        "videos": {"type": "array", "items": {"type": "string"}, "minItems": 2},
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "timeout": {"type": "number", "exclusiveMinimum": 0},
        "components": {"type": "object", "minProperties": 1},
    },
}


@pytest.mark.parametrize(
    "params,needle",
    [
        ({"videos": ["a"]}, "below minItems"),
        ({"score": 1.5}, "above maximum"),
        ({"timeout": 0}, "must be >"),
        ({"components": {}}, "below minProperties"),
    ],
)
def test_bounds_rejected(params: dict[str, Any], needle: str) -> None:
    errors = protocols.validate_params_against_spec(params, SPEC)
    assert any(needle in error for error in errors), errors


def test_bounds_accepted() -> None:
    assert (
        protocols.validate_params_against_spec(
            {
                "videos": ["a", "b"],
                "score": 1.0,
                "timeout": 0.1,
                "components": {"x": {}},
            },
            SPEC,
        )
        == []
    )


NULLABLE_SPEC = {
    "type": "object",
    "properties": {
        "signals": {"type": ["array", "null"], "items": {"type": "string"}},
    },
}


def test_nullable_type_union_accepted() -> None:
    """A `type` list passes when any of its members matches.

    The list expresses a nullable or union type. Item validation still
    applies to an array value.
    """
    assert (
        protocols.validate_params_against_spec({"signals": None}, NULLABLE_SPEC)
        == []
    )
    assert (
        protocols.validate_params_against_spec(
            {"signals": ["a"]}, NULLABLE_SPEC
        )
        == []
    )


def test_nullable_type_union_rejected() -> None:
    assert any(
        "expected" in error
        for error in protocols.validate_params_against_spec(
            {"signals": "a"}, NULLABLE_SPEC
        )
    )
    assert any(
        "signals[0]" in error
        for error in protocols.validate_params_against_spec(
            {"signals": [1]}, NULLABLE_SPEC
        )
    )
