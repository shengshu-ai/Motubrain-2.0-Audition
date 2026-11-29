# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers for the instruction check tests: payload builders and types.

Kept out of ``conftest.py`` because every test package has a module of that
name, so importing from one of them is ambiguous when all tests are collected
in a single run.
"""

from collections.abc import Callable
from typing import Any

from audition import protocols

# Signature of the `make_ctx` fixture: an operator class, an optional payload
# and plan parameters go in, the operator and its context come out.
MakeContext = Callable[
    ..., tuple[protocols.Operator, protocols.EvaluationContext]
]


def segment(
    text: str,
    start: Any = None,
    end: Any = None,
    count: Any = None,
) -> dict[str, Any]:
    """Builds one instruction segment, leaving out frame fields set to None.

    Args:
        text: Instruction text.
        start: Value of ``start_frame``. Any type is accepted so that tests
            can inject invalid values.
        end: Value of ``end_frame``.
        count: Value of ``frame_count``.

    Returns:
        The segment dict.
    """
    result = {"instruction": text}
    if start is not None:
        result["start_frame"] = start
    if end is not None:
        result["end_frame"] = end
    if count is not None:
        result["frame_count"] = count
    return result


def payload(*segments: Any) -> dict[str, list[Any]]:
    """Wraps the segments in a payload of the default instruction level."""
    return {"sub_instructions": list(segments)}
