# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Report and MBDF metadata helpers for the structure checks."""

import json
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status

# Returned by `lookup` when a level of the path does not exist. It lets
# callers tell an absent field from a field that is present but null.
MISSING = object()


def not_applicable(summary: str, **evidence: Any) -> reporting.OperatorReport:
    """Returns a not-applicable report carrying the given evidence."""
    return reporting.OperatorReport.make(
        execution_status="not_applicable",
        reason_code=status.NOT_APPLICABLE,
        summary=summary,
        evidence=evidence or None,
    )


def passed(summary: str, **report_fields: Any) -> reporting.OperatorReport:
    """Returns a passing report.

    Args:
        summary: Summary shown to the user.
        **report_fields: Further fields forwarded to
            `reporting.OperatorReport.make`, such as `observed`.

    Returns:
        A completed report with verdict ``pass`` and disposition ``accept``.
    """
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=summary,
        **report_fields,
    )


def mbdf_root(ctx: protocols.EvaluationContext) -> pathlib.Path:
    """Returns the root directory of the MBDF episode under evaluation.

    Raises:
        status.InfrastructureError: If the context has no MBDF view.
    """
    view = ctx.view
    if view is None:
        raise status.InfrastructureError(
            "post_convert operator requires an MBDF view, but ctx.view is None"
        )
    return pathlib.Path(view.uri)


def read_mbdf_json(
    ctx: protocols.EvaluationContext, name: str
) -> tuple[Any, str | None]:
    """Reads a JSON file below the MBDF episode root.

    ``meta.json`` is taken from the episode view, which caches it.

    Args:
        ctx: Evaluation context holding the MBDF view.
        name: File name relative to the episode root.

    Returns:
        A ``(content, problem)`` pair. `problem` is None on success,
        ``"missing"`` when the file does not exist and ``"corrupt: ..."``
        when it cannot be parsed. `content` is None whenever `problem` is
        set.
    """
    path = mbdf_root(ctx) / name
    if not path.is_file():
        return None, "missing"
    if name == "meta.json":
        try:
            return ctx.view.meta, None
        except (
            status.InfrastructureError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            return None, f"corrupt: {exc}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"corrupt: {exc}"


def lookup(document: Any, dotted_path: str) -> Any:
    """Returns the value at a dotted path inside a JSON document.

    Path parts index mappings by key and lists by decimal position.

    Args:
        document: Parsed JSON document.
        dotted_path: Path such as ``"source.uri"`` or ``"cameras.0.name"``.

    Returns:
        The value, or `MISSING` when any level of the path does not exist.
    """
    current = document
    for part in dotted_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif (
            isinstance(current, list)
            and part.isdigit()
            and int(part) < len(current)
        ):
            current = current[int(part)]
        else:
            return MISSING
    return current


def is_blank(value: Any) -> bool:
    """Returns whether a value counts as not provided.

    `MISSING`, None, whitespace-only strings and empty containers are blank.
    Numbers and booleans, including zero and False, are not.
    """
    if value is MISSING or value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple)):
        return len(value) == 0
    return False
