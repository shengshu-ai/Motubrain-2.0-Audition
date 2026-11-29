# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers for the CFG run-scope preflight operators.

Contains the format tuple the operators declare, the accessor for the run
information, and builders for the findings and the two report shapes the
operators emit: a passing report and an unmet-precondition report.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.quality import registry

# Run-scope operators do not depend on the conversion stage, so they declare
# every known input format. The framework does not gate run-scope operators
# by format; the post-convert stage only requires "mbdf" to be listed.
RUN_SCOPE_FORMATS = ("mbdf", "mcap", "lerobot")


def require_run(
    ctx: protocols.EvaluationContext, operator_id: str
) -> protocols.RunInfo:
    """Returns the run information of the context.

    Args:
        ctx: Evaluation context of a run-scope operator.
        operator_id: Identifier of the calling operator, used in the message.

    Returns:
        The run information attached to the context.

    Raises:
        status.InfrastructureError: If the context carries no run
            information. This is a framework wiring problem, not a data
            defect.
    """
    run = getattr(ctx, "run", None)
    if run is None:
        raise status.InfrastructureError(
            f"{operator_id} is a run-scope operator but ctx.run is missing"
        )
    return run


def run_config(run: protocols.RunInfo) -> dict[str, Any]:
    """Returns the run configuration, or an empty dict when it is no dict."""
    return run.config if isinstance(run.config, dict) else {}


def finding(
    reason_code: str,
    summary: str,
    *,
    detail: str | None = None,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    suggestion: str = "",
) -> reporting.FailureDescription:
    """Builds the description of one configuration problem.

    Args:
        reason_code: Stable machine-readable code of the problem.
        summary: One-sentence statement of the problem.
        detail: Longer explanation; defaults to the summary.
        observed: Measured values that show the problem.
        thresholds: Limits the observed values were compared with.
        suggestion: Recommended corrective action.

    Returns:
        The failure description. When nothing was observed, it carries a
        note saying that a configuration defect has no per-frame
        quantification.
    """
    return reporting.FailureDescription(
        summary=summary,
        detail=detail or summary,
        reason_code=reason_code,
        observed=observed,
        thresholds=thresholds,
        quantification_note=None
        if observed
        else "configuration defect; no frame-level quantification",
        suggestion=suggestion,
    )


def precondition_report(
    operator_id: str,
    findings: list[reporting.FailureDescription],
    *,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> reporting.OperatorReport:
    """Builds the report for an unmet execution precondition.

    The report has execution status "error" with error kind "configuration"
    and carries no verdict. A run-level precondition failure makes the
    overall run incomplete; it must not be read as a data defect, and a
    configuration error does not count as a sample quality defect.

    Args:
        operator_id: Identifier of the reporting operator.
        findings: Problems found, at least one. The first one supplies the
            report-level reason code.
        observed: Report-level observed values.
        thresholds: Report-level thresholds.
        details: Report-level details.

    Returns:
        The error report listing every finding as a failure.
    """
    first = findings[0]
    summary = f"{operator_id} preconditions not met: {first.summary}" + (
        f" (+{len(findings) - 1} more)" if len(findings) > 1 else ""
    )
    return reporting.OperatorReport.make(
        execution_status="error",
        reason_code=first.reason_code,
        summary=summary,
        failures=findings,
        observed=observed,
        thresholds=thresholds,
        details=details,
        error={
            "type": first.reason_code,
            "kind": "configuration",
            "message": "; ".join(item.summary for item in findings),
        },
    )


def pass_report(
    summary: str,
    *,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> reporting.OperatorReport:
    """Builds a completed report with a pass verdict."""
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=summary,
        observed=observed,
        thresholds=thresholds,
        details=details,
    )


def installed_converter_formats() -> dict[str, list[str]]:
    """Returns the installed converter ids grouped by source format.

    Registry errors propagate unchanged, so a broken installation surfaces
    as an execution error of the calling operator.
    """
    converters: dict[str, list[str]] = {}
    for info in registry.discover_converters():
        converters.setdefault(info.source_format, []).append(info.converter_id)
    return converters


def is_int(value: Any) -> bool:
    """Returns whether the value is an integer other than a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)
