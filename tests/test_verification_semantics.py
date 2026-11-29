# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""V2.10: execution, evidence coverage and acceptance are separate facts."""

from __future__ import annotations

import pytest

from audition import reporting as report_module
from audition.reporting import OperatorReport
from audition.reporting import build_counts
from audition.reporting import compute_overall_status
from audition.reporting import unverified_report


def test_required_unverified_warning_makes_overall_incomplete_without_sys003():
    report = unverified_report(
        "required timeline missing; content not verified"
    )
    assert report.execution_status == "completed"
    assert report.verdict == "warn"
    assert report.evidence["verification_performed"] is False
    assert compute_overall_status([report]) == "incomplete"


def test_unverified_execution_is_counted_apart_from_completed_verification():
    report = unverified_report(
        "required timeline missing; content not verified"
    )
    counts = build_counts([report])
    assert counts["completed"] == 0
    assert counts["executed"] == 1
    assert counts["unverified"] == 1
    assert counts["warn"] == 1
    assert counts["required_applicable"] == 1
    assert counts["required_completed"] == 0
    assert counts["completion_rate"] == 0


@pytest.mark.parametrize(
    "status,kind,expected",
    [
        ("skipped", None, "skipped"),
        ("error", "infrastructure", "error"),
        ("error", "configuration", "configuration_error"),
        ("not_applicable", None, "not_applicable"),
    ],
)
def test_execution_preconditions_have_distinct_verification_states(
    status, kind, expected
):
    report = OperatorReport.make(
        execution_status=status,
        reason_code="TEST_PRECONDITION",
        summary="record of preconditions or applicability",
        error={
            "type": "PreconditionError",
            "kind": kind,
            "message": "precondition not met",
        }
        if kind
        else None,
    )
    assert report_module.verification_status(report) == expected


def test_optional_unverified_check_does_not_block_verified_required_check():
    verified = OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary="required verification completed",
        evidence={"verification_performed": True, "coverage_complete": True},
    )
    optional = unverified_report("optional verification incomplete")
    optional.required = False
    assert compute_overall_status([verified, optional]) == "pass"
