# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the status constants and the exception hierarchy."""

from audition import status


def test_data_defect_carries_description_fields() -> None:
    exc = status.DataDefectError(
        "state.pt lacks endpose_left",
        observed={"missing_signals": ["endpose_left"]},
        impact={"affected_frames": 1200},
        suggestion="re-export the episode",
    )
    assert exc.reason_code == "DATA_DEFECT"
    assert exc.observed == {"missing_signals": ["endpose_left"]}
    assert exc.impact == {"affected_frames": 1200}
    assert exc.suggestion == "re-export the episode"


def test_evidence_insufficient_default_reason_code() -> None:
    exc = status.EvidenceInsufficientError("too few timestamp samples")
    assert exc.reason_code == "EVIDENCE_INSUFFICIENT"


def test_exception_hierarchy() -> None:
    assert status.DescribedError is status._DescribedError
    assert issubclass(status.DataDefectError, status.DescribedError)
    assert issubclass(status.EvidenceInsufficientError, status.DescribedError)
    for cls in (
        status.DataDefectError,
        status.EvidenceInsufficientError,
        status.InfrastructureError,
    ):
        assert issubclass(cls, status.AuditionError)
    # InfrastructureError carries no description fields: an execution
    # failure is not a conclusion about the data.
    exc = status.InfrastructureError("decoder missing")
    assert not hasattr(exc, "impact")


def test_plan_resolution_error_carries_report() -> None:
    err = status.PlanResolutionError("check missing", report={"run_id": "qc-x"})
    assert err.report == {"run_id": "qc-x"}


def test_status_value_sets() -> None:
    assert status.EXECUTION_STATUSES == (
        "completed",
        "error",
        "skipped",
        "not_applicable",
    )
    assert status.VERDICTS == ("pass", "fail", "warn")
