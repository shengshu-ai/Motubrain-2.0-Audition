# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Missing time evidence warns without hiding defects or execution errors."""

import pytest

from audition.dataview import DataAccessError
from audition.dataview import DataDescriptor
from audition.dataview import DataRef
from audition.quality.input_gate import access_report
from audition.quality.input_gate import exception_report


def test_missing_timeline_is_explicit_unverified_warning():
    ref = DataRef("timeline", "state")
    report = exception_report(
        DataAccessError(ref, "missing", "No timestamps supplied")
    )
    assert (report.execution_status, report.verdict, report.disposition) == (
        "completed",
        "warn",
        "warn",
    )
    assert report.reason_code == "EVIDENCE_INSUFFICIENT"
    assert report.evidence["verification_performed"] is False
    assert report.evidence["inputs"][0]["ref"]["name"] == "state"
    assert report.masks == [] and report.validate() == []


@pytest.mark.parametrize("availability", ["missing", "unbound", "unsupported"])
def test_missing_timeline_and_missing_signal_both_remain_unverified(
    availability,
):
    report = access_report(
        [
            DataDescriptor(DataRef("timeline", "state"), availability),
            DataDescriptor(DataRef("signal", "qpos"), "missing"),
        ]
    )
    assert (
        report.verdict == "warn"
        and report.reason_code == "MISSING_REQUIRED_ASSET"
    )
    assert report.evidence["verification_performed"] is False
    assert report.evidence["acceptance_status"] == "incomplete"
    assert len(report.evidence["inputs"]) == 2
    assert report.validate() == []


def test_missing_view_is_an_execution_error_not_absent_time_evidence():
    from audition.protocols import AssetRequirements
    from audition.quality.input_gate import check_inputs

    report = check_inputs(
        None, AssetRequirements(objects=(DataRef("timeline", "state"),))
    )
    assert report.execution_status == "error" and report.verdict is None


@pytest.mark.parametrize("availability", ["unbound", "unsupported"])
def test_unavailable_time_evidence_warns_with_access_reason(availability):
    report = access_report(
        [DataDescriptor(DataRef("timeline", "state"), availability)]
    )
    assert (report.execution_status, report.verdict) == ("completed", "warn")
    assert report.evidence["verification_performed"] is False
    assert report.evidence["inputs"][0]["availability"] == availability
    assert report.masks == [] and report.validate() == []


@pytest.mark.parametrize("availability", ["unreadable"])
def test_timeline_access_errors_remain_errors(availability):
    report = access_report(
        [DataDescriptor(DataRef("timeline", "state"), availability)]
    )
    assert report.execution_status == "error" and report.verdict is None
    assert report.validate() == []


def test_unavailable_time_does_not_hide_unreadable_signal():
    report = access_report(
        [
            DataDescriptor(DataRef("timeline", "state"), "unsupported"),
            DataDescriptor(DataRef("signal", "qpos"), "unreadable"),
        ]
    )
    assert report.execution_status == "error"
