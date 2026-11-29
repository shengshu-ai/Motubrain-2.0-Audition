# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Missing evidence warns; corrupt or invalid data stays a defect or error."""

import pytest

from audition.dataview import DataDescriptor
from audition.dataview import DataRef
from audition.quality.input_gate import access_report


def _assert_unverified_warning(report):
    assert (report.execution_status, report.verdict, report.disposition) == (
        "completed",
        "warn",
        "warn",
    ), report.summary
    assert report.evidence.get("verification_performed") is False
    assert not any(
        m.usage == "defect" and m.participates_in_gate for m in report.masks
    )
    assert report.validate() == []


@pytest.mark.parametrize(
    "kind,name",
    [
        ("signal", "qpos"),
        ("camera", "head"),
        ("video", "head"),
        ("annotations", "instructions"),
        ("metadata", "episode"),
    ],
)
def test_absent_required_logical_object_warns(kind, name):
    report = access_report([DataDescriptor(DataRef(kind, name), "missing")])
    _assert_unverified_warning(report)
    assert report.evidence["inputs"][0]["availability"] == "missing"


@pytest.mark.parametrize(
    "time_availability", ["missing", "unbound", "unsupported"]
)
def test_absent_signal_and_unavailable_timeline_warn_together(
    time_availability,
):
    report = access_report(
        [
            DataDescriptor(DataRef("signal", "qpos"), "missing"),
            DataDescriptor(DataRef("timeline", "state"), time_availability),
        ]
    )
    _assert_unverified_warning(report)
    assert len(report.evidence["inputs"]) == 2


@pytest.mark.parametrize(
    "kind", ["signal", "camera", "video", "annotations", "metadata"]
)
def test_absent_object_does_not_hide_unreadable_object(kind):
    report = access_report(
        [
            DataDescriptor(DataRef("signal", "absent"), "missing"),
            DataDescriptor(DataRef(kind, "broken"), "unreadable"),
        ]
    )
    assert report.execution_status == "error"
    assert report.verdict is None
    assert report.validate() == []


def test_conversion_adapter_evidence_limit_is_not_data_corruption():
    from types import SimpleNamespace

    from audition.quality.runner import _conversion_report
    from audition.reporting import ConversionReport

    conv = ConversionReport(
        episode_id="ep",
        converter={},
        params={},
        execution_status="error",
        error={
            "type": "EvidenceInsufficientError",
            "kind": "evidence_insufficient",
            "reason_code": "UNSUPPORTED_SOURCE_BINDING",
            "message": "No supported numeric stream",
        },
    )
    report = _conversion_report(
        SimpleNamespace(
            conversion=SimpleNamespace(report=conv), circuit_broken=False
        )
    )
    _assert_unverified_warning(report)
