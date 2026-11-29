# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for gating an operator on its declared logical inputs."""

import types

import pytest

import audition
from audition import dataview
from audition import protocols
from audition import reporting
from audition.quality import chain
from audition.quality import plan
from audition.quality import registry
from audition.quality import runner
from tests.fixtures import demo_plugins


class ProbeView(audition.DataView):
    """View that reports one fixed availability for every object."""

    def __init__(self, availability: dataview.Availability) -> None:
        self.availability = availability

    def describe_data(self, ref: dataview.DataRef) -> dataview.DataDescriptor:
        return audition.DataDescriptor(
            ref, self.availability, reason="test input"
        )


class LogicalCheck(demo_plugins.DemoCheck):
    """Demo check that declares one logical input and records its calls."""

    called = False

    def requirements(self) -> protocols.AssetRequirements:
        return audition.AssetRequirements(
            objects=(audition.DataRef("signal", "position"),)
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        self.called = True
        return super().evaluate(ctx)


def _operator_info(operator_id: str) -> registry.OperatorInfo:
    """Returns registry metadata for an episode-scope MBDF operator."""
    return registry.OperatorInfo(
        entry_name=operator_id.lower(),
        package="audition",
        cls_path="x:C",
        operator_id=operator_id,
        variant_id="mbdf",
        version="0.1.0",
        supported_formats=("mbdf",),
        scope="episode",
        stage="post_convert",
        aggregates=False,
        cls=object,
    )


def run_check(
    view: dataview.DataView,
    operator: LogicalCheck | None = None,
    applicability: plan.Applicability | None = None,
) -> tuple[reporting.OperatorReport, LogicalCheck]:
    """Runs one check through its chain handler and returns the result."""
    operator = operator or LogicalCheck({})
    planned = plan.PlannedOperator(
        "check", "FLT-001", applicability=applicability
    )
    instance = chain.ResolvedInstance(
        planned, _operator_info("FLT-001"), operator
    )
    ctx = chain.ChainContext(
        plan_meta={"purpose": "training", "mode": "filter"},
        episode=types.SimpleNamespace(format="mbdf", _view=view),
        subject_id="ep",
    )
    results = chain.ResultRegistry()
    chain.OperatorHandler(
        ctx, instance, lambda report, _: report, results
    ).handle(ctx)
    return results.get("episode", "ep", "check"), operator


@pytest.mark.parametrize(
    "availability,status,verdict",
    [
        ("missing", "completed", "warn"),
        ("unbound", "completed", "warn"),
        ("unsupported", "completed", "warn"),
        ("unreadable", "error", None),
    ],
)
def test_object_requirement_blocks_execution(
    availability: dataview.Availability, status: str, verdict: str | None
) -> None:
    report, operator = run_check(ProbeView(availability))
    assert (report.execution_status, report.verdict) == (status, verdict)
    assert not operator.called
    if verdict == "warn":
        assert report.evidence["verification_performed"] is False
        assert report.evidence["acceptance_status"] == "incomplete"
    assert report.validate() == []


def test_present_object_can_execute() -> None:
    report, operator = run_check(ProbeView("present"))
    assert report.verdict == "pass" and operator.called


def test_explicit_purpose_exclusion_precedes_asset_gating() -> None:
    report, operator = run_check(
        ProbeView("missing"),
        applicability=plan.Applicability(purposes=("other",)),
    )
    assert report.execution_status == "not_applicable" and not operator.called


def test_conversion_data_defect_report_is_valid() -> None:
    report = reporting.ConversionReport(
        episode_id="ep",
        params={},
        converter={"converter_id": "test"},
        execution_status="error",
        error={
            "kind": "data_defect",
            "type": "MissingSignal",
            "message": "required signal missing",
        },
    )
    ctx = types.SimpleNamespace(
        conversion=types.SimpleNamespace(report=report), circuit_broken=False
    )
    actual = runner._conversion_report(ctx)
    assert actual.verdict == "fail"
    assert actual.validate() == []
    assert (
        actual.failures[0].observed["error"]["message"]
        == "required signal missing"
    )
