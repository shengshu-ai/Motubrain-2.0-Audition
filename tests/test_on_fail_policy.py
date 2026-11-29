# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the ``on_fail: warn`` policy.

The advisory policy preserves the evidence of a failure and never silently
accepts an error.
"""

import copy
import json
import pathlib
import types
from typing import Any

import pytest

from audition import reporting
from audition import status
from audition.quality import chain
from audition.quality import mask_sidecar
from audition.quality import plan as plan_lib
from audition.quality import runner
from audition.tools import testing
from tests.fixtures import demo_plugins


def _plan(policy: Any = "fail", **kwargs: Any) -> plan_lib.InspectionPlan:
    kwargs.setdefault("required", policy != "warn")
    return plan_lib.InspectionPlan(
        "policy",
        "1",
        operators=[
            plan_lib.PlannedOperator(
                "check", "FLT-001", on_fail=policy, **kwargs
            )
        ],
    )


def _result(verdict: str = "fail") -> reporting.OperatorReport:
    report = reporting.OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="quarantine" if verdict == "fail" else "accept",
        reason_code="CAPTION_DEFECT",
        summary="annotation has defects",
        failures=[
            reporting.FailureDescription(
                summary="annotation missing",
                detail="second frame lacks an annotation",
                reason_code="CAPTION_DEFECT",
                observed={"missing": 1},
            )
        ],
        evidence={"source": "instruction.json"},
        details={"custom": "kept"},
        masks=[
            reporting.MaskEvidence(
                mask_id="caption",
                asset_id="instruction",
                domain="state_frame",
                timeline_id="state",
                time_base="frame",
                length=3,
                usage="defect",
                denominator_ref="instruction",
                rle=[[1, 1]],
                participates_in_gate=True,
            )
        ],
    )
    report.impact = {"affected_frames": 1}
    return report


def _run_handler(
    report: reporting.OperatorReport | None = None,
    *,
    policy: str = "warn",
    operator_id: str = "FLT-001",
    error: Exception | None = None,
    registry: chain.ResultRegistry | None = None,
    instance_id: str = "check",
    requires_pass: tuple[str, ...] = (),
) -> tuple[
    reporting.OperatorReport,
    chain.ResultRegistry,
    list[reporting.OperatorReport],
]:
    """Runs one operator handler and returns its result.

    Returns:
        The recorded report, the registry, and the reports as they were
        handed to the stamper.
    """

    class Check(demo_plugins.DemoCheck):
        def evaluate(self, ctx: Any) -> reporting.OperatorReport:
            if error:
                raise error
            return copy.deepcopy(report)

    ctx = chain.ChainContext(plan_meta={}, subject_id="ep")
    results = registry or chain.ResultRegistry()
    stamped = []
    instance = chain.ResolvedInstance(
        plan_lib.PlannedOperator(
            instance_id,
            operator_id,
            on_fail=policy,
            requires_pass=requires_pass,
            required=policy != "warn" or operator_id.startswith("SYS-"),
        ),
        None,
        Check({}),
    )

    def stamper(
        stamped_report: reporting.OperatorReport, _: chain.ChainContext
    ) -> reporting.OperatorReport:
        stamped.append(copy.deepcopy(stamped_report))
        return stamped_report

    chain.OperatorHandler(ctx, instance, stamper, results).handle(ctx)
    return results.get("episode", "ep", instance_id), results, stamped


def test_roundtrip_default_omits_key_warn_is_explicit(
    tmp_path: pathlib.Path,
) -> None:
    default = _plan().to_dict()
    assert "on_fail" not in default["operators"][0]
    assert plan_lib.InspectionPlan.from_dict(default).to_dict() == default
    advisory = _plan("warn")
    assert advisory.to_dict()["operators"][0]["on_fail"] == "warn"
    path = tmp_path / "plan.yaml"
    advisory.to_yaml(path)
    assert (
        plan_lib.InspectionPlan.from_yaml(path).to_dict() == advisory.to_dict()
    )


@pytest.mark.parametrize("bad", [None, "pass", "ignore", True, [], {}])
def test_invalid_policy_rejected(bad: Any) -> None:
    with pytest.raises(plan_lib.PlanStructureError, match="on_fail"):
        _plan(bad)
    plan = _plan()
    plan.operators[0].on_fail = bad
    with pytest.raises(plan_lib.PlanStructureError, match="on_fail"):
        plan.validate()


def test_fail_conversion_preserves_evidence_before_stamp_and_registry() -> None:
    original = _result()
    out, _, stamped = _run_handler(original)
    assert (out.execution_status, out.verdict, out.disposition) == (
        "completed",
        "warn",
        "warn",
    )
    assert stamped[0].verdict == "warn"
    assert out.reason_code == original.reason_code
    assert out.failures == original.failures
    assert out.evidence == original.evidence
    assert out.impact == original.impact
    assert out.details == {
        "custom": "kept",
        "on_fail": "warn",
        "original_verdict": "fail",
        "original_disposition": "quarantine",
    }
    assert out.masks[0].rle == [[1, 1]]
    assert out.masks[0].participates_in_gate is False
    assert reporting.merge_defect_masks(out.masks) == []
    assert original.masks[0].participates_in_gate is True
    assert out.validate() == []


@pytest.mark.parametrize("verdict", ["pass", "warn"])
def test_other_completed_verdict_kept_but_masks_are_advisory(
    verdict: str,
) -> None:
    out, _, _ = _run_handler(_result(verdict))
    assert out.verdict == verdict
    assert out.disposition == "accept"
    assert (
        out.masks[0].rle == [[1, 1]] and not out.masks[0].participates_in_gate
    )


@pytest.mark.parametrize(
    "execution_status", ["error", "skipped", "not_applicable"]
)
def test_noncompleted_unchanged(execution_status: str) -> None:
    report = reporting.OperatorReport(
        execution_status=execution_status,
        reason_code="TECHNICAL",
        summary="not run",
        error={"type": "IOError", "kind": "infrastructure", "message": "broken"}
        if execution_status == "error"
        else None,
    )
    out, _, _ = _run_handler(report)
    assert out.execution_status == execution_status and out.verdict is None
    assert out.error == report.error
    assert out.details is None


@pytest.mark.parametrize(
    "error", [RuntimeError("network"), ValueError("decode")]
)
def test_technical_exception_not_downgraded(error: Exception) -> None:
    out, _, _ = _run_handler(error=error)
    assert out.execution_status == "error" and out.verdict is None


def test_described_quality_exception_is_advisory() -> None:
    out, _, _ = _run_handler(
        error=status.DataDefectError(
            "annotation missing", observed={"missing": 1}
        )
    )
    assert out.execution_status == "completed" and out.verdict == "warn"


def test_invalid_report_is_error_before_policy() -> None:
    malformed = _result()
    malformed.failures = []
    out, _, _ = _run_handler(malformed)
    assert out.execution_status == "error"
    assert out.reason_code == "INVALID_OPERATOR_REPORT"


@pytest.mark.parametrize(
    "operator_id,policy", [("FLT-001", "fail"), ("SYS-INPUT", "warn")]
)
def test_default_and_framework_failure_never_downgraded(
    operator_id: str, policy: str
) -> None:
    out, _, _ = _run_handler(_result(), operator_id=operator_id, policy=policy)
    assert out.verdict == "fail" and out.disposition == "quarantine"
    assert out.masks[0].participates_in_gate


def test_requires_pass_still_blocks_warn() -> None:
    _, results, _ = _run_handler(_result())
    out, _, _ = _run_handler(
        _result("pass"),
        registry=results,
        instance_id="dependent",
        requires_pass=("check",),
    )
    assert out.execution_status == "skipped"
    assert out.evidence["prior_verdict"] == "warn"


@pytest.mark.parametrize(
    "first_policy,second_policy", [("fail", "warn"), ("warn", "fail")]
)
def test_resume_cannot_reuse_different_policy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    first_policy: str,
    second_policy: str,
) -> None:
    testing.install_fake_entry_points(
        monkeypatch,
        operators={"demo": ("tests.fixtures.demo_plugins", "DemoCheck")},
    )
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    first = runner.Runner(plan=_plan(first_policy, required=True)).run(
        str(root)
    )
    same = runner.Runner(plan=_plan(first_policy, required=True)).run(
        str(root), resume_from=first
    )
    assert same.episodes[0].operators[0].reused_from_run_id == first.run_id
    with pytest.raises(Exception, match="fingerprint mismatch"):
        runner.Runner(plan=_plan(second_policy, required=True)).run(
            str(root), resume_from=first
        )


@pytest.mark.parametrize("errors", [0, 1])
def test_dataset_scope_policy_never_hides_map_errors(errors: int) -> None:
    instance = chain.ResolvedInstance(
        _plan("warn").operators[0],
        None,
        types.SimpleNamespace(finalize=_result),
    )
    coverage = {
        "expected": 2,
        "completed": 2 - errors,
        "error": errors,
        "skipped": 0,
        "not_applicable": 0,
        "incomplete_inputs": [],
    }
    handler = chain.DatasetFinalizeHandler(
        accumulator=types.SimpleNamespace(coverage=lambda *args: coverage)
    )
    out = handler._finalize_one(
        chain.ChainContext(plan_meta={}, all_input_ids=["a", "b"]), instance
    )
    if errors:
        assert (
            out.execution_status == "error"
            and out.reason_code == status.DATASET_MAP_INCOMPLETE
        )
    else:
        assert out.execution_status == "completed" and out.verdict == "warn"
        assert not out.masks[0].participates_in_gate


def test_policy_is_idempotent() -> None:
    planned = _plan("warn").operators[0]
    once = chain.apply_failure_policy(_result(), planned)
    twice = chain.apply_failure_policy(once, planned)
    assert twice.to_json_dict() == once.to_json_dict()


@pytest.mark.parametrize("verdict", ["fail", "pass"])
def test_runner_events_and_sidecar_use_advisory_masks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    testing.install_fake_entry_points(
        monkeypatch,
        operators={"demo": ("tests.fixtures.demo_plugins", "DemoCheck")},
    )
    monkeypatch.setattr(
        demo_plugins.DemoCheck, "evaluate", lambda *args: _result(verdict)
    )
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    events = []
    report = runner.Runner(plan=_plan("warn"), on_event=events.append).run(
        str(root)
    )
    expected = "warn" if verdict == "fail" else "pass"
    assert report.summary["overall_status"] == "not_evaluated"
    assert [
        event["verdict"]
        for event in events
        if event["type"] == "operator_completed"
    ] == [expected]
    out = mask_sidecar.export_episode_sidecars(
        report.episodes[0], tmp_path / "sidecar"
    )
    assert out["quality_mask"] is None
    payload = json.loads(out["filter"].read_text())
    assert payload["decision"] == "incomplete" and payload["defect_masks"] == []
    assert report.episodes[0].operators[0].masks[0].rle == [[1, 1]]
