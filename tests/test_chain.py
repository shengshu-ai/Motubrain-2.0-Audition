# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the chain of responsibility that executes a plan."""

import pathlib
import types
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.quality import chain
from audition.quality import plan as plan_lib
from audition.quality import registry
from audition.quality import runner
from audition.tools import testing
from tests.fixtures import demo_plugins

_INAPPLICABLE_REASON = "dataset has no gripper signal"


def _resolved(
    instance_id: str = "a",
    operator_id: str = "FLT-001",
    planned_kwargs: dict[str, Any] | None = None,
    operator_cls: type[protocols.Operator] = demo_plugins.DemoCheck,
) -> chain.ResolvedInstance:
    planned = plan_lib.PlannedOperator(
        instance_id=instance_id,
        operator_id=operator_id,
        **(planned_kwargs or {}),
    )
    return chain.ResolvedInstance(
        planned=planned, info=None, operator=operator_cls({})
    )


def _keep(
    report: reporting.OperatorReport, _: chain.ChainContext
) -> reporting.OperatorReport:
    """Stamper that leaves the report unchanged."""
    return report


def _passing_report(summary: str = "x") -> reporting.OperatorReport:
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=summary,
    )


class ProbeHandler:
    """Chain node that records whether the context reached it."""

    def __init__(self) -> None:
        self.called = False

    def handle(self, ctx: chain.ChainContext) -> None:
        self.called = True


class TestResultRegistry:
    def test_duplicate_rejected(self) -> None:
        results = chain.ResultRegistry()
        report = _passing_report()
        results.record("episode", "e1", "a", report)
        with pytest.raises(
            chain.FrameworkError, match="duplicate result registration"
        ):
            results.record("episode", "e1", "a", report)


class TestDependencies:
    def test_missing_ref(self) -> None:
        with pytest.raises(chain.ChainValidationError, match="ghost"):
            chain.validate_chain_dependencies(
                [_resolved("a", planned_kwargs={"after": ("ghost",)})]
            )

    def test_cross_scope_rejected(self) -> None:
        first = _resolved("a")
        second = _resolved("b", "EXT-049")
        second.info = types.SimpleNamespace(scope="dataset")
        second.planned.after = ("a",)
        with pytest.raises(chain.ChainValidationError, match="scope"):
            chain.validate_chain_dependencies([first, second])


class TestOperatorHandlerFlow:
    def _ctx(self, subject_id: str = "e1") -> chain.ChainContext:
        return chain.ChainContext(
            plan_meta={"plan_id": "p", "version": "1", "purpose": "demo"},
            episode=None,
            subject_id=subject_id,
        )

    def _handle(
        self,
        instance: chain.ResolvedInstance,
        results: chain.ResultRegistry | None = None,
        ctx: chain.ChainContext | None = None,
    ) -> reporting.OperatorReport:
        """Runs one handler and returns the result it recorded."""
        results = results or chain.ResultRegistry()
        handler = chain.OperatorHandler(
            self._ctx(), instance, stamper=_keep, registry=results
        )
        handler.handle(ctx or self._ctx())
        return results.get("episode", "e1", instance.planned.instance_id)

    def test_pass_result_recorded_and_passed_on(self) -> None:
        results = chain.ResultRegistry()
        handler = chain.OperatorHandler(
            self._ctx(), _resolved("a"), stamper=_keep, registry=results
        )
        tail = ProbeHandler()
        handler._next = tail
        handler.handle(self._ctx())
        report = results.get("episode", "e1", "a")
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        # The chain is not cut off after a handler.
        assert tail.called

    def test_requirements_shared_between_skeleton_gate_and_evaluate(self):
        record = protocols.EpisodeRecord("e1", "e1", "/ep", "mbdf", "digest")
        record._skeleton = {"meta": None, "has_assets": True, "state_pt": False}
        ctx = self._ctx()
        ctx.episode = record
        instance = _resolved(operator_cls=_RecordingCheck)
        report = self._handle(instance, ctx=ctx)
        assert report.verdict == "pass"
        assert instance.operator.calls == ["requirements", "evaluate"]

    def test_data_defect_becomes_fail(self) -> None:
        class DefectOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise status.DataDefectError(
                    "state.pt lacks endpose_left",
                    observed={"missing_signals": ["endpose_left"]},
                    impact={"affected_frames": 100},
                )

        report = self._handle(_resolved("d", operator_cls=DefectOp))
        assert (report.execution_status, report.verdict) == (
            "completed",
            "fail",
        )
        assert report.reason_code == "DATA_DEFECT"
        assert report.failures[0].observed == {
            "missing_signals": ["endpose_left"]
        }
        assert report.validate() == []

    def test_evidence_insufficient_becomes_review(self) -> None:
        class ReviewOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise status.EvidenceInsufficientError(
                    "too few timestamp samples for a verdict"
                )

        report = self._handle(_resolved("r", operator_cls=ReviewOp))
        assert (report.execution_status, report.verdict) == (
            "completed",
            "warn",
        )
        assert report.reason_code == "EVIDENCE_INSUFFICIENT"

    def test_unexpected_exception_becomes_error(self) -> None:
        class CrashOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise ZeroDivisionError("boom")

        report = self._handle(_resolved("x", operator_cls=CrashOp))
        assert report.execution_status == "error"
        assert report.error["type"] == "ZeroDivisionError"

    def test_invalid_report_rejected_to_error(self) -> None:
        class BadReportOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                return reporting.OperatorReport.make(
                    execution_status="completed", summary="missing verdict"
                )

        report = self._handle(_resolved("b", operator_cls=BadReportOp))
        assert report.execution_status == "error"
        assert report.reason_code == "INVALID_OPERATOR_REPORT"
        assert report.details["rejected_report"]["summary"] == "missing verdict"

    def test_requires_pass_blocks(self) -> None:
        results = chain.ResultRegistry()
        # The dependency "a" has a failing result.
        results.record(
            "episode",
            "e1",
            "a",
            reporting.OperatorReport.make(
                execution_status="completed",
                verdict="fail",
                disposition="rework",
                reason_code="DATA_DEFECT",
                summary="prerequisite failed",
            ),
        )
        instance = _resolved("c", planned_kwargs={"requires_pass": ("a",)})
        report = self._handle(instance, results)
        assert (report.execution_status, report.reason_code) == (
            "skipped",
            "DEPENDENCY_NOT_PASSED",
        )
        # The evidence names the blocking instance and its outcome.
        assert report.evidence == {
            "blocked_by": "a",
            "prior_status": "completed",
            "prior_verdict": "fail",
        }

    def test_requires_pass_missing_result_blocks_with_evidence(self) -> None:
        # The dependency "a" has no recorded result at all.
        instance = _resolved("c", planned_kwargs={"requires_pass": ("a",)})
        report = self._handle(instance)
        assert report.execution_status == "skipped"
        assert report.evidence == {
            "blocked_by": "a",
            "prior_status": None,
            "prior_verdict": None,
        }

    def test_sampling_not_selected(self) -> None:
        instance = _resolved(
            "s",
            planned_kwargs={
                "sampling": plan_lib.SamplingSpec(strategy="count", count=0)
            },
        )
        ctx = self._ctx()
        ctx.all_input_ids = ["e1", "e2"]
        report = self._handle(instance, ctx=ctx)
        assert report.execution_status == "skipped"
        assert report.selection == "not_selected"
        assert report.reason_code == "NOT_SELECTED_FOR_SAMPLING"

    def test_sampling_selected_runs(self) -> None:
        instance = _resolved(
            "s2",
            planned_kwargs={
                "sampling": plan_lib.SamplingSpec(strategy="count", count=5)
            },
        )
        ctx = self._ctx()
        ctx.all_input_ids = ["e1", "e2"]
        report = self._handle(instance, ctx=ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"


def _info(
    operator_id: str = "FLT-001",
    stage: str = "post_convert",
    aggregates: bool = False,
    formats: tuple[str, ...] = ("mbdf",),
    scope: str = "episode",
) -> registry.OperatorInfo:
    return registry.OperatorInfo(
        entry_name=operator_id.lower(),
        package="audition-op-x",
        cls_path="x:C",
        operator_id=operator_id,
        variant_id="mbdf",
        version="0.1.0",
        supported_formats=formats,
        scope=scope,
        stage=stage,
        aggregates=aggregates,
        cls=object,
    )


class _FatalSourceOp(demo_plugins.DemoCheck):
    """Pre-conversion source check that finds a fatal container defect."""

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        raise status.DataDefectError(
            "MCAP container corrupted: bad magic",
            reason_code="CONTAINER_CORRUPTED",
            observed={"container": "episode_000.mcap"},
        )


class TestFailFastCircuitBreaker:
    """A fatal ``pre_convert`` defect trips the circuit breaker.

    The expensive conversion is skipped, ``post_convert`` operators are
    blocked and aggregate operators still run.
    """

    def _run_chain(
        self,
        pre_operator: protocols.Operator,
        post_operator: protocols.Operator,
        aggregate_operator: protocols.Operator,
    ) -> tuple[chain.ChainContext, chain.ResultRegistry, list[str]]:
        """Runs a chain of a source check, a conversion, a check and a summary.

        Returns:
            The handled context, the registry and the subjects the conversion
            provider was called for.
        """
        instances = [
            chain.ResolvedInstance(
                planned=plan_lib.PlannedOperator(
                    instance_id="src", operator_id="EXT-050"
                ),
                info=_info("EXT-050", stage="pre_convert", formats=("mcap",)),
                operator=pre_operator,
            ),
            chain.ResolvedInstance(
                planned=plan_lib.PlannedOperator(
                    instance_id="post", operator_id="FLT-001"
                ),
                info=_info("FLT-001"),
                operator=post_operator,
            ),
            chain.ResolvedInstance(
                planned=plan_lib.PlannedOperator(
                    instance_id="agg", operator_id="SYS-001"
                ),
                info=_info("SYS-001", aggregates=True),
                operator=aggregate_operator,
            ),
        ]
        calls: list[str] = []

        def provider(ctx: chain.ChainContext) -> None:
            calls.append(ctx.subject_id)

        results = chain.ResultRegistry()
        chain_ctx = chain.ChainContext(
            plan_meta={"plan_id": "p", "version": "1", "purpose": "demo"}
        )
        head = chain.ChainBuilder().build_episode_chain(
            instances,
            chain.ConversionHandler(provider),
            results,
            _keep,
            chain_ctx,
        )
        ctx = chain.ChainContext(
            plan_meta={"plan_id": "p", "version": "1", "purpose": "demo"},
            subject_id="e1",
        )
        head.handle(ctx)
        return ctx, results, calls

    def test_pre_convert_fail_breaks_circuit(self) -> None:
        ctx, results, calls = self._run_chain(
            _FatalSourceOp({}),
            demo_plugins.DemoCheck({}),
            demo_plugins.DemoCheck({}),
        )
        # A pre_convert data defect fails, is quarantined and trips the
        # breaker.
        source = results.get("episode", "e1", "src")
        assert (source.verdict, source.disposition) == ("fail", "quarantine")
        assert ctx.circuit_broken is True
        # The conversion is skipped: the provider is not called and a
        # blocked conversion report is stored for auditing.
        assert calls == []
        assert ctx.conversion is not None
        assert ctx.conversion.report.execution_status == "error"
        assert (
            ctx.conversion.report.error["type"]
            == status.PRE_CONVERT_DEFECT_BLOCKED
        )
        # Every post_convert operator is blocked.
        post = results.get("episode", "e1", "post")
        assert (post.execution_status, post.reason_code) == (
            "skipped",
            status.PRE_CONVERT_DEFECT_BLOCKED,
        )
        assert post.validate() == []
        # The aggregate operator still runs; it collects the failure and the
        # blocked results and marks the quarantine.
        aggregate = results.get("episode", "e1", "agg")
        assert aggregate.execution_status == "completed"
        assert aggregate.verdict == "pass"

    def test_pre_convert_review_does_not_break(self) -> None:
        class ReviewOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise status.EvidenceInsufficientError(
                    "too few timestamp samples for a verdict"
                )

        ctx, results, calls = self._run_chain(
            ReviewOp({}), demo_plugins.DemoCheck({}), demo_plugins.DemoCheck({})
        )
        assert ctx.circuit_broken is False
        # Insufficient evidence is not fatal, so the conversion runs.
        assert calls == ["e1"]
        post = results.get("episode", "e1", "post")
        assert post.execution_status == "completed" and post.verdict == "pass"

    def test_post_convert_fail_does_not_break(self) -> None:
        class DefectOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise status.DataDefectError(
                    "signal length differs from video frame count",
                    observed={"signal_frames": 100, "video_frames": 120},
                )

        ctx, results, calls = self._run_chain(
            demo_plugins.DemoCheck({}), DefectOp({}), demo_plugins.DemoCheck({})
        )
        assert ctx.circuit_broken is False
        assert calls == ["e1"]
        post = results.get("episode", "e1", "post")
        assert (post.verdict, post.disposition) == ("fail", "rework")
        # An independent check is not cut off by the failure.
        aggregate = results.get("episode", "e1", "agg")
        assert aggregate.execution_status == "completed"


class TestReadOnlyViolation:
    def _handle(
        self, instance: chain.ResolvedInstance
    ) -> reporting.OperatorReport:
        results = chain.ResultRegistry()
        ctx = chain.ChainContext(
            plan_meta={"plan_id": "p", "version": "1"}, subject_id="e1"
        )
        chain.OperatorHandler(
            ctx, instance, stamper=_keep, registry=results
        ).handle(ctx)
        return results.get("episode", "e1", instance.planned.instance_id)

    def test_inplace_write_reported_as_invalid_operator(self) -> None:
        class RogueOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                values = np.asarray([[1, 2], [3, 4]])
                values.setflags(write=False)
                # Writing in place to read-only data must be rejected.
                values[0, 0] = 9
                return _passing_report("should not be reached")

        report = self._handle(_resolved("rogue", operator_cls=RogueOp))
        assert (report.execution_status, report.reason_code) == (
            "error",
            status.INVALID_OPERATOR_IMPLEMENTATION,
        )
        assert "read-only" in report.summary

    def test_other_value_errors_stay_generic(self) -> None:
        class BadOp(demo_plugins.DemoCheck):
            def evaluate(
                self, ctx: protocols.EvaluationContext
            ) -> reporting.OperatorReport:
                raise ValueError("backend only supports read-only mode")

        report = self._handle(_resolved("bad", operator_cls=BadOp))
        # A ValueError that is not about read-only data is a generic error.
        assert report.reason_code == "ValueError"


class _RecordingCheck(demo_plugins.DemoCheck):
    """Operator that records every call made to it."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.calls: list[str] = []

    def requirements(self) -> protocols.AssetRequirements:
        self.calls.append("requirements")
        return super().requirements()

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        self.calls.append("evaluate")
        return super().evaluate(ctx)


class _RecordingDatasetCheck:
    """Dataset operator stand-in that records every call made to it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def requirements(self) -> protocols.AssetRequirements:
        self.calls.append("requirements")
        return protocols.AssetRequirements(view_required=False)

    def map_episode(self, ctx: protocols.EvaluationContext) -> dict[str, Any]:
        self.calls.append("map_episode")
        return {}

    def reduce(self, partial: dict[str, Any]) -> None:
        self.calls.append("reduce")

    def finalize(self) -> reporting.OperatorReport:
        self.calls.append("finalize")
        return _passing_report()


def _assert_declared_inapplicable(
    report: reporting.OperatorReport, instance_id: str
) -> None:
    assert (report.execution_status, report.reason_code) == (
        "not_applicable",
        status.NOT_APPLICABLE,
    )
    assert report.verdict is None
    assert (
        report.summary
        == f"{instance_id} not applicable: {_INAPPLICABLE_REASON}"
    )
    assert report.evidence == {
        "declared_by": "profile",
        "reason": _INAPPLICABLE_REASON,
    }
    assert report.validate() == []


class TestInapplicableEpisodeScope:
    """A profile can declare that a planned check does not apply."""

    def _instance(
        self,
        info: registry.OperatorInfo | None = None,
        **planned_kwargs: Any,
    ) -> chain.ResolvedInstance:
        instance = _resolved(
            "gripper",
            planned_kwargs={
                "inapplicable": _INAPPLICABLE_REASON,
                **planned_kwargs,
            },
            operator_cls=_RecordingCheck,
        )
        instance.info = info
        return instance

    def _handle(
        self,
        instance: chain.ResolvedInstance,
        ctx: chain.ChainContext | None = None,
    ) -> reporting.OperatorReport:
        results = chain.ResultRegistry()
        ctx = ctx or chain.ChainContext(plan_meta={}, subject_id="e1")
        handler = chain.OperatorHandler(ctx, instance, _keep, results)
        tail = ProbeHandler()
        handler._next = tail
        handler.handle(ctx)
        assert tail.called
        return results.get("episode", "e1", "gripper")

    def test_operator_is_not_run_and_result_is_not_applicable(self) -> None:
        instance = self._instance()
        report = self._handle(instance)
        _assert_declared_inapplicable(report, "gripper")
        assert instance.operator.calls == []

    def test_applicable_instance_still_runs(self) -> None:
        instance = _resolved("gripper", operator_cls=_RecordingCheck)
        results = chain.ResultRegistry()
        ctx = chain.ChainContext(plan_meta={}, subject_id="e1")
        chain.OperatorHandler(ctx, instance, _keep, results).handle(ctx)
        assert results.get("episode", "e1", "gripper").verdict == "pass"
        assert "evaluate" in instance.operator.calls

    def test_identity_is_stamped_like_any_other_result(self) -> None:
        stamped = []

        def stamper(
            report: reporting.OperatorReport, _: chain.ChainContext
        ) -> reporting.OperatorReport:
            stamped.append(report.instance_id)
            report.run_id = "run-1"
            return report

        instance = self._instance(
            info=_info("EXT-006"), required=True, params={"limit": 1}
        )
        instance.planned.operator_id = "EXT-006"
        results = chain.ResultRegistry()
        ctx = chain.ChainContext(plan_meta={}, subject_id="e1")
        chain.OperatorHandler(ctx, instance, stamper, results).handle(ctx)
        report = results.get("episode", "e1", "gripper")
        _assert_declared_inapplicable(report, "gripper")
        assert stamped == ["gripper"]
        assert report.run_id == "run-1"
        assert (report.instance_id, report.operator_id) == (
            "gripper",
            "EXT-006",
        )
        assert report.required is True
        assert report.operator_version == "0.1.0"
        assert (report.scope, report.qc_stage) == ("episode", "filter")
        assert report.resolved_params == {"limit": 1}

    def test_sampling_wins_over_inapplicable(self) -> None:
        instance = self._instance(
            sampling=plan_lib.SamplingSpec(strategy="count", count=0)
        )
        ctx = chain.ChainContext(
            plan_meta={}, subject_id="e1", all_input_ids=["e1", "e2"]
        )
        report = self._handle(instance, ctx)
        assert report.reason_code == status.NOT_SELECTED_FOR_SAMPLING
        assert report.selection == "not_selected"

    def test_inapplicable_wins_over_circuit_breaker(self) -> None:
        ctx = chain.ChainContext(
            plan_meta={}, subject_id="e1", circuit_broken=True
        )
        report = self._handle(self._instance(info=_info()), ctx)
        _assert_declared_inapplicable(report, "gripper")

    @pytest.mark.parametrize(
        "info,mode",
        [
            (_info(stage="pre_convert", formats=("mcap",)), "filter"),
            (_info(formats=("mcap",)), "full"),
            (_info(), "format"),
        ],
    )
    def test_inapplicable_wins_over_variant_checks(
        self, info: registry.OperatorInfo, mode: str
    ) -> None:
        ctx = chain.ChainContext(plan_meta={"mode": mode}, subject_id="e1")
        report = self._handle(self._instance(info=info), ctx)
        _assert_declared_inapplicable(report, "gripper")

    def test_inapplicable_wins_over_failed_dependency(self) -> None:
        instance = self._instance(requires_pass=("missing",))
        report = self._handle(instance)
        _assert_declared_inapplicable(report, "gripper")
        assert instance.operator.calls == []


class TestInapplicableDatasetScope:
    def _instance(
        self, instance_id: str, inapplicable: str | None
    ) -> chain.ResolvedInstance:
        return chain.ResolvedInstance(
            planned=plan_lib.PlannedOperator(
                instance_id=instance_id,
                operator_id="DEMO-DS-001",
                inapplicable=inapplicable,
            ),
            info=_info("DEMO-DS-001", scope="dataset", formats=("*",)),
            operator=_RecordingDatasetCheck(),
        )

    def test_inapplicable_instance_is_not_mapped(self) -> None:
        declared = self._instance("declared", _INAPPLICABLE_REASON)
        applicable = self._instance("applicable", None)
        envelopes = []
        handler = chain.DatasetMapHandler(
            instances=[declared, applicable], sink=envelopes.append
        )
        handler.handle(chain.ChainContext(plan_meta={}, subject_id="e1"))
        assert [envelope["instance_id"] for envelope in envelopes] == [
            "applicable"
        ]
        assert declared.operator.calls == []
        assert "map_episode" in applicable.operator.calls

    def test_inapplicable_instance_is_not_finalized(self) -> None:
        declared = self._instance("declared", _INAPPLICABLE_REASON)
        applicable = self._instance("applicable", None)
        instances = [declared, applicable]
        accumulator = chain.DatasetAccumulator(instances)
        results = chain.ResultRegistry()
        stamped = []

        def stamper(
            report: reporting.OperatorReport, _: chain.ChainContext
        ) -> reporting.OperatorReport:
            stamped.append(report.instance_id)
            return report

        episode_ctx = chain.ChainContext(plan_meta={}, subject_id="e1")
        chain.DatasetMapHandler(
            instances=instances, sink=accumulator.reduce
        ).handle(episode_ctx)
        dataset_ctx = chain.ChainContext(
            plan_meta={}, subject_id="dataset", all_input_ids=["e1"]
        )
        chain.ChainBuilder().build_dataset_chain(
            instances, accumulator, results, stamper
        ).handle(dataset_ctx)

        report = results.get("dataset", "dataset", "declared")
        _assert_declared_inapplicable(report, "declared")
        assert declared.operator.calls == []
        assert stamped == ["declared", "applicable"]
        assert (report.instance_id, report.operator_id) == (
            "declared",
            "DEMO-DS-001",
        )
        assert report.scope == "dataset"
        assert report.operator_version == "0.1.0"
        # No map was attempted, so there is no coverage to report.
        assert report.details is None

        other = results.get("dataset", "dataset", "applicable")
        assert (other.execution_status, other.verdict) == ("completed", "pass")
        assert "finalize" in applicable.operator.calls


class TestInapplicableInRun:
    def _run(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> reporting.RunReport:
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
                "broken": (
                    "tests.fixtures.demo_plugins",
                    "BrokenRequirementsCheck",
                ),
                "demods": (
                    "tests.fixtures.demo_plugins",
                    "DemoDatasetDupCheck",
                ),
            },
        )
        demo_plugins.DemoDatasetDupCheck.reduce_log.clear()
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[
                plan_lib.PlannedOperator(
                    instance_id="flt001", operator_id="FLT-001"
                ),
                # The operator would produce an error if it were consulted.
                plan_lib.PlannedOperator(
                    instance_id="gripper",
                    operator_id="DEMO-BROKEN-REQ",
                    required=True,
                    inapplicable=_INAPPLICABLE_REASON,
                ),
                # Mapping would fail for every input if it were attempted.
                plan_lib.PlannedOperator(
                    instance_id="duplicates",
                    operator_id="DEMO-DS-001",
                    required=True,
                    params={"raise_inputs": ["ep_000", "ep_001"]},
                    inapplicable=_INAPPLICABLE_REASON,
                ),
            ],
        )
        return runner.Runner(plan=plan).run(str(root))

    def test_required_inapplicable_instance_keeps_episode_complete(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = self._run(tmp_path, monkeypatch)
        assert len(report.episodes) == 2
        for episode in report.episodes:
            by_instance = {
                result.instance_id: result for result in episode.operators
            }
            assert set(by_instance) == {"flt001", "gripper"}
            assert by_instance["gripper"].required is True
            _assert_declared_inapplicable(by_instance["gripper"], "gripper")
            assert by_instance["flt001"].verdict == "pass"
            assert episode.summary["overall_status"] == "pass"

    def test_inapplicable_dataset_instance_is_reported_once(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = self._run(tmp_path, monkeypatch)
        assert [result.instance_id for result in report.dataset_checks] == [
            "duplicates"
        ]
        dataset_result = report.dataset_checks[0]
        _assert_declared_inapplicable(dataset_result, "duplicates")
        assert dataset_result.scope == "dataset"
        assert demo_plugins.DemoDatasetDupCheck.reduce_log == []
        assert report.run_status == "completed"
        assert report.summary["overall_status"] == "pass"


def test_operator_pre_step_crash_still_records_result(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash outside `evaluate` still produces an error result.

    The operator used here raises in `requirements`.
    """
    testing.install_fake_entry_points(
        monkeypatch,
        operators={
            "broken": ("tests.fixtures.demo_plugins", "BrokenRequirementsCheck")
        },
    )
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    plan = plan_lib.InspectionPlan(
        plan_id="p",
        version="1",
        operators=[
            plan_lib.PlannedOperator(
                instance_id="broken", operator_id="DEMO-BROKEN-REQ"
            )
        ],
    )
    report = runner.Runner(plan=plan).run(str(root))
    results = report.episodes[0].operators
    assert [result.instance_id for result in results] == ["broken"]
    assert results[0].execution_status == "error"
    assert results[0].reason_code == "INVALID_OPERATOR_IMPLEMENTATION"
    assert report.summary["counts"]["planned"] == 1


def test_reconciled_missing_result_appears_in_episode_report(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result added by reconciliation is part of the episode report.

    When a chain node crashes and leaves no result, the runner records a
    placeholder. The episode report must contain it, so that the counts
    match the listed results.
    """
    testing.install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
    )

    def boom(self: chain.OperatorHandler, ctx: chain.ChainContext) -> None:
        raise RuntimeError("handler crashed")

    monkeypatch.setattr(chain.OperatorHandler, "process_guarded", boom)
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    plan = plan_lib.InspectionPlan(
        plan_id="p",
        version="1",
        operators=[
            plan_lib.PlannedOperator(
                instance_id="flt001", operator_id="FLT-001"
            )
        ],
    )
    report = runner.Runner(plan=plan).run(str(root))
    results = report.episodes[0].operators
    assert [result.reason_code for result in results] == [
        "MISSING_OPERATOR_RESULT"
    ]
    assert report.episodes[0].summary["overall_status"] == "incomplete"
    assert report.summary["counts"]["planned"] == len(results)


class TestHandlerContainment:
    def test_hook_defect_is_logged_and_chain_continues(
        self,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def broken_hook(_: chain.ChainContext) -> None:
            raise RuntimeError("hook exploded")

        probe = ProbeHandler()
        handler = chain.HookHandler(broken_hook, next_handler=probe)
        ctx = chain.ChainContext(plan_meta={})

        with caplog.at_level("ERROR", logger="audition.quality.chain"):
            handler.handle(ctx)

        assert probe.called
        assert "hook exploded" not in capsys.readouterr().err
        [record] = caplog.records
        assert record.name == "audition.quality.chain"
        assert "HookHandler" in record.getMessage()
        assert record.exc_info is not None
        assert isinstance(record.exc_info[1], RuntimeError)

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_interrupt_stops_before_next_handler(self, interrupt):
        def stop(ctx):
            raise interrupt()

        probe = ProbeHandler()
        with pytest.raises(interrupt):
            chain.HookHandler(stop, next_handler=probe).handle(
                chain.ChainContext(plan_meta={})
            )
        assert not probe.called
