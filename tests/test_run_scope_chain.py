# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for run-scope chains and the contracts around them.

Covered are the run-scope chain, operators that consume the index of all
inputs, the three views available to post-conversion audits, pluggable
aggregate operators and the interception of a broken MBDF skeleton.
"""

import pathlib
from typing import Any

import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.quality import chain
from audition.quality import plan as plan_lib
from audition.quality import registry
from audition.quality import runner
from audition.tools import testing

_THIS_MODULE = "tests.test_run_scope_chain"
_ASSET_CHECK = ("audition.operators.flt_assets.check", "AssetIntegrityCheck")
_DEMO_CHECK = ("tests.fixtures.demo_plugins", "DemoCheck")


class FakeCfgPreflight(protocols.Operator):
    """Run-scope preflight check of the run configuration."""

    operator_id = "CFG-001"
    variant_id = "default"
    version = "0.1.0"
    supported_formats = ("mbdf", "mcap", "folder")
    scope = "run"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "min_workers": {"type": "integer", "default": 1},
            },
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        assert ctx.run is not None, "run-scope checks must receive ctx.run"
        workers = ctx.run.config.get("workers", 1)
        min_workers = self.params.get("min_workers", 1)
        if workers < min_workers:
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="fail",
                disposition="rework",
                reason_code="CFG_PARAM_VALUE_INVALID",
                summary=f"workers={workers} is below {min_workers}",
                failures=[
                    reporting.FailureDescription(
                        summary="invalid workers setting",
                        detail=f"workers={workers} is below {min_workers}",
                        reason_code="CFG_PARAM_VALUE_INVALID",
                        observed={"workers": workers},
                        thresholds={"min_workers": min_workers},
                        suggestion="increase the workers parameter",
                    )
                ],
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="CFG environment and parameter preflight passed",
        )


class FakeManifestUniquenessCheck(protocols.Operator):
    """Run-scope check that episode ids are unique across all inputs.

    It consumes the whole input index through ``ctx.run.inputs``.
    """

    operator_id = "FMT-002"
    variant_id = "default"
    version = "0.1.0"
    supported_formats = ("mbdf", "mcap", "folder")
    scope = "run"
    stage = "pre_convert"

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        assert ctx.run is not None, "must receive ctx.run"
        inputs = getattr(ctx.run, "inputs", [])
        assert len(inputs) > 0, "ctx.run.inputs must not be empty"
        seen: set[str] = set()
        duplicates: list[str] = []
        for episode in inputs:
            if episode.episode_id in seen:
                duplicates.append(episode.episode_id)
            seen.add(episode.episode_id)

        if duplicates:
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="fail",
                disposition="rework",
                reason_code="FMT_EPISODE_MATCH_NON_UNIQUE",
                summary=f"duplicate episode_id detected: {duplicates}",
                failures=[
                    reporting.FailureDescription(
                        summary="episode match is not unique",
                        detail=f"duplicate episode_id found: {duplicates}",
                        reason_code="FMT_EPISODE_MATCH_NON_UNIQUE",
                        observed={"duplicates": duplicates},
                        quantification_note=f"{len(duplicates)} duplicates",
                        suggestion="deduplicate the data manifest",
                    )
                ],
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="input manifest episode match is unique",
        )


class FakeDependentRunCheck(protocols.Operator):
    """Run-scope operator that depends on the result of ``cfg001``."""

    operator_id = "CFG-002"
    variant_id = "default"
    version = "0.1.0"
    supported_formats = ("mbdf", "mcap")
    scope = "run"
    stage = "pre_convert"

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        assert "cfg001" in ctx.prior_reports, (
            "earlier run-scope results must be readable from prior_reports"
        )
        prior = ctx.prior_reports["cfg001"]
        assert prior.verdict == "pass"
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="CFG-002 dependency CFG-001 passed",
        )


class FakeAggregateSysCheck(protocols.Operator):
    """Aggregate operator that summarises the earlier results of an episode.

    It declares both the ``aggregate`` stage and the ``aggregates`` flag.
    """

    operator_id = "SYS-001"
    variant_id = "default"
    version = "0.1.0"
    supported_formats = ("mbdf", "mcap")
    scope = "episode"
    stage = "aggregate"
    aggregates = True

    def requirements(self) -> protocols.AssetRequirements:
        return protocols.AssetRequirements(view_required=False)

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        assert ctx.prior_reports is not None
        # Every earlier report of the episode is visible here.
        prior_keys = list(ctx.prior_reports.keys())
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"SYS aggregated {len(prior_keys)} prior results",
            details={"prior_instances": prior_keys},
        )


class FakeStageOnlyAggregateCheck(FakeAggregateSysCheck):
    """Aggregate operator that declares the stage but not the flag."""

    operator_id = "SYS-002"
    aggregates = False


class FakeAuditSourceViewCheck(protocols.Operator):
    """Post-conversion audit that needs all three views.

    The three views are the converted view, the source view and the
    conversion report.
    """

    operator_id = "FMT-022"
    variant_id = "audit"
    version = "0.1.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    def requirements(self) -> protocols.AssetRequirements:
        return protocols.AssetRequirements(
            source_view=True, conversion_report=True
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        # Accessing the view, the source view and the conversion report
        # must be safe.
        has_view = ctx.view is not None
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"three-way view ready: view={has_view}",
            details={
                "has_view": has_view,
                "has_source_view": ctx.source_view is not None,
                "has_conversion": ctx.conversion is not None,
            },
        )


def _run_scope_stamper(
    run_id: str,
) -> chain.Stamper:
    def stamper(
        report: reporting.OperatorReport, _: chain.ChainContext
    ) -> reporting.OperatorReport:
        report.run_id = run_id
        report.subject_id = run_id
        report.scope = "run"
        return report

    return stamper


def _plan(
    plan_id: str, *operators: plan_lib.PlannedOperator
) -> plan_lib.InspectionPlan:
    return plan_lib.InspectionPlan(
        plan_id=plan_id, version="1.0", operators=list(operators)
    )


def _planned(
    instance_id: str, operator_id: str, **kwargs: Any
) -> plan_lib.PlannedOperator:
    return plan_lib.PlannedOperator(
        instance_id=instance_id, operator_id=operator_id, **kwargs
    )


class TestRunScopeChainExecution:
    def _run_chain(
        self, plan: plan_lib.InspectionPlan, run_id: str, workers: int
    ) -> chain.ResultRegistry:
        """Builds and handles the run chain of a plan."""
        resolved = runner.Runner(plan=plan)._resolve_instances(
            registry.discover_operators()
        )
        results = chain.ResultRegistry()
        chain_ctx = chain.ChainContext(
            plan_meta={"plan_id": "p", "version": "1.0"},
            subject_id=run_id,
            run=protocols.RunInfo(run_id=run_id, config={"workers": workers}),
        )
        head = chain.ChainBuilder().build_run_chain(
            resolved, results, _run_scope_stamper(run_id), chain_ctx
        )
        head.handle(chain_ctx)
        return results

    def test_build_run_chain_topological_order_and_execution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The run chain executes run-scope operators in dependency order."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "cfg001": (_THIS_MODULE, "FakeCfgPreflight"),
                "cfg002": (_THIS_MODULE, "FakeDependentRunCheck"),
            },
        )
        # cfg002 is listed before its dependency on purpose, to exercise the
        # topological ordering.
        plan = _plan(
            "run_scope_plan",
            _planned(
                "cfg002",
                "CFG-002",
                after=("cfg001",),
                requires_pass=("cfg001",),
            ),
            _planned("cfg001", "CFG-001"),
        )
        results = self._run_chain(plan, "run-test-01", workers=2)

        # Both run-scope results are in the registry under the run scope.
        first = results.get("run", "run-test-01", "cfg001")
        second = results.get("run", "run-test-01", "cfg002")
        assert first is not None and first.verdict == "pass"
        assert second is not None and second.verdict == "pass"

    def test_run_scope_requires_pass_skips_on_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run-scope dependent is skipped when its dependency fails."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "cfg001": (_THIS_MODULE, "FakeCfgPreflight"),
                "cfg002": (_THIS_MODULE, "FakeDependentRunCheck"),
            },
        )
        # Four workers are required but only one is configured, so cfg001
        # fails.
        plan = _plan(
            "run_scope_fail_plan",
            _planned("cfg001", "CFG-001", params={"min_workers": 4}),
            _planned("cfg002", "CFG-002", requires_pass=("cfg001",)),
        )
        results = self._run_chain(plan, "run-test-02", workers=1)

        first = results.get("run", "run-test-02", "cfg001")
        second = results.get("run", "run-test-02", "cfg002")
        assert first is not None and first.verdict == "fail"
        assert second is not None
        assert second.execution_status == "skipped"
        assert second.reason_code == status.DEPENDENCY_NOT_PASSED

    def test_runner_executes_run_scope_before_episodes(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Run-scope operators run before the episodes.

        Their results are reported under ``preflight``.
        """
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "cfg001": (_THIS_MODULE, "FakeCfgPreflight"),
                "flt001": _DEMO_CHECK,
            },
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        plan = _plan(
            "run_and_ep_plan",
            _planned("cfg001", "CFG-001"),
            _planned("flt001", "FLT-001"),
        )
        report = runner.Runner(plan=plan).run(str(root))

        assert report.run_status == "completed"
        assert len(report.preflight) == 1
        assert report.preflight[0].instance_id == "cfg001"
        assert report.preflight[0].scope == "run"
        assert report.preflight[0].verdict == "pass"

        assert len(report.episodes) == 2
        for episode in report.episodes:
            # An episode only contains episode-scope results.
            assert len(episode.operators) == 1
            assert episode.operators[0].instance_id == "flt001"
            assert episode.operators[0].scope == "episode"

        assert report.summary["overall_status"] == "pass"

    def test_fmt002_consumes_input_manifest(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run-scope operator sees the index of all inputs."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "fmt002": (_THIS_MODULE, "FakeManifestUniquenessCheck"),
            },
        )
        # By default make_mbdf_root creates two episodes that share the
        # episode id "ep-000" while their input ids differ.
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        plan = _plan("fmt002_plan", _planned("fmt002", "FMT-002"))
        report = runner.Runner(plan=plan).run(str(root))

        # The duplicate episode id makes the check fail.
        assert len(report.preflight) == 1
        result = report.preflight[0]
        assert result.verdict == "fail"
        assert result.reason_code == "FMT_EPISODE_MATCH_NON_UNIQUE"
        assert report.summary["overall_status"] == "fail"


class TestThreeWayViewAndAggregatePluggability:
    def test_post_convert_three_way_view_available(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A post-conversion operator can read the source view and report."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "fmt022": (_THIS_MODULE, "FakeAuditSourceViewCheck"),
            },
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = _plan("audit_plan", _planned("fmt022", "FMT-022"))
        report = runner.Runner(plan=plan).run(str(root))
        assert report.episodes[0].operators[0].verdict == "pass"

    def test_aggregate_stage_operator_pluggable(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plugged-in aggregate operator sees the earlier reports."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": _DEMO_CHECK,
                "sys001": (_THIS_MODULE, "FakeAggregateSysCheck"),
            },
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = _plan(
            "sys_plan",
            _planned("flt001", "FLT-001"),
            _planned("sys001", "SYS-001"),
        )
        report = runner.Runner(plan=plan).run(str(root))
        assert report.summary["overall_status"] == "pass"
        aggregate = next(
            result
            for result in report.episodes[0].operators
            if result.instance_id == "sys001"
        )
        assert aggregate.verdict == "pass"
        assert "flt001" in aggregate.details["prior_instances"]

    def test_stage_aggregate_alone_runs_as_aggregate(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The ``aggregate`` stage is enough; the flag is not required."""
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": _DEMO_CHECK,
                "sys002": (_THIS_MODULE, "FakeStageOnlyAggregateCheck"),
            },
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = _plan(
            "sys_stage_plan",
            _planned("flt001", "FLT-001"),
            _planned("sys002", "SYS-002"),
        )
        report = runner.Runner(plan=plan).run(str(root))
        aggregate = next(
            result
            for result in report.episodes[0].operators
            if result.instance_id == "sys002"
        )
        assert aggregate.execution_status == "completed"
        assert "flt001" in aggregate.details["prior_instances"]

    def test_mask_evidence_audit_vs_defect_contract(self) -> None:
        """Audit masks never take part in the gate; defect masks may."""
        # An audit mask that claims to take part in the gate is invalid.
        bad_mask = reporting.MaskEvidence(
            mask_id="m_audit_bad",
            asset_id="cam_high",
            domain="video_frame",
            timeline_id="video",
            time_base="clock_0",
            length=100,
            usage="audit",
            participates_in_gate=True,
            denominator_ref="video",
            rle=[[10, 20]],
        )
        errors = bad_mask.validate()
        assert any(
            "only defect masks may participate in gating" in error
            for error in errors
        )

        # An audit mask outside the gate is valid.
        good_audit = reporting.MaskEvidence(
            mask_id="m_audit_good",
            asset_id="cam_high",
            domain="video_frame",
            timeline_id="video",
            time_base="clock_0",
            length=100,
            usage="audit",
            participates_in_gate=False,
            denominator_ref="video",
            rle=[[10, 20]],
        )
        assert good_audit.validate() == []

        # A defect mask inside the gate is valid.
        good_defect = reporting.MaskEvidence(
            mask_id="m_defect",
            asset_id="cam_high",
            domain="video_frame",
            timeline_id="video",
            time_base="clock_0",
            length=100,
            usage="defect",
            participates_in_gate=True,
            denominator_ref="video",
            rle=[[30, 40]],
        )
        assert good_defect.validate() == []

        # Merging ignores the audit mask and keeps the defect mask.
        merged = reporting.merge_defect_masks([good_audit, good_defect])
        assert len(merged) == 1
        assert merged[0]["rle"] == [[30, 40]]
        assert merged[0]["contributing_masks"] == [
            {"mask_id": "m_defect", "asset_id": "cam_high"}
        ]


class TestMbdfSkeletonInterception:
    def test_corrupt_meta_json_intercepted_as_defect_and_no_crash(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt ``meta.json`` is reported as a data defect.

        The framework intercepts it, raises no uncaught exception and
        produces a structured report.
        """
        testing.install_fake_entry_points(
            monkeypatch, operators={"flt001": _ASSET_CHECK}
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        # Corrupt meta.json on purpose.
        meta_file = root / "ep_000" / "meta.json"
        meta_file.write_text("invalid json content {{{", encoding="utf-8")

        plan = _plan("corrupt_meta_plan", _planned("flt001", "FLT-001"))
        report = runner.Runner(plan=plan).run(str(root))

        assert report.run_status == "completed"
        assert len(report.episodes) == 1
        episode = report.episodes[0]
        assert episode.summary["overall_status"] == "fail"
        # The operator is recorded as failed or skipped for its dependency;
        # the episode fails and nothing escapes as an exception.
        assert any(
            result.verdict == "fail"
            and result.reason_code
            in (status.DATA_DEFECT, status.MISSING_REQUIRED_ASSET)
            for result in episode.operators
        )

    def test_missing_state_pt_warns_and_records_unverified_dependents(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing ``state.pt`` is an insufficient-evidence warning.

        It must not count as a completed verification, nor as real
        corruption.
        """
        testing.install_fake_entry_points(
            monkeypatch, operators={"flt001": _ASSET_CHECK}
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        state_file = root / "ep_000" / "state.pt"
        if state_file.exists():
            state_file.unlink()

        # Declaring required signals makes the operator depend on state.pt.
        plan = _plan(
            "missing_state_plan",
            _planned(
                "flt001",
                "FLT-001",
                params={"required_signals": ["endpose_left"]},
            ),
        )
        report = runner.Runner(plan=plan).run(str(root))

        assert report.run_status == "completed"
        assert len(report.episodes) == 1
        episode = report.episodes[0]
        assert episode.summary["overall_status"] == "incomplete"
        # The operator that depends on state.pt records a warning and an
        # unverified state.
        by_instance = {
            result.instance_id: result for result in episode.operators
        }
        asset_result = by_instance.get("flt001")
        assert asset_result is not None
        assert (
            asset_result.execution_status == "completed"
            and asset_result.verdict == "warn"
        )
        assert asset_result.reason_code == status.MISSING_REQUIRED_ASSET
        assert asset_result.evidence["verification_performed"] is False
        assert asset_result.evidence["acceptance_status"] == "incomplete"

    def test_skeleton_report_visible_to_aggregate_operators(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The skeleton defect is recorded before the aggregate stage.

        Aggregate operators therefore see it among the prior reports.
        """
        testing.install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": _ASSET_CHECK,
                "sys001": (_THIS_MODULE, "FakeAggregateSysCheck"),
            },
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        (root / "ep_000" / "meta.json").write_text(
            "not json {{{", encoding="utf-8"
        )
        plan = _plan(
            "skeleton_agg_plan",
            _planned("flt001", "FLT-001"),
            _planned("sys001", "SYS-001"),
        )
        report = runner.Runner(plan=plan).run(str(root))
        results = report.episodes[0].operators
        aggregate = next(
            result for result in results if result.instance_id == "sys001"
        )
        assert "__mbdf_skeleton__" in aggregate.details["prior_instances"]
        assert (
            sum(
                1
                for result in results
                if result.instance_id == "__mbdf_skeleton__"
            )
            == 1
        )

    def test_empty_mbdf_directory_intercepted_without_crash(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty MBDF candidate yields a missing-evidence warning.

        Nothing crashes and nothing is declared verified.
        """
        testing.install_fake_entry_points(
            monkeypatch, operators={"flt001": _ASSET_CHECK}
        )
        # The directory holds neither meta.json nor state.pt.
        empty_episode = tmp_path / "data" / "empty_ep"
        empty_episode.mkdir(parents=True)

        plan = _plan("empty_dir_plan", _planned("flt001", "FLT-001"))
        report = runner.Runner(plan=plan).run(str(tmp_path / "data"))

        assert report.run_status == "completed"
        assert report.summary["overall_status"] == "incomplete"
        skeleton = next(
            result
            for result in report.episodes[0].operators
            if result.instance_id == "__mbdf_skeleton__"
        )
        assert skeleton.verdict == "warn"
        assert skeleton.evidence["verification_performed"] is False
