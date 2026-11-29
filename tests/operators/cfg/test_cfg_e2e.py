# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""End-to-end tests for the CFG checks through the runner.

The results of the run-scope CFG operators must appear under the preflight
section of the run report and never among the per-episode results.
"""

import pathlib

import pytest

from audition import protocols
from audition import reporting
from audition.quality import plan as plan_lib
from audition.quality import runner
from audition.tools import testing

_PACKAGE = "audition.operators.cfg"
_CFG = {
    "cfg001": (f"{_PACKAGE}.cfg001", "ConcurrencyCacheParamCheck"),
    "cfg002": (f"{_PACKAGE}.cfg002", "ConfigReferenceTypeCheck"),
    "cfg003": (f"{_PACKAGE}.cfg003", "SourceLocationFormatCheck"),
}


def _mask(
    mask_id: str,
    rle: list[list[int]],
    timeline: str = "state",
    domain: str = "state_frame",
    usage: str = "defect",
    gate: bool = True,
) -> reporting.MaskEvidence:
    return reporting.MaskEvidence(
        mask_id=mask_id,
        asset_id="endpose_left",
        domain=domain,
        timeline_id=timeline,
        time_base="clock_0",
        length=10,
        usage=usage,
        participates_in_gate=gate,
        denominator_ref=timeline,
        rle=rle,
    )


class E2EPostCheck(protocols.Operator):
    """Post-convert demo operator that passes and attaches masks.

    The report carries two defect masks on one axis, a defect mask on another
    axis and an audit mask.
    """

    operator_id = "E2E-POST"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="demo passed (with masks)",
            masks=[
                _mask("d1", [[0, 1]]),
                _mask("d2", [[1, 2]]),
                _mask(
                    "d3", [[0, 0]], timeline="cam_high", domain="video_frame"
                ),
                _mask("au", [[0, 9]], usage="audit", gate=False),
            ],
        )


class TestCfgPreflight:
    def test_cfg_results_in_preflight(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        testing.install_fake_entry_points(
            monkeypatch,
            operators={**_CFG, "e2epost": (__name__, "E2EPostCheck")},
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        plan = plan_lib.InspectionPlan(
            plan_id="cfg_plan",
            version="1.0",
            operators=[
                plan_lib.PlannedOperator(
                    instance_id="cfg001",
                    operator_id="CFG-001",
                    params={"resource_params": {"reader_cache_size": 1}},
                ),
                plan_lib.PlannedOperator(
                    instance_id="cfg002",
                    operator_id="CFG-002",
                    requires_pass=("cfg001",),
                ),
                plan_lib.PlannedOperator(
                    instance_id="cfg003", operator_id="CFG-003"
                ),
                plan_lib.PlannedOperator(
                    instance_id="e2epost", operator_id="E2E-POST"
                ),
            ],
        )
        report = runner.Runner(plan=plan, output_dir=str(tmp_path / "out")).run(
            str(root)
        )
        preflight = {item.instance_id: item for item in report.preflight}
        assert set(preflight) == {
            "cfg001",
            "cfg002",
            "cfg003",
        }
        for item in preflight.values():
            assert item.scope == "run"
            assert (item.execution_status, item.verdict) == (
                "completed",
                "pass",
            ), item.summary
        assert preflight["cfg003"].observed["count"] == 2
        # CFG results never appear among the per-episode results.
        for episode in report.episodes:
            assert not any(
                item.instance_id.startswith("cfg") for item in episode.operators
            )
        assert report.summary["overall_status"] == "pass"

    def test_cfg_precondition_failure_makes_run_incomplete(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        testing.install_fake_entry_points(
            monkeypatch,
            operators={**_CFG, "e2epost": (__name__, "E2EPostCheck")},
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = plan_lib.InspectionPlan(
            plan_id="cfg_fail",
            version="1.0",
            operators=[
                plan_lib.PlannedOperator(
                    instance_id="cfg001",
                    operator_id="CFG-001",
                    params={"resource_params": {"reader_cache_size": 0}},
                ),
                plan_lib.PlannedOperator(
                    instance_id="cfg002",
                    operator_id="CFG-002",
                    requires_pass=("cfg001",),
                ),
                plan_lib.PlannedOperator(
                    instance_id="e2epost", operator_id="E2E-POST"
                ),
            ],
        )
        report = runner.Runner(plan=plan).run(str(root))
        preflight = {item.instance_id: item for item in report.preflight}
        assert preflight["cfg001"].execution_status == "error"
        assert preflight["cfg001"].reason_code == "CFG_PARAM_VALUE_INVALID"
        # CFG-002 is skipped through the requires_pass cascade.
        assert preflight["cfg002"].execution_status == "skipped"
        # An unmet execution precondition makes the run incomplete; it does
        # not declare a data defect.
        assert report.summary["overall_status"] == "incomplete"
        assert report.episodes[0].summary["overall_status"] == "pass"

    def test_cfg_runs_in_filter_mode(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        testing.install_fake_entry_points(monkeypatch, operators=dict(_CFG))
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = plan_lib.InspectionPlan(
            plan_id="cfg_filter",
            version="1.0",
            operators=[
                plan_lib.PlannedOperator(
                    instance_id="cfg003", operator_id="CFG-003"
                )
            ],
        )
        report = runner.Runner(plan=plan, mode="filter").run(str(root))
        assert report.preflight[0].verdict == "pass"
