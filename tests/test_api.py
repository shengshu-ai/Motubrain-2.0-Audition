# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_api.py
"""Tests for the one-line entry point and the public API."""

import json

import pytest

import audition
from audition import discover
from audition import inspect
from audition import plan_from_ops
from audition.status import PlanResolutionError
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import make_mbdf_root


class TestPublicApi:
    def test_exports(self):
        for name in (
            "inspect",
            "discover",
            "Runner",
            "InspectionPlan",
            "plan_from_ops",
            "OperatorReport",
            "FailureDescription",
            "MaskEvidence",
            "Operator",
            "Converter",
            "EpisodeView",
            "OutputSelection",
            "merge_defect_masks",
            "write_quality_sidecar",
        ):
            assert hasattr(audition, name), name

    def test_inspect_one_line(self, tmp_path, monkeypatch):
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=2)
        report = inspect(str(root), ops=["FLT-001"])
        assert report.summary["overall_status"] == "pass"
        assert len(report.episodes) == 2
        json.dumps(report.to_json_dict(), allow_nan=False)

    def test_ops_uses_the_default_suite_parameters(self, tmp_path):
        source = make_mbdf_episode(
            tmp_path / "episode", cameras={"cam_high": {}}
        )
        report = inspect(str(source), mode="filter", ops=["CAM-001"])
        row = report.episodes[0].operators[0]
        assert row.operator_id == "CAM-001"
        assert row.resolved_params["cameras"] == ["cam_high"]

    def test_plan_and_suite_mutually_exclusive(self, tmp_path):
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = plan_from_ops(["FLT-001"])
        with pytest.raises(PlanResolutionError, match="suite"):
            inspect(str(root), plan=plan, suite="all")

    def test_suite_not_installed_at_m0(self, tmp_path):
        # suite="all" may be installed, so use a suite name that does not exist.
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        with pytest.raises(
            PlanResolutionError, match="quality suite not found"
        ):
            inspect(str(root), suite="not-installed")

    def test_filter_mode_constraints(self, tmp_path):
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        with pytest.raises(PlanResolutionError):
            inspect(str(root), ops=["FLT-001"], mode="filter", format="mcap")
        with pytest.raises(PlanResolutionError):
            inspect(
                str(root),
                ops=["FLT-001"],
                mode="filter",
                converter="mcap-to-mbdf",
            )

    def test_discover_jsonable(self):
        inv = discover()
        assert set(inv) == {"operators", "converters", "suites"}
        json.dumps(inv, ensure_ascii=False)
