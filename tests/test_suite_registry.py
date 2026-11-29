# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for suite discovery, the SuiteBundle protocol and Runner(suite=)."""

from __future__ import annotations

import pytest

import audition
from audition.quality.plan import InspectionPlan
from audition.quality.plan import PlannedOperator
from audition.quality.plan import SuiteBundle
from audition.quality.registry import discover
from audition.quality.registry import discover_suites
from audition.quality.runner import Runner
from audition.status import PlanResolutionError
from audition.status import RegistryError
from audition.tools.testing import make_mbdf_root


def _fake_base_bundle() -> SuiteBundle:
    plan = InspectionPlan(
        plan_id="suite_base_plan",
        version="1.0.0",
        operators=[
            PlannedOperator(instance_id="flt001", operator_id="FLT-001"),
        ],
    )
    return SuiteBundle(
        name="base",
        version="1.0.0",
        plan=plan,
        description="Standard base suite",
    )


def _fake_base_bundle_copy() -> SuiteBundle:
    return _fake_base_bundle()


def _fake_dict_bundle() -> dict:
    return {
        "name": "dict_suite",
        "version": "0.1.0",
        "plan": InspectionPlan(
            plan_id="dict_plan",
            version="0.1.0",
            operators=[
                PlannedOperator(instance_id="flt001", operator_id="FLT-001")
            ],
        ),
        "description": "Suite in dict form",
    }


def _install_fake_suites(monkeypatch, suites_mapping: dict):
    from importlib.metadata import EntryPoint

    from audition.quality import registry

    orig_ep = registry.entry_points

    def fake_entry_points(group=None):
        if group == "audition.suites":
            out = []
            for name, (module, func_name) in suites_mapping.items():
                out.append(EntryPoint(name, f"{module}:{func_name}", group))
            return out
        return orig_ep(group)

    monkeypatch.setattr(registry, "entry_points", fake_entry_points)


class TestSuiteRegistry:
    def test_discover_suites_loads_bundle_and_dict(self, monkeypatch):
        """discover_suites accepts both SuiteBundle instances and dicts."""
        _install_fake_suites(
            monkeypatch,
            {
                "base": ("tests.test_suite_registry", "_fake_base_bundle"),
                "dict_suite": (
                    "tests.test_suite_registry",
                    "_fake_dict_bundle",
                ),
            },
        )
        suites = discover_suites()
        assert "base" in suites
        assert isinstance(suites["base"], SuiteBundle)
        assert suites["base"].name == "base"
        assert suites["base"].description == "Standard base suite"

        assert "dict_suite" in suites
        assert suites["dict_suite"].name == "dict_suite"
        assert suites["dict_suite"].description == "Suite in dict form"

    def test_discover_suites_rejects_duplicate_name(self, monkeypatch):
        """Two entry points with one suite name but other targets raise."""
        from importlib.metadata import EntryPoint

        from audition.quality import registry

        # Both factories return a bundle named 'base'.
        eps = [
            EntryPoint(
                "base1",
                "tests.test_suite_registry:_fake_base_bundle",
                "audition.suites",
            ),
            EntryPoint(
                "base2",
                "tests.test_suite_registry:_fake_base_bundle_copy",
                "audition.suites",
            ),
        ]
        monkeypatch.setattr(
            registry,
            "entry_points",
            lambda group=None: eps if group == "audition.suites" else [],
        )

        with pytest.raises(RegistryError, match="duplicate suite name"):
            discover_suites()

    def test_discover_suites_deduplicates_identical_targets(self, monkeypatch):
        """Entry points with the same target load once, without an error.

        This happens when both the old and the renamed distribution are
        installed side by side.
        """
        from importlib.metadata import EntryPoint

        from audition.quality import registry

        eps = [
            EntryPoint(
                name,
                "tests.test_suite_registry:_fake_base_bundle",
                "audition.suites",
            )
            for name in ("base", "base")
        ]
        monkeypatch.setattr(
            registry,
            "entry_points",
            lambda group=None: eps if group == "audition.suites" else [],
        )

        suites = discover_suites()
        assert list(suites) == ["base"]
        assert suites["base"].description == "Standard base suite"

    def test_discover_summary_contains_suites(self, monkeypatch):
        """discover() returns suites without private, unserialized state."""
        _install_fake_suites(
            monkeypatch,
            {
                "base": ("tests.test_suite_registry", "_fake_base_bundle"),
            },
        )
        catalog = discover()
        assert "suites" in catalog
        assert "base" in catalog["suites"]
        suite_info = catalog["suites"]["base"]
        assert suite_info["name"] == "base"
        assert suite_info["version"] == "1.0.0"

    def test_runner_resolves_suite_and_executes(self, tmp_path, monkeypatch):
        """Runner(suite='base') resolves the suite and runs it."""
        _install_fake_suites(
            monkeypatch,
            {
                "base": ("tests.test_suite_registry", "_fake_base_bundle"),
            },
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        runner = Runner(suite="base")
        report = runner.run(str(root))

        assert report.run_status == "completed"
        assert report.summary["overall_status"] == "pass"
        assert len(report.episodes[0].operators) == 1
        assert report.episodes[0].operators[0].instance_id == "flt001"

    def test_runner_suite_with_param_overrides(self, tmp_path, monkeypatch):
        """Runner(suite='base', params=...) overrides check parameters."""
        _install_fake_suites(
            monkeypatch,
            {
                "base": ("tests.test_suite_registry", "_fake_base_bundle"),
            },
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        # Override the flt001 parameters through params.
        runner = Runner(
            suite="base",
            params={"flt001": {"required_signals": ["endpose_left"]}},
        )
        assert runner.plan.operators[0].params["required_signals"] == [
            "endpose_left"
        ]
        report = runner.run(str(root))
        assert report.run_status == "completed"

    def test_runner_suite_not_found_raises_plan_resolution_error(
        self, monkeypatch
    ):
        """An unknown suite name raises PlanResolutionError."""
        _install_fake_suites(monkeypatch, {})
        with pytest.raises(
            PlanResolutionError, match="quality suite not found"
        ):
            Runner(suite="non_existent_suite")

    def test_audition_inspect_supports_suite(self, tmp_path, monkeypatch):
        """audition.inspect(..., suite='base') works end to end."""
        _install_fake_suites(
            monkeypatch,
            {
                "base": ("tests.test_suite_registry", "_fake_base_bundle"),
            },
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        report = audition.inspect(str(root), suite="base")
        assert report.run_status == "completed"
        assert report.summary["overall_status"] == "pass"
