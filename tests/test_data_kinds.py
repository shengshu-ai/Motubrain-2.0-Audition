# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the data kinds a check applies to.

A check is not_applicable when the profile data_kind is not in its
data_kinds.
"""

from __future__ import annotations

import pytest

from audition.protocols import validate_operator_class
from audition.quality.plan import InspectionPlan
from audition.quality.plan import plan_from_ops
from audition.quality.profile import apply_profile
from audition.quality.runner import Runner
from audition.reporting import compute_overall_status
from audition.status import PlanResolutionError
from audition.tools.testing import install_fake_entry_points
from audition.tools.testing import make_mbdf_root
from tests.fixtures.demo_plugins import DemoCheck
from tests.fixtures.demo_plugins import DemoRobotOnlyCheck


@pytest.fixture(autouse=True)
def _plugins(monkeypatch):
    install_fake_entry_points(
        monkeypatch,
        operators={
            "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
            "robot": ("tests.fixtures.demo_plugins", "DemoRobotOnlyCheck"),
            "dsrobot": (
                "tests.fixtures.demo_plugins",
                "DemoRobotOnlyDatasetCheck",
            ),
        },
    )


def _run(tmp_path, data_kind, ops=("FLT-001", "DEMO-ROBOT")):
    root = make_mbdf_root(tmp_path / "data", n_episodes=1)
    runner = Runner(ops=list(ops))
    runner.plan.data_kind = data_kind
    rep = runner.run(str(root))
    results = {r.instance_id: r for ep in rep.episodes for r in ep.operators}
    results.update({r.instance_id: r for r in rep.dataset_checks})
    return rep, results


class TestClassMetadata:
    def test_default_is_unrestricted(self):
        assert DemoCheck.data_kinds == ()
        assert validate_operator_class(DemoRobotOnlyCheck) == []

    @pytest.mark.parametrize("kinds", [("robot", "car"), "robot"])
    def test_invalid_kinds_rejected(self, kinds):
        class Bad(DemoCheck):
            data_kinds = kinds

        assert any("data_kinds" in e for e in validate_operator_class(Bad))

    def test_registry_exposes_kinds(self):
        from audition.quality.registry import discover_operators

        info = next(
            i for i in discover_operators() if i.operator_id == "DEMO-ROBOT"
        )
        assert info.data_kinds == ("robot",)


class TestGate:
    def test_mismatch_is_not_applicable(self, tmp_path):
        _, res = _run(tmp_path, "ego")
        r = res["demo-robot"]
        assert (r.execution_status, r.reason_code) == (
            "not_applicable",
            "NOT_APPLICABLE",
        )
        assert "robot" in r.summary and "ego" in r.summary
        assert r.evidence == {
            "data_kind": "ego",
            "operator_data_kinds": ["robot"],
        }
        assert (
            res["flt-001"].verdict == "pass"
        )  # checks without a kind restriction still run
        assert compute_overall_status(list(res.values())) == "pass"

    @pytest.mark.parametrize("kind", ["robot", None])
    def test_match_or_undeclared_runs(self, tmp_path, kind):
        _, res = _run(tmp_path, kind)
        assert res["demo-robot"].verdict == "pass"

    def test_dataset_operator_gated(self, tmp_path):
        _, res = _run(tmp_path, "ego", ops=("FLT-001", "DEMO-DS-ROBOT"))
        assert res["demo-ds-robot"].execution_status == "not_applicable"
        _, res = _run(tmp_path / "u", "umi", ops=("FLT-001", "DEMO-DS-ROBOT"))
        assert res["demo-ds-robot"].verdict == "pass"


class TestProfile:
    def _profile(self, **kw):
        return {"profile_id": "p", "version": "1", **kw}

    def test_profile_sets_data_kind_and_roundtrips(self):
        plan = plan_from_ops(["FLT-001"])
        rec = apply_profile(plan, self._profile(data_kind="umi"), suite="s")
        assert plan.data_kind == "umi" and rec["data_kind"] == "umi"
        assert InspectionPlan.from_dict(plan.to_dict()).data_kind == "umi"

    def test_invalid_data_kind_rejected(self):
        with pytest.raises(PlanResolutionError, match="data_kind"):
            apply_profile(
                plan_from_ops(["FLT-001"]),
                self._profile(data_kind="car"),
                suite="s",
            )

    def test_plan_without_kind_serializes_unchanged(self):
        assert "data_kind" not in plan_from_ops(["FLT-001"]).to_dict()
