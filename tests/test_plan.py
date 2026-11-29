# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for inspection plans: validation, sampling and serialisation."""

import pathlib
from typing import Any

import pytest

from audition.quality import plan as plan_lib


def _planned(
    instance_id: str, operator_id: str = "FLT-001", **kwargs: Any
) -> plan_lib.PlannedOperator:
    return plan_lib.PlannedOperator(
        instance_id=instance_id, operator_id=operator_id, **kwargs
    )


class TestValidate:
    def test_empty_operators_rejected(self) -> None:
        with pytest.raises(plan_lib.PlanStructureError, match="operators"):
            plan_lib.InspectionPlan(
                plan_id="p", version="1", operators=[]
            ).validate()

    def test_duplicate_instance_id(self) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[_planned("a"), _planned("a", "CAM-001")],
        )
        with pytest.raises(plan_lib.PlanStructureError, match="instance_id"):
            plan.validate()

    def test_missing_dependency_reference(self) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[_planned("a"), _planned("b", after=("ghost",))],
        )
        with pytest.raises(plan_lib.PlanStructureError, match="ghost"):
            plan.validate()

    def test_cycle_rejected(self) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[
                _planned("a", after=("b",)),
                _planned("b", after=("a",)),
            ],
        )
        with pytest.raises(
            plan_lib.PlanStructureError, match="dependency cycle"
        ):
            plan.validate()

    def test_valid_plan_passes(self) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[
                _planned("a"),
                _planned("b", after=("a",), requires_pass=("a",)),
            ],
            converters={"mcap": "mcap-to-mbdf"},
            convert_params={"mcap": {"cameras": ["head"]}},
        )
        plan.validate()


class TestSampling:
    def test_all_selects_everything(self) -> None:
        selected = plan_lib.SamplingSpec().select(["i1", "i2", "i3"])
        assert selected == {"i1", "i2", "i3"}

    def test_ratio_deterministic(self) -> None:
        first = plan_lib.SamplingSpec(
            strategy="ratio", ratio=0.5, seed=7
        ).select(["a", "b", "c", "d"])
        second = plan_lib.SamplingSpec(
            strategy="ratio", ratio=0.5, seed=7
        ).select(["a", "b", "c", "d"])
        assert first == second and 0 < len(first) < 4

    def test_count(self) -> None:
        selected = plan_lib.SamplingSpec(
            strategy="count", count=2, seed=1
        ).select(["a", "b", "c"])
        assert len(selected) == 2


class TestApplicability:
    def test_purpose_and_format_gates(self) -> None:
        applicability = plan_lib.Applicability(
            purposes=("action_supervision",), formats=("mbdf",)
        )
        assert applicability.applies(purpose="action_supervision", fmt="mbdf")
        assert not applicability.applies(purpose="observation", fmt="mbdf")
        assert not applicability.applies(
            purpose="action_supervision", fmt="mcap"
        )
        # Empty limits do not restrict anything.
        assert plan_lib.Applicability().applies(purpose="x", fmt="y")


class TestYamlRoundTrip:
    def test_round_trip(self, tmp_path: pathlib.Path) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            purpose="action_supervision",
            operators=[
                _planned(
                    "structure",
                    "FLT-001",
                    params={"required_signals": ["endpose_left"]},
                ),
                _planned("cam", "CAM-001", after=("structure",)),
            ],
            converters={"mcap": "mcap-to-mbdf"},
        )
        plan.validate()
        path = tmp_path / "plan.yaml"
        plan.to_yaml(path)
        loaded = plan_lib.InspectionPlan.from_yaml(path)
        assert loaded.to_dict() == plan.to_dict()


class TestInapplicable:
    def test_default_is_applicable_and_not_serialised(self) -> None:
        planned = _planned("a")
        assert planned.inapplicable is None
        plan = plan_lib.InspectionPlan(
            plan_id="p", version="1", operators=[planned]
        )
        serialised = plan.to_dict()
        assert "inapplicable" not in serialised["operators"][0]
        loaded = plan_lib.InspectionPlan.from_dict(serialised)
        assert loaded.operators[0].inapplicable is None

    def test_reason_round_trips_through_dict(self) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[
                _planned(
                    "gripper", inapplicable="dataset has no gripper signal"
                ),
                _planned("pose"),
            ],
        )
        plan.validate()
        serialised = plan.to_dict()
        assert serialised["operators"][0]["inapplicable"] == (
            "dataset has no gripper signal"
        )
        assert "inapplicable" not in serialised["operators"][1]
        loaded = plan_lib.InspectionPlan.from_dict(serialised)
        assert [planned.inapplicable for planned in loaded.operators] == [
            "dataset has no gripper signal",
            None,
        ]
        assert loaded.to_dict() == serialised

    def test_reason_round_trips_through_yaml(
        self, tmp_path: pathlib.Path
    ) -> None:
        plan = plan_lib.InspectionPlan(
            plan_id="p",
            version="1",
            operators=[_planned("gripper", inapplicable="no gripper signal")],
        )
        path = tmp_path / "plan.yaml"
        plan.to_yaml(path)
        loaded = plan_lib.InspectionPlan.from_yaml(path)
        assert loaded.operators[0].inapplicable == "no gripper signal"
        assert loaded.to_dict() == plan.to_dict()


class TestPlanFromOps:
    def test_convenience_builds_anonymous_plan(self) -> None:
        plan = plan_lib.plan_from_ops(
            ["FLT-001", "CAM-001"], params={"FLT-001": {"a": 1}}
        )
        plan.validate()
        instance_ids = [planned.instance_id for planned in plan.operators]
        assert instance_ids == ["flt-001", "cam-001"]
        assert plan.operators[0].params == {"a": 1}
