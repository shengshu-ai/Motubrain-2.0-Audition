# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for port bindings.

Covers validation of a binding, independence of instances, the binding
stamped on reports and its effect on the execution fingerprint.
"""

import pathlib
from typing import Any

import pytest

from audition import protocols
from audition.quality import chain
from audition.quality import plan
from audition.quality import registry
from audition.quality import runner
from audition.tools import testing
from tests.fixtures import demo_plugins


def _install_port_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Registers the demo operator that declares ports."""
    testing.install_fake_entry_points(
        monkeypatch,
        operators={
            "portcheck": ("tests.fixtures.demo_plugins", "DemoPortCheck")
        },
    )


def _resolve(
    monkeypatch: pytest.MonkeyPatch, binding: dict[str, Any]
) -> list[chain.ResolvedInstance]:
    """Resolves a plan with one instance that uses the given port binding.

    Ports are validated when the instances are resolved, during `run`, and
    not when the runner is constructed: `ports_spec` comes from the operator
    class, which has to be found through entry-point discovery first.
    """
    _install_port_check(monkeypatch)
    planned = plan.PlannedOperator(
        instance_id="p1",
        operator_id="FLT-003",
        ports=protocols.PortBinding.from_json_dict(binding),
    )
    inspection_plan = plan.InspectionPlan(
        plan_id="p1", version="1", operators=[planned]
    )
    return runner.Runner(plan=inspection_plan)._resolve_instances(
        registry.discover_operators()
    )


class TestPortSpec:
    def test_roundtrip(self) -> None:
        spec = protocols.PortSpec(
            type="signal",
            multiple=True,
            required=False,
            description="pose signal input",
        )
        assert (spec.type, spec.multiple, spec.required) == (
            "signal",
            True,
            False,
        )
        binding = protocols.PortBinding(
            inputs={"pose_signals": ["a/x", "a/y"], "ref": "b/z"},
            outputs={"report_signal": "c/w"},
        )
        rebuilt = protocols.PortBinding.from_json_dict(binding.to_json_dict())
        assert rebuilt.inputs == binding.inputs
        assert rebuilt.outputs == binding.outputs
        assert (
            protocols.PortBinding.from_json_dict(None)
            == protocols.PortBinding()
        )

    def test_default_ports_spec_empty(self) -> None:
        assert demo_plugins.DemoCheck.ports_spec() == {}


class TestBindingValidation:
    def test_missing_required_input_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(Exception, match="is unbound"):
            _resolve(monkeypatch, {"inputs": {}, "outputs": {}})

    def test_unknown_port_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(Exception, match="has no port ghost"):
            _resolve(monkeypatch, {"inputs": {"ghost": ["a"]}, "outputs": {}})

    def test_list_for_non_multiple_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Only `reference`, an optional single-value port, is bound, and it
        # is bound to a list. The `multiple` error must be reported before
        # the unbound required port, because the types of the bound ports
        # are checked first.
        with pytest.raises(Exception, match="multiple"):
            _resolve(
                monkeypatch,
                {"inputs": {"reference": ["a", "b"]}, "outputs": {}},
            )

    def test_single_value_normalized_for_multiple(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        instances = _resolve(
            monkeypatch, {"inputs": {"pose_signals": "a/x"}, "outputs": {}}
        )
        assert instances[0].operator.ports.inputs["pose_signals"] == ["a/x"]

    def test_valid_binding_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Output ports are only recorded; their names are not validated.
        instances = _resolve(
            monkeypatch,
            {
                "inputs": {"pose_signals": ["a/x", "a/y"]},
                "outputs": {"report_signal": "c/w"},
            },
        )
        assert len(instances) == 1
        assert (
            instances[0].info is not None and instances[0].operator is not None
        )
        assert instances[0].operator.ports.inputs["pose_signals"] == [
            "a/x",
            "a/y",
        ]


class TestInstanceIndependence:
    def test_two_instances_different_bindings(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_port_check(monkeypatch)
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
        planned_operators = [
            plan.PlannedOperator(
                instance_id="pa",
                operator_id="FLT-003",
                params={"expect": "a/x"},
                ports=protocols.PortBinding(inputs={"pose_signals": ["a/x"]}),
            ),
            plan.PlannedOperator(
                instance_id="pb",
                operator_id="FLT-003",
                params={"expect": "b/y"},
                ports=protocols.PortBinding(inputs={"pose_signals": ["b/y"]}),
            ),
        ]
        run_report = runner.Runner(
            plan=plan.InspectionPlan(
                plan_id="p", version="1", operators=planned_operators
            )
        ).run(str(root))
        reports = run_report.episodes[0].operators
        assert [report.instance_id for report in reports] == ["pa", "pb"]
        for report in reports:
            assert report.execution_status == "completed"
            assert report.verdict == "pass"
            # The framework stamped the binding on the report.
            assert report.port_binding is not None
        # The two instances carry different bindings, each as planned.
        assert reports[0].port_binding["inputs"]["pose_signals"] == ["a/x"]
        assert reports[1].port_binding["inputs"]["pose_signals"] == ["b/y"]


class TestFingerprintSensitivity:
    def test_ports_change_rejected_on_resume(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_port_check(monkeypatch)
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        planned = plan.PlannedOperator(
            instance_id="pa",
            operator_id="FLT-003",
            ports=protocols.PortBinding(inputs={"pose_signals": ["a/x"]}),
        )
        first = runner.Runner(
            plan=plan.InspectionPlan(
                plan_id="p", version="1", operators=[planned]
            )
        ).run(str(root))
        assert first.execution_fingerprint
        rebound = plan.PlannedOperator(
            instance_id="pa",
            operator_id="FLT-003",
            ports=protocols.PortBinding(inputs={"pose_signals": ["b/y"]}),
        )
        with pytest.raises(Exception, match="fingerprint mismatch"):
            runner.Runner(
                plan=plan.InspectionPlan(
                    plan_id="p", version="1", operators=[rebound]
                )
            ).run(str(root), resume_from=first)
