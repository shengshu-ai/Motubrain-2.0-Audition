# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for variant selection among checks sharing one operator_id.

Without an explicit variant, the input format selects the only matching
implementation.
"""

from __future__ import annotations

import pytest

from audition.protocols import Operator
from audition.quality.registry import discover_operators
from audition.quality.runner import Runner
from audition.reporting import OperatorReport
from audition.status import PlanResolutionError
from audition.tools.testing import install_fake_entry_points
from audition.tools.testing import make_mbdf_root


class _Pass(Operator):
    version = "0.1.0"

    def evaluate(self, ctx):
        return OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary=f"{self.variant_id} passed",
        )


class Ext050Mcap(_Pass):
    operator_id = "EXT-050"
    variant_id = "mcap"
    supported_formats = ("mcap",)
    stage = "pre_convert"


class Ext050Lerobot(_Pass):
    operator_id = "EXT-050"
    variant_id = "lerobot"
    supported_formats = ("lerobot",)
    stage = "pre_convert"


class Fmt010Mbdf(_Pass):
    operator_id = "FMT-010"
    variant_id = "mbdf"
    supported_formats = ("mbdf",)


class Fmt010Lerobot(_Pass):
    operator_id = "FMT-010"
    variant_id = "lerobot"
    supported_formats = ("lerobot",)
    stage = "pre_convert"


class Fmt010AnotherAri(_Pass):
    operator_id = "FMT-010"
    variant_id = "mbdf-alt"
    supported_formats = ("mbdf",)


MOD = "tests.test_variant_selection"
VARIANTS = {
    "ext050": (MOD, "Ext050Mcap"),
    "ext050-lerobot": (MOD, "Ext050Lerobot"),
    "fmt010": (MOD, "Fmt010Mbdf"),
    "fmt010-lerobot": (MOD, "Fmt010Lerobot"),
}


def _picked(input_format: str) -> dict[str, str]:
    runner = Runner(ops=["EXT-050", "FMT-010"])
    insts = runner._resolve_instances(
        discover_operators(), input_format=input_format
    )
    return {i.planned.operator_id: i.info.variant_id for i in insts}


@pytest.mark.parametrize(
    "fmt,expected",
    [
        (
            "mcap",
            {"EXT-050": "mcap", "FMT-010": "mbdf"},
        ),  # source-format variant first, then the MBDF variant
        ("lerobot", {"EXT-050": "lerobot", "FMT-010": "lerobot"}),
        (
            "mbdf",
            {"EXT-050": "lerobot", "FMT-010": "mbdf"},
        ),  # no matching variant: pick one deterministically; not applicable
    ],
)
def test_variant_selected_by_input_format(monkeypatch, fmt, expected):
    install_fake_entry_points(monkeypatch, operators=VARIANTS)
    assert _picked(fmt) == expected


def test_explicit_variant_still_wins(monkeypatch):
    install_fake_entry_points(monkeypatch, operators=VARIANTS)
    runner = Runner(ops=["FMT-010"])
    runner.plan.operators[0].variant = "lerobot"
    insts = runner._resolve_instances(discover_operators(), input_format="mbdf")
    assert insts[0].info.variant_id == "lerobot"


def test_still_ambiguous_raises_in_strict(monkeypatch):
    install_fake_entry_points(
        monkeypatch,
        operators={
            "fmt010": (MOD, "Fmt010Mbdf"),
            "fmt010-alt": (MOD, "Fmt010AnotherAri"),
        },
    )
    runner = Runner(ops=["FMT-010"])
    with pytest.raises(PlanResolutionError, match="variant"):
        runner._resolve_instances(discover_operators(), input_format="mbdf")


def test_run_on_mbdf_with_multi_variant_plan(tmp_path, monkeypatch):
    """A plan without variant runs when several variants are installed.

    An instance without a matching variant is not applicable instead of a
    plan-time error.
    """
    install_fake_entry_points(monkeypatch, operators=VARIANTS)
    root = make_mbdf_root(tmp_path / "data", n_episodes=1)
    report = Runner(ops=["EXT-050", "FMT-010"]).run(str(root))
    by = {o.operator_id: o for o in report.episodes[0].operators}
    assert by["FMT-010"].verdict == "pass"
    assert by["EXT-050"].execution_status in ("skipped", "not_applicable")
