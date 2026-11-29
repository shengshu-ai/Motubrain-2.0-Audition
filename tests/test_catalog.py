# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests that `catalog.yaml` matches the installed operators."""

import importlib.util
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "check_catalog", _ROOT / "tools" / "check_catalog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_matches_installed_operators():
    assert _load_tool().check_catalog() == []


def test_catalog_lists_every_check_of_the_all_suite():
    from audition.suites import suite_all

    tool = _load_tool()
    catalog_ids = {
        entry["operator_id"] for entry in tool.load_catalog()["operators"]
    }
    plan_ids = [
        planned.operator_id for planned in suite_all.load_plan().operators
    ]
    assert len(plan_ids) == len(catalog_ids)
    assert set(plan_ids) == catalog_ids


def test_catalog_entries_are_named():
    entries = _load_tool().load_catalog()["operators"]
    assert all(entry["name"] and entry["spec_section"] for entry in entries)
