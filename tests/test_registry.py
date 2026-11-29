# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for plugin discovery and the registry singleton."""

from importlib import metadata
import json

import pytest

from audition import status
from audition.quality import registry
from tests.fixtures import demo_plugins

_FIXTURES = "tests.fixtures.demo_plugins"


def _entry(name, target, group="audition.operators"):
    return metadata.EntryPoint(name, f"{_FIXTURES}:{target}", group)


def _install(monkeypatch, *, operators=(), converters=()):
    """Replaces the installed entry points with the given ones."""
    points = {
        "audition.operators": list(operators),
        "audition.converters": list(converters),
        "audition.suites": [],
    }
    monkeypatch.setattr(
        registry, "entry_points", lambda group=None: points.get(group, [])
    )


class TestDiscover:
    def test_operator_metadata_without_instantiation(self, monkeypatch):
        _install(monkeypatch, operators=[_entry("flt001", "DemoCheck")])
        infos = registry.discover_operators()
        assert len(infos) == 1
        info = infos[0]
        assert info.operator_id == "FLT-001"
        assert info.variant_id == "mbdf"
        assert info.package
        assert info.cls is demo_plugins.DemoCheck

    def test_converter_discovery(self, monkeypatch):
        _install(
            monkeypatch,
            converters=[
                _entry("demo-to-mbdf", "DemoConverter", "audition.converters")
            ],
        )
        infos = registry.discover_converters()
        assert infos[0].converter_id == "demo-to-mbdf"
        assert infos[0].source_format == "demo"

    def test_duplicate_entry_name_rejected(self, monkeypatch):
        _install(
            monkeypatch,
            operators=[
                _entry("dup", "DemoCheck"),
                _entry("dup", "DemoMcapCheck"),
            ],
        )
        with pytest.raises(status.RegistryError, match="dup"):
            registry.discover_operators()

    def test_duplicate_operator_variant_rejected(self, monkeypatch):
        _install(
            monkeypatch,
            operators=[_entry("a", "DemoCheck"), _entry("b", "DemoCheck")],
        )
        with pytest.raises(status.RegistryError, match="FLT-001"):
            registry.discover_operators()

    def test_unloadable_entry_point_rejected(self, monkeypatch):
        _install(monkeypatch, operators=[_entry("bad", "NotExported")])
        with pytest.raises(status.RegistryError):
            registry.discover_operators()


class TestFindVariants:
    def test_find_by_operator_id(self, monkeypatch):
        _install(
            monkeypatch,
            operators=[
                _entry("flt001", "DemoCheck"),
                _entry("ext050m", "DemoMcapCheck"),
            ],
        )
        infos = registry.discover_operators()
        variants = registry.find_operator_variants(infos, "FLT-001")
        assert [info.variant_id for info in variants] == ["mbdf"]
        assert registry.find_operator_variants(infos, "NOPE") == []


class TestInventory:
    def test_discover_returns_serializable_inventory(self, monkeypatch):
        _install(
            monkeypatch,
            operators=[_entry("flt001", "DemoCheck")],
            converters=[
                _entry("demo-to-mbdf", "DemoConverter", "audition.converters")
            ],
        )
        inventory = registry.discover()
        assert inventory["operators"][0]["operator_id"] == "FLT-001"
        assert inventory["converters"][0]["converter_id"] == "demo-to-mbdf"
        assert inventory["suites"] == {}
        json.dumps(inventory, ensure_ascii=False)


class TestSingleton:
    def test_construction_returns_the_same_instance(self):
        first = registry.PluginRegistry()
        assert registry.PluginRegistry() is first
        assert registry.PluginRegistry.instance() is first

    def test_plugins_are_loaded_once_per_entry_point_set(self, monkeypatch):
        loads = []

        class CountingPoint:
            name = "flt001"
            value = f"{_FIXTURES}:DemoCheck"

            def load(self):
                loads.append(self.name)
                return demo_plugins.DemoCheck

        monkeypatch.setattr(
            registry,
            "entry_points",
            lambda group=None: (
                [CountingPoint()] if group == "audition.operators" else []
            ),
        )
        plugins = registry.PluginRegistry.instance()
        plugins.refresh()
        assert plugins.operators()[0].operator_id == "FLT-001"
        assert plugins.operators()[0].operator_id == "FLT-001"
        assert loads == ["flt001"]

    def test_changed_entry_points_are_reloaded(self, monkeypatch):
        plugins = registry.PluginRegistry.instance()
        _install(monkeypatch, operators=[_entry("flt001", "DemoCheck")])
        assert [info.entry_name for info in plugins.operators()] == ["flt001"]
        _install(monkeypatch, operators=[_entry("other", "DemoMcapCheck")])
        assert [info.entry_name for info in plugins.operators()] == ["other"]

    def test_refresh_forgets_cached_plugins(self, monkeypatch):
        plugins = registry.PluginRegistry.instance()
        _install(monkeypatch, operators=[_entry("flt001", "DemoCheck")])
        plugins.operators()
        plugins.refresh()
        assert plugins.operators()[0].cls is demo_plugins.DemoCheck


def test_subclass_owns_its_singleton():
    base = registry.PluginRegistry.instance()

    class CustomRegistry(registry.PluginRegistry):
        pass

    custom = CustomRegistry.instance()
    assert type(custom) is CustomRegistry
    assert custom is CustomRegistry()
    assert custom is not base
