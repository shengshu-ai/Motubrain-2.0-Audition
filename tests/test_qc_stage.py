# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the two quality stages and how results are stamped with them.

The ``format`` stage checks the source format; the ``filter`` stage checks
the MBDF data.
"""

import json
import pathlib
import shutil

import pytest
import torch

from audition.formats.mbdf import view as mbdf_view
from audition.quality import runner
from audition.tools import testing


def _plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    testing.install_fake_entry_points(
        monkeypatch,
        operators={
            "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
            "ext050m": ("tests.fixtures.demo_plugins", "DemoMcapCheck"),
            "timeline": ("tests.fixtures.demo_plugins", "DemoTimelineCheck"),
        },
    )


def _mbdf_without_inventory(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Builds an MBDF root whose metadata carries no inventory.

    The metadata of the episode lists neither signals nor cameras, and the
    episode has no ``timestamps`` directory.

    Returns:
        The dataset root and the episode directory.
    """
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    episode_dir = next(path for path in root.iterdir() if path.is_dir())
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "signals",
        "cameras",
        "frame_count",
        "signal_specs",
        "timelines",
    ):
        meta.pop(key, None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    shutil.rmtree(episode_dir / "timestamps", ignore_errors=True)
    return root, episode_dir


def test_stage_stamped_and_summarized(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plugins(monkeypatch)
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    report = runner.Runner(ops=["FLT-001", "EXT-050"]).run(str(root))
    by_instance = {
        result.instance_id: result for result in report.episodes[0].operators
    }
    assert (
        by_instance["flt-001"].qc_stage == "filter"
        and by_instance["ext-050"].qc_stage == "format"
    )
    assert set(report.summary["by_stage"]) == {"filter", "format"}
    assert report.episodes[0].summary["by_stage"]["filter"]["pass"] == 1


def test_mbdf_layout_without_inventory_readable(
    tmp_path: pathlib.Path,
) -> None:
    _, episode_dir = _mbdf_without_inventory(tmp_path)
    view = mbdf_view.MbdfView(str(episode_dir), episode_dir.name)
    state = torch.load(episode_dir / "state.pt", weights_only=True)
    assert view.layout == "mbdf-new"
    assert set(view.list_signals()) == {
        key for key in state if not key.endswith("__valid__")
    }
    assert view.list_timelines() == []
    assert view.frame_count() == int(next(iter(state.values())).shape[0])


def test_native_timeline_gate_on_mbdf_without_timestamps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plugins(monkeypatch)
    root, _ = _mbdf_without_inventory(tmp_path)
    report = runner.Runner(ops=["DEMO-TIMELINE", "FLT-001"]).run(str(root))
    by_instance = {
        result.instance_id: result for result in report.episodes[0].operators
    }
    timeline_result = by_instance["demo-timeline"]
    assert (
        timeline_result.execution_status,
        timeline_result.verdict,
        timeline_result.reason_code,
    ) == (
        "completed",
        "warn",
        "EVIDENCE_INSUFFICIENT",
    )
    # The layout without an inventory is still read correctly.
    assert by_instance["flt-001"].verdict == "pass"


def test_missing_required_timeline_warns_in_all_layouts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The data layout does not change the verdict for a missing timeline."""
    _plugins(monkeypatch)
    root = testing.make_mbdf_root(tmp_path / "data", n_episodes=1)
    report = runner.Runner(ops=["DEMO-TIMELINE"]).run(str(root))
    assert report.episodes[0].operators[0].verdict == "warn"
