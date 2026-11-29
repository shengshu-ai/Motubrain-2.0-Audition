# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the synthetic data builders and contract-test helpers."""

import json
import pathlib

import pytest
import torch

from audition import reporting
from audition.tools import testing
from tests.fixtures import demo_plugins


class TestMakeMbdfEpisode:
    def test_layout(self, tmp_path: pathlib.Path) -> None:
        episode_dir = testing.make_mbdf_episode(
            tmp_path,
            episode_id="ep-001",
            n_frames=100,
            signals={"endpose_left": {}, "endpose_right": {}},
            cameras={
                "cam_high": {
                    "intrinsic": [[800, 0, 320], [0, 800, 240], [0, 0, 1]]
                }
            },
        )
        assert (episode_dir / "meta.json").exists()
        assert (episode_dir / "state.pt").exists()
        assert (episode_dir / "camera.pt").exists()
        state = torch.load(episode_dir / "state.pt", weights_only=True)
        assert state["endpose_left"].shape == (100, 55)
        assert set(state) == {"endpose_left", "endpose_right"}
        cameras = torch.load(episode_dir / "camera.pt", weights_only=True)
        assert cameras["cam_high"]["intrinsic"].shape == (3, 3)
        meta = json.loads(
            (episode_dir / "meta.json").read_text(encoding="utf-8")
        )
        assert meta["schema_version"] == "0.0.1"
        assert meta["episode_id"] == "ep-001"

    def test_missing_asset_by_none(self, tmp_path: pathlib.Path) -> None:
        # A None specification leaves the signal out of state.pt.
        episode_dir = testing.make_mbdf_episode(
            tmp_path, signals={"endpose_left": None}
        )
        state = torch.load(episode_dir / "state.pt", weights_only=True)
        assert "endpose_left" not in state

    def test_root_with_duplicate_episode_ids(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = testing.make_mbdf_root(tmp_path, n_episodes=3)
        episode_dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
        assert len(episode_dirs) == 3
        # The first two episodes share one episode_id, so that tests can
        # tell input_id and episode_id apart.
        episode_ids = []
        for episode_dir in root.iterdir():
            if episode_dir.is_dir():
                meta_text = (episode_dir / "meta.json").read_text(
                    encoding="utf-8"
                )
                episode_ids.append(json.loads(meta_text)["episode_id"])
        # Exactly one pair of identifiers is equal.
        assert len(episode_ids) == len(set(episode_ids)) + 1


class TestFakeFmtConverter:
    def test_end_to_end_conversion_writes_mbdf(
        self, tmp_path: pathlib.Path
    ) -> None:
        src = tmp_path / "src" / "a"
        src.mkdir(parents=True)
        (src / "data.fake").write_text("hello", encoding="utf-8")
        out = tmp_path / "out"
        out.mkdir()
        converter = testing.FakeFmtConverter()
        assert converter.matches(str(src))
        episodes = list(converter.iter_episodes(str(tmp_path / "src"), {}))
        assert [e.episode_id for e in episodes] == ["a"]
        report = converter.convert(episodes[0], out, {})
        assert report.execution_status == "completed"
        assert (out / "meta.json").exists()
        assert report.mbdf_schema_version == "0.0.1"
        # The report lists the written files.
        assert report.artifacts


class TestAssertValidOperator:
    def test_valid_operator_passes(self) -> None:
        testing.assert_valid_operator(demo_plugins.DemoCheck)

    def test_invalid_report_raises(self) -> None:
        class BadReportOp:
            operator_id = "X-1"
            variant_id = "mbdf"
            version = "0"
            supported_formats = ("mbdf",)

            def __init__(self, params: dict | None = None) -> None: ...

            def evaluate(self, ctx: object) -> reporting.OperatorReport:
                return reporting.OperatorReport.make(
                    execution_status="completed", summary="no verdict"
                )

        with pytest.raises(AssertionError):
            testing.assert_valid_operator(BadReportOp)
