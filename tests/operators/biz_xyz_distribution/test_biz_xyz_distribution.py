# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for BIZ-XYZ-DISTRIBUTION (position distribution audit)."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.biz_xyz_distribution import check
from audition.tools import testing

N_FRAMES = 50


def _make_episode(
    episode_dir: pathlib.Path, signals: dict[str, np.ndarray]
) -> pathlib.Path:
    """Writes a minimal episode that holds only the given signals."""
    episode_dir.mkdir(parents=True, exist_ok=True)
    state = {name: torch.as_tensor(values) for name, values in signals.items()}
    torch.save(state, episode_dir / "state.pt")
    n_frames = next(iter(signals.values())).shape[0] if signals else 0
    meta = {
        "schema_version": "0.0.1",
        "episode_id": "ep-xyz-dist",
        "instruction": "xyz distribution test",
        "signals": sorted(signals.keys()),
        "cameras": [],
        "frame_count": n_frames,
    }
    (episode_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return episode_dir


def _make_ctx(
    episode_dir: pathlib.Path, params: dict[str, Any] | None = None
) -> protocols.EvaluationContext:
    """Returns an evaluation context that reads the episode."""
    return protocols.EvaluationContext(
        params=params or {},
        view=view_lib.MbdfView(str(episode_dir), "ep-xyz-dist"),
        episode=protocols.EpisodeRecord(
            input_id="inp-003",
            episode_id="ep-xyz-dist",
            uri=str(episode_dir),
            format="mbdf",
            input_digest="dig-003",
        ),
    )


class TestContract:
    def test_class_metadata(self) -> None:
        operator_class = check.XyzDistributionCheck
        assert operator_class.operator_id == "BIZ-XYZ-DISTRIBUTION"
        assert operator_class.variant_id == "mbdf"
        testing.assert_valid_operator(operator_class)

    def test_pass_within_bounds(self, tmp_path: pathlib.Path) -> None:
        positions = np.random.uniform(-1.0, 1.0, size=(N_FRAMES, 3))
        episode_dir = _make_episode(
            tmp_path, {"endpose_left": positions, "endpose_right": positions}
        )
        ctx = _make_ctx(episode_dir)
        report = check.XyzDistributionCheck().evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.disposition == "accept"
        assert report.details["extreme_axes"] == []
        assert report.validate() == []

    def test_trigger_out_of_bounds_produces_review(
        self, tmp_path: pathlib.Path
    ) -> None:
        positions = np.zeros((N_FRAMES, 3))
        # The x coordinate exceeds the limit of 5.0.
        positions[10, 0] = 6.2
        episode_dir = _make_episode(
            tmp_path, {"endpose_left": positions, "endpose_right": positions}
        )
        ctx = _make_ctx(episode_dir)
        operator = check.XyzDistributionCheck({"coordinate_limit": 5.0})
        report = operator.evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "warn"
        assert report.disposition == "warn"
        assert report.reason_code == check.BIZ_XYZ_OUT_OF_RANGE
        assert len(report.failures) == 1
        assert "left_x" in report.details["extreme_axes"]
        assert report.validate() == []

    def test_less_than_3_columns_raises_fail(
        self, tmp_path: pathlib.Path
    ) -> None:
        # Only two columns.
        positions = np.ones((N_FRAMES, 2))
        episode_dir = _make_episode(
            tmp_path, {"endpose_left": positions, "endpose_right": positions}
        )
        ctx = _make_ctx(episode_dir)
        operator = check.XyzDistributionCheck()
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.DATA_DEFECT

    def test_missing_signal_raises(self, tmp_path: pathlib.Path) -> None:
        positions = np.ones((N_FRAMES, 3))
        # endpose_right is missing.
        episode_dir = _make_episode(tmp_path, {"endpose_left": positions})
        ctx = _make_ctx(episode_dir)
        operator = check.XyzDistributionCheck()
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_nan_coordinates_raises_data_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        positions = np.random.uniform(-1.0, 1.0, size=(N_FRAMES, 3))
        positions[15, 1] = np.nan
        episode_dir = _make_episode(
            tmp_path,
            {
                "endpose_left": positions,
                "endpose_right": np.zeros((N_FRAMES, 3)),
            },
        )
        ctx = _make_ctx(episode_dir)
        operator = check.XyzDistributionCheck()
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        error = exc_info.value
        assert error.reason_code == status.DATA_DEFECT
        assert error.observed["signal"] == "endpose_left"
        assert error.observed["nan_count"] == 1
        assert error.observed["first_index"] == 15

    def test_inf_coordinates_raises_data_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        positions = np.random.uniform(-1.0, 1.0, size=(N_FRAMES, 3))
        positions[7, 0] = np.inf
        positions[8, 2] = -np.inf
        episode_dir = _make_episode(
            tmp_path,
            {
                "endpose_left": np.zeros((N_FRAMES, 3)),
                "endpose_right": positions,
            },
        )
        ctx = _make_ctx(episode_dir)
        operator = check.XyzDistributionCheck()
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        error = exc_info.value
        assert error.reason_code == status.DATA_DEFECT
        assert error.observed["signal"] == "endpose_right"
        assert error.observed["inf_count"] == 2
        assert error.observed["first_index"] == 7
