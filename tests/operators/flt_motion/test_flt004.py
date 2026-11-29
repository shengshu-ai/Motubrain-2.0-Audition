# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for FLT-004 (prolonged stillness)."""

import pathlib

import numpy as np
import pytest

from audition import status
from audition.mathutils import runs
from audition.operators.flt_motion import flt004
from audition.tools import testing
from tests.operators.flt_motion import action_helpers

_PARAMS = {"time_mode": "nominal", "signals": ["qpos_left"]}


class TestFLT004Contract:
    def test_class_metadata(self) -> None:
        assert flt004.StaticFramesCheck.operator_id == "FLT-004"
        assert flt004.StaticFramesCheck.variant_id == "mbdf"
        assert flt004.StaticFramesCheck.supported_formats == ("mbdf",)
        testing.assert_valid_operator(flt004.StaticFramesCheck)

    def test_pass_branch(self, tmp_path: pathlib.Path) -> None:
        n_frames = 60
        # The signal keeps moving.
        signal = np.arange(n_frames)[:, None] * 0.1
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={"qpos_left": signal}
        )
        report = flt004.StaticFramesCheck(_PARAMS).evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.validate() == []
        assert len(report.masks) == 1
        assert report.masks[0].rle == []
        assert report.masks[0].participates_in_gate is False
        assert report.masks[0].usage == "sampling_exclusion"

    def test_trigger_mask_branch(self, tmp_path: pathlib.Path) -> None:
        n_frames = 100
        # Frames 20..80 (60 steps) are completely still, which is longer
        # than 1.5 s * 30 fps = 45 frames.
        signal = np.zeros((n_frames, 3), dtype=float)
        signal[:20] = np.arange(20)[:, None] * 0.1
        signal[80:] = np.arange(20)[:, None] * 0.1
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={"qpos_left": signal}
        )
        operator = flt004.StaticFramesCheck(
            {**_PARAMS, "fps_nominal": 30.0, "max_static_seconds": 1.5}
        )
        report = operator.evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.validate() == []
        assert len(report.masks) == 1
        mask = runs.rle_to_bool(report.masks[0].rle, length=n_frames)
        assert np.sum(mask) > 45

    def test_missing_asset_raises(self, tmp_path: pathlib.Path) -> None:
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={"other": np.zeros((10, 1))}
        )
        operator = flt004.StaticFramesCheck(_PARAMS)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_boundary_short_sequence(self, tmp_path: pathlib.Path) -> None:
        # A single frame has no transition, so there is no still run.
        ctx = action_helpers.create_test_episode(
            tmp_path, signals={"qpos_left": np.zeros((1, 3))}
        )
        report = flt004.StaticFramesCheck(_PARAMS).evaluate(ctx)
        assert report.verdict == "pass"
        assert report.validate() == []
