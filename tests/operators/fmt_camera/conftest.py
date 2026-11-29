# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Fixtures for the `fmt_camera` tests.

Builds a minimal MBDF episode under `tmp_path` and overwrites its camera.pt
on request. Plain helper functions are in `fmtcamera_helpers`.
"""

import pathlib
from typing import Any

import pytest
import torch

from audition.tools import testing
from tests.operators.fmt_camera import fmtcamera_helpers


@pytest.fixture
def episode(tmp_path: pathlib.Path) -> fmtcamera_helpers.EpisodeBuilder:
    """Returns a builder that writes `camera_entries` to camera.pt as is.

    The values may be any object that torch can save, which lets tests store
    malformed camera entries.
    """

    def _build(
        camera_entries: dict[str, Any],
        *,
        n_frames: int = 20,
        model: str | None = "pinhole",
        manifest_extra: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        ep = testing.make_mbdf_episode(
            tmp_path / "ep",
            n_frames=n_frames,
            cameras={name: {} for name in camera_entries},
        )
        torch.save(camera_entries, ep / "camera.pt")
        calibration = (
            {name: {"intrinsic_model": model} for name in camera_entries}
            if model is not None
            else {name: {} for name in camera_entries}
        )
        fmtcamera_helpers.write_manifest(
            ep, calibration, **(manifest_extra or {})
        )
        return ep

    return _build
