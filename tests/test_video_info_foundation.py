# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for MbdfView.video_info, synthetic video tools and legacy oracles."""

import numpy as np

from audition.formats.mbdf.view import MbdfView
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import write_test_video


def test_video_info_reads_container_metadata(tmp_path):
    ep = make_mbdf_episode(tmp_path / "ep")
    write_test_video(
        ep / "cam_high.mp4", np.zeros((12, 48, 64, 3), np.uint8), fps=30
    )
    info = MbdfView(str(ep), "ep").video_info("cam_high")
    assert (info["width"], info["height"], info["n_frames"]) == (64, 48, 12)
    assert abs(info["fps"] - 30) < 1e-6
