# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Regression test for defect evidence from invalid rotations."""

from __future__ import annotations

import json

import numpy as np

from audition.formats.mbdf.view import MbdfView
from audition.operators.fmt_action.fmt007 import RawPoseShapeTimelineCheck
from audition.protocols import EpisodeRecord
from audition.protocols import EvaluationContext
from audition.tools.testing import make_mbdf_episode


def _ctx(tmp_path, signals):
    n = len(next(iter(signals.values())))
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=n,
        signals={name: {} for name in signals},
        defects=signals,
        cameras={"cam_high": {"extrinsic": True}},
    )
    meta = json.loads((path / "meta.json").read_text())
    meta["signal_specs"] = {
        name: {"frame": "world", "timeline_id": "state", "unit": "m"}
        for name in signals
    }
    (path / "meta.json").write_text(json.dumps(meta))
    (path / "timestamps").mkdir()
    (path / "timestamps" / "state.json").write_text(
        json.dumps(
            {
                "timeline_id": "state",
                "clock_id": "test",
                "unit": "ns",
                "timestamp_ns": (np.arange(n) * 100_000_000).tolist(),
            }
        )
    )
    return EvaluationContext(
        params={},
        view=MbdfView(str(path), "episode"),
        episode=EpisodeRecord(
            input_id="input",
            episode_id="episode",
            uri=str(path),
            format="mbdf",
            input_digest="test",
        ),
    )


def test_mathematically_invalid_rotation_produces_defect_evidence(tmp_path):
    pose = np.zeros((10, 7))
    pose[:, 3] = 1.0
    pose[3:5, 3] = 0.0
    report = RawPoseShapeTimelineCheck({"signals": ["pose"]}).evaluate(
        _ctx(tmp_path, {"pose": pose})
    )
    assert report.validate() == []
    assert any(
        m.usage == "defect" and m.participates_in_gate and m.rle == [[3, 4]]
        for m in report.masks
    )
