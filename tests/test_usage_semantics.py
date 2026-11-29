# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests separating a quality defect from a sampling preference."""

from __future__ import annotations

import json

import numpy as np
import pytest

from audition.formats.mbdf.view import MbdfView
from audition.operators.flt_motion.flt004 import StaticFramesCheck
from audition.protocols import EpisodeRecord
from audition.protocols import EvaluationContext
from audition.quality.runner import Runner
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import write_test_video


def _episode(tmp_path, signals, *, context=None, with_time=True, camera=False):
    n = len(next(iter(signals.values())))
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=n,
        signals={name: {} for name in signals},
        defects=signals,
        cameras={"cam_high": {"extrinsic": True}} if camera else {},
    )
    meta = json.loads((path / "meta.json").read_text())
    meta["signal_specs"] = {
        name: {"unit": "m", "frame": "world", "timeline_id": "state"}
        for name in signals
    }
    if context:
        meta["quality_context"] = context
    (path / "meta.json").write_text(json.dumps(meta))
    if with_time:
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
    if camera:
        write_test_video(
            path / "cam_high.mp4", [np.zeros((480, 640, 3), np.uint8)] * n
        )
    return path


def _evaluate(path, cls, params):
    ctx = EvaluationContext(
        params=params,
        view=MbdfView(str(path), "episode"),
        episode=EpisodeRecord(
            input_id="test",
            episode_id="episode",
            uri=str(path),
            format="mbdf",
            input_digest="test",
        ),
    )
    report = cls(params).evaluate(ctx)
    assert report.validate() == [], report.validate()
    return report


def _keypoints(tmp_path, *, physical):
    # Only frames 3 and 4 deviate from the episode median bone length of 0.1 m.
    points = np.zeros((10, 21, 3))
    points[:, :, 0] = np.arange(21) * 0.1
    points[3:5, 1, 0] = 0.5
    points += np.array(
        [1.0, 1.0, 1.0]
    )  # Keep valid points away from the zero sentinel.
    payload = {
        "skeleton_id": "hand21",
        "order_version": "v1",
        "edges": [[0, 1]],
    }
    if physical:
        payload.update(min_length=[0.05], max_length=[0.15])
    artifact = tmp_path / "skeleton.json"
    artifact.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact_type": "skeleton",
                "version": "v1",
                "created_at": "2026-10-27T00:00:00Z",
                "payload": payload,
            }
        )
    )
    path = _episode(
        tmp_path,
        {"hand": points},
        context={
            "keypoints": {
                "skeleton_id": "hand21",
                "order_version": "v1",
                "unit": "m",
                "frame": "world",
            }
        },
    )
    return path, {"signal": "hand", "skeleton_ref": str(artifact)}


@pytest.mark.parametrize(
    "cls,params,gate_key",
    [(StaticFramesCheck, {"signals": ["pose"]}, "gate")],
    ids=["FLT004"],
)
def test_gate_flag_alone_cannot_promote_static_labels_to_quality_defects(
    tmp_path, cls, params, gate_key
):
    pose = np.zeros((100, 9))
    pose[:, 3] = pose[:, 7] = 1.0
    path = _episode(tmp_path, {"pose": pose})
    ordinary = _evaluate(path, cls, {**params, gate_key: True})
    assert any(m.rle for m in ordinary.masks), (
        "The observed static segment must remain visible"
    )
    assert not any(
        m.usage == "defect" or m.participates_in_gate for m in ordinary.masks
    )

    confirmed = _evaluate(
        path,
        cls,
        {
            **params,
            gate_key: True,
            "quality_constraint": {
                "source": "task_quality_contract",
                "version": "v1",
                "description": (
                    "Stationary spans are invalid for action supervision"
                ),
            },
            "affected_targets": ["action"],
        },
    )
    defects = [m for m in confirmed.masks if m.usage == "defect" and m.rle]
    assert defects and all(m.participates_in_gate for m in defects)
    assert all(m.affected_targets == ["action"] for m in defects)


@pytest.mark.parametrize(
    "invalid,with_time,verdict", [(True, True, "fail"), (False, False, "warn")]
)
def test_invalid_rotation_is_failure_but_missing_time_is_unverified(
    tmp_path, invalid, with_time, verdict
):
    pose = np.zeros((10, 7))
    pose[:, 3] = 1.0
    if invalid:
        pose[3:5, 3] = 0.0
    path = _episode(tmp_path, {"pose": pose}, with_time=with_time)
    report = (
        Runner(
            ops=["FMT-007"],
            params={"FMT-007": {"signals": ["pose"], "timeline_id": "state"}},
            mode="filter",
        )
        .run(str(path), format="mbdf")
        .episodes[0]
        .operators[0]
    )
    assert report.validate() == []
    assert (report.execution_status, report.verdict) == ("completed", verdict)
    if invalid:
        assert any(
            m.usage == "defect" and m.rle == [[3, 4]] for m in report.masks
        )
    else:
        assert report.evidence["verification_performed"] is False
