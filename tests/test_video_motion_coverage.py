# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for continuous video coverage and calibrated motion evidence."""

from __future__ import annotations

import json

import numpy as np

from audition.formats.mbdf.view import MbdfView
from audition.operators.flt_motion.flt007 import CameraOriginDistanceCheck
from audition.protocols import EvaluationContext
from audition.protocols import validate_params_against_spec
from audition.quality.chain import _described_report
from audition.status import DataDefectError
from audition.status import EvidenceInsufficientError
from audition.tools.testing import make_mbdf_episode


class ContinuousVideo:
    """Small fake view with a real 700-frame clock, frozen after frame 650."""

    def __init__(self):
        self.decoded = 0
        self.timestamps = (
            np.arange(700, dtype=np.int64) * 100_000_000
        ).tolist()

    def video_info(self, camera):
        return {"n_frames": 700, "fps": 10.0}

    def load_timestamps(self, timeline):
        assert timeline == "video_head"
        return {
            "timeline_id": timeline,
            "clock_id": "sensor",
            "unit": "ns",
            "timestamp_ns": self.timestamps,
        }

    def open_video(self, camera, max_frames=None):
        assert camera == "head"
        stop = 700 if max_frames in (None, 0) else min(700, max_frames)
        for index in range(stop):
            self.decoded += 1
            # Alternating images are never frozen; only frames 650..699 repeat.
            value = 40 + 160 * (min(index, 650) % 2)
            yield np.full((8, 8, 3), value, dtype=np.uint8)


def evaluate(cls, view, **params):
    assert validate_params_against_spec(params, cls.params_spec()) == []
    context = EvaluationContext(params=params, view=view)
    try:
        result = cls(params).evaluate(context)
    except EvidenceInsufficientError as exc:
        result = _described_report(exc, "warn", elapsed=0.0)
    except DataDefectError as exc:
        result = _described_report(exc, "fail", elapsed=0.0)
    assert result.validate() == []
    return result


def signal_view(tmp_path, values):
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=len(values),
        signals={"position": {}},
        defects={"position": values},
    )
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["signal_specs"] = {
        "position": {"timeline_id": "state", "frame": "world", "unit": "m"}
    }
    meta_path.write_text(json.dumps(meta))
    (path / "timestamps").mkdir(exist_ok=True)
    (path / "timestamps" / "state.json").write_text(
        json.dumps(
            {
                "timeline_id": "state",
                "clock_id": "sensor",
                "unit": "ns",
                "timestamp_ns": (
                    np.arange(len(values), dtype=np.int64) * 100_000_000
                ).tolist(),
            }
        )
    )
    return MbdfView(str(path), "episode")


def test_flt007_without_distance_constraint_does_not_fail_mobile_motion(
    tmp_path,
):
    position = np.zeros((60, 3))
    position[:, 0] = np.linspace(0.0, 5.0, 60)
    result = evaluate(
        CameraOriginDistanceCheck,
        signal_view(tmp_path, position),
        signal="position",
    )
    assert result.execution_status == "completed" and result.verdict == "warn"
    assert result.evidence["verification_performed"] is False
    assert not any(mask.participates_in_gate for mask in result.masks)


def test_flt007_existing_nonfinite_position_still_fails(tmp_path):
    position = np.zeros((60, 3))
    position[30, 0] = np.nan
    result = evaluate(
        CameraOriginDistanceCheck,
        signal_view(tmp_path, position),
        signal="position",
    )
    assert result.verdict == "fail"
    assert result.reason_code == "NON_FINITE_SIGNAL"
