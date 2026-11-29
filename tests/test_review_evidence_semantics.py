# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Review regressions: absent evidence must not claim completed validation.

Use real MBDF objects and operator entry points; no detector internals are
mocked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audition.formats.mbdf.view import MbdfView
from audition.operators.cam_geometry.cam002 import CameraFovCheck
from audition.protocols import EpisodeRecord
from audition.protocols import EvaluationContext
from audition.quality.chain import _described_report
from audition.status import EvidenceInsufficientError
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import write_test_video


def episode(root: Path, *, name="ep", defects=None, meta_extra=None, seed=0):
    n = 10
    values = {"arm": np.random.default_rng(seed).normal(size=(n, 3))}
    values.update(defects or {})
    ep = make_mbdf_episode(
        root / name,
        episode_id=name,
        n_frames=n,
        signals={key: {} for key in values},
        defects=values,
        cameras={
            "cam_high": {
                "intrinsic": [
                    [32.0, 0.0, 32.0],
                    [0.0, 32.0, 24.0],
                    [0.0, 0.0, 1.0],
                ]
            }
        },
    )
    meta_path = ep / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta.update(meta_extra or {})
    meta_path.write_text(json.dumps(meta))
    (ep / "timestamps").mkdir(exist_ok=True)
    (ep / "timestamps/state.json").write_text(
        json.dumps(
            {
                "timeline_id": "state",
                "unit": "ns",
                "timestamp_ns": [i * 100_000_000 for i in range(n)],
            }
        )
    )
    return ep


def context(ep: Path, params=None):
    return EvaluationContext(
        params=params or {},
        view=MbdfView(str(ep), ep.name),
        episode=EpisodeRecord(
            input_id=ep.name,
            episode_id=ep.name,
            uri=str(ep),
            format="mbdf",
            input_digest="sha256:" + ep.name,
        ),
    )


def evaluate(cls, ep, params=None):
    """Operators may express evidence limits as reports or warnings."""
    try:
        report = cls(params or {}).evaluate(context(ep, params))
    except EvidenceInsufficientError as exc:
        report = _described_report(exc, "warn", elapsed=0)
    assert report.validate() == []
    return report


def assert_unverified(report):
    assert report.verdict == "warn"
    assert (report.evidence or {}).get("verification_performed") is False
    assert not any(
        m.usage == "defect" and m.participates_in_gate for m in report.masks
    )


def test_fisheye_intrinsics_do_not_pass_pinhole_fov_formula(tmp_path):
    ep = episode(tmp_path)
    (ep / "quality_manifest.json").write_text(
        json.dumps(
            {"camera_calibration": {"cam_high": {"intrinsic_model": "fisheye"}}}
        )
    )
    write_test_video(
        ep / "videos/cam_high.mp4",
        np.zeros((10, 48, 64, 3), dtype=np.uint8),
        fps=10,
    )
    report = evaluate(CameraFovCheck, ep, {"cameras": ["cam_high"]})
    assert_unverified(report)
