# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Motion defects require physical limits or calibrated evidence."""

from __future__ import annotations

import json

import numpy as np
import pytest

from audition.formats.mbdf.view import MbdfView
from audition.operators.flt_motion.flt007 import CameraOriginDistanceCheck
from audition.protocols import EvaluationContext
from audition.quality.chain import _described_report
from audition.status import DataDefectError
from audition.status import EvidenceInsufficientError
from audition.tools.testing import make_mbdf_episode


def _view(tmp_path, values):
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=len(values),
        signals={"motion": {}},
        defects={"motion": values},
    )
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["signal_specs"] = {
        "motion": {"timeline_id": "state", "frame": "world", "unit": "m"}
    }
    meta_path.write_text(json.dumps(meta))
    return MbdfView(str(path), "episode")


def _evaluate(cls, view, **params):
    # Exercise evaluate directly while the new public parameter schemas are
    # being implemented.
    try:
        report = cls(params).evaluate(
            EvaluationContext(view=view, params=params)
        )
    except EvidenceInsufficientError as exc:
        report = _described_report(exc, "warn", elapsed=0)
    except DataDefectError as exc:
        report = _described_report(exc, "fail", elapsed=0)
    assert report.validate() == []
    return report


def _unverified_audit(report):
    assert report.verdict == "warn"
    assert report.evidence["verification_performed"] is False
    assert all(
        mask.usage == "audit" and not mask.participates_in_gate
        for mask in report.masks
    )


@pytest.mark.parametrize(
    "limit,verdict", [(None, "warn"), (3.0, "fail"), (5.0, "pass")]
)
def test_flt007_explicit_distance_is_a_hard_limit_without_universal_default(
    tmp_path, limit, verdict
):
    values = np.zeros((20, 3))
    values[:, 0] = np.linspace(0, 5, 20)
    params = {} if limit is None else {"max_distance": limit}
    report = _evaluate(
        CameraOriginDistanceCheck,
        _view(tmp_path, values),
        signal="motion",
        **params,
    )
    assert report.verdict == verdict
    if limit is None:
        _unverified_audit(report)
    elif verdict == "fail":
        assert report.reason_code == "CAMERA_ORIGIN_DISTANCE_EXCEEDED"
