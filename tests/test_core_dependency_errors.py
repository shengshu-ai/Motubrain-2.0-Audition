# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_core_dependency_errors.py
"""Tests for core-layer dependency errors and modality gating.

- A missing video decoding dependency is a DependencyMissingError
  (infrastructure); checks must not swallow it as a missing asset.
- CameraPayload.calibration exposes extra calibration data declared by the
  converter (distortion model, D).
- MbdfView.provided_modalities gates post_convert checks: when the
  converted output has no calibration, a check that needs
  CAMERA_CALIBRATION is not_applicable rather than a data defect.
"""

import json
import sys

import pytest

from audition.formats.mbdf.view import MbdfView
from audition.protocols import MODALITY_CAMERA_CALIBRATION
from audition.protocols import MODALITY_VIDEO
from audition.protocols import AssetRequirements
from audition.quality.chain import ChainBuilder
from audition.quality.chain import ChainContext
from audition.quality.chain import ConversionHandler
from audition.quality.chain import ResolvedInstance
from audition.quality.chain import ResultRegistry
from audition.quality.plan import PlannedOperator
from audition.status import DependencyMissingError
from audition.status import InfrastructureError
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import write_test_video
from tests.fixtures.demo_plugins import DemoCheck
from tests.test_chain import _info


def _with_video(tmp_path, **kw):
    import numpy as np

    ep = make_mbdf_episode(tmp_path / "ep", **kw)
    write_test_video(
        ep / "cam_high.mp4", [np.zeros((16, 16, 3), dtype=np.uint8)] * 3
    )
    return ep


class TestDependencyMissing:
    def test_is_infrastructure_subclass(self):
        assert issubclass(DependencyMissingError, InfrastructureError)

    def test_video_info_without_av(self, tmp_path, monkeypatch):
        ep = _with_video(tmp_path)
        monkeypatch.setitem(sys.modules, "av", None)
        with pytest.raises(DependencyMissingError):
            MbdfView(str(ep), "ep-000").video_info("cam_high")

    def test_open_video_without_av(self, tmp_path, monkeypatch):
        ep = _with_video(tmp_path)
        monkeypatch.setitem(sys.modules, "av", None)
        with pytest.raises(DependencyMissingError):
            MbdfView(str(ep), "ep-000").open_video("cam_high")

    def test_missing_video_file_is_not_dependency_error(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep")
        with pytest.raises(InfrastructureError) as ei:
            MbdfView(str(ep), "ep-000").video_info("cam_high")
        assert not isinstance(ei.value, DependencyMissingError)


class TestCameraCalibration:
    def test_calibration_from_quality_manifest(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep")
        cal = {"distortion_model": "plumb_bob", "D": [0.1, -0.02, 0, 0, 0]}
        (ep / "quality_manifest.json").write_text(
            json.dumps({"camera_calibration": {"cam_high": cal}}),
            encoding="utf-8",
        )
        cam = MbdfView(str(ep), "ep-000").load_camera("cam_high")
        assert cam.calibration == cal

    def test_calibration_absent_is_none(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep")
        (ep / "quality_manifest.json").unlink()
        assert (
            MbdfView(str(ep), "ep-000").load_camera("cam_high").calibration
            is None
        )


class TestMbdfModalities:
    def test_camera_and_video(self, tmp_path):
        ep = _with_video(tmp_path)
        m = MbdfView(str(ep), "ep-000").provided_modalities
        assert MODALITY_CAMERA_CALIBRATION in m and MODALITY_VIDEO in m

    def test_no_camera_no_video(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep", cameras={})
        m = MbdfView(str(ep), "ep-000").provided_modalities
        assert MODALITY_CAMERA_CALIBRATION not in m and MODALITY_VIDEO not in m


class _CalibOp(DemoCheck):
    def requirements(self):
        return AssetRequirements(
            cameras=("cam_high",), modalities=(MODALITY_CAMERA_CALIBRATION,)
        )


class _Episode:
    input_id = "e1"
    episode_id = "e1"
    format = "mbdf"
    _source_view = None

    def __init__(self, view):
        self._view = view


def _run_post(op, episode):
    inst = ResolvedInstance(
        planned=PlannedOperator(instance_id="post", operator_id="CAM-X"),
        info=_info("CAM-X", stage="post_convert", formats=("mbdf",)),
        operator=op,
    )
    reg = ResultRegistry()
    meta = {"plan_id": "p", "version": "1", "purpose": "demo", "mode": "full"}
    head = ChainBuilder().build_episode_chain(
        [inst],
        ConversionHandler(lambda ctx: None),
        reg,
        lambda r, c: r,
        ChainContext(plan_meta=meta),
    )
    head.handle(ChainContext(plan_meta=meta, subject_id="e1", episode=episode))
    return reg.get("episode", "e1", "post")


class TestPostConvertModalityGate:
    def test_missing_required_input_warns_without_verification(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep", cameras={})
        r = _run_post(_CalibOp({}), _Episode(MbdfView(str(ep), "e1")))
        assert (r.execution_status, r.reason_code) == (
            "completed",
            "MISSING_REQUIRED_ASSET",
        )
        assert r.verdict == "warn"
        assert r.evidence["verification_performed"] is False
        assert r.evidence["acceptance_status"] == "incomplete"
        assert (
            r.evidence["inputs"][0]["ref"]["name"]
            == "modality:" + MODALITY_CAMERA_CALIBRATION
        )
        assert r.validate() == []

    def test_calibration_present_runs(self, tmp_path):
        ep = make_mbdf_episode(tmp_path / "ep")
        r = _run_post(_CalibOp({}), _Episode(MbdfView(str(ep), "e1")))
        assert r.execution_status == "completed"
