# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# operators/flt001/tests/test_flt001_contract.py
"""FLT-001 contract tests (self-verifying, no real-data environment)."""

import pytest

from audition.formats.mbdf.view import MbdfView
from audition.operators.flt_assets.check import AssetIntegrityCheck
from audition.protocols import EpisodeRecord
from audition.protocols import EvaluationContext
from audition.status import DataDefectError
from audition.tools.testing import assert_valid_operator
from audition.tools.testing import make_mbdf_episode


def _ctx(ep, **params):
    base = {
        "required_signals": ["endpose_left", "endpose_right"],
        "required_cameras": ["cam_high"],
        "required_videos": [],
        "required_json_files": [],
    }
    base.update(params)
    return EvaluationContext(
        params=base,
        view=MbdfView(str(ep), "ep"),
        episode=EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(ep),
            format="mbdf",
            input_digest="d",
        ),
    )


class TestContract:
    def test_class_metadata(self):
        assert AssetIntegrityCheck.operator_id == "FLT-001"
        assert AssetIntegrityCheck.variant_id == "mbdf"
        assert AssetIntegrityCheck.version == "0.2.0"
        assert "mbdf" in AssetIntegrityCheck.supported_formats
        assert_valid_operator(AssetIntegrityCheck)

    def test_required_cameras_defaults_to_empty_list(self, tmp_path):
        spec = AssetIntegrityCheck.params_spec()
        cam_spec = spec["properties"]["required_cameras"]
        assert cam_spec["default"] == []

        # Default params require no camera, so a missing camera.pt must not fail
        # because of an implicit cam_high requirement.
        ep = make_mbdf_episode(
            tmp_path / "ep_no_cam", cameras={"cam_high": None}
        )
        ctx = EvaluationContext(
            params={"required_signals": ["endpose_left", "endpose_right"]},
            view=MbdfView(str(ep), "ep"),
            episode=EpisodeRecord(
                input_id="i",
                episode_id="ep",
                uri=str(ep),
                format="mbdf",
                input_digest="d",
            ),
        )
        report = AssetIntegrityCheck(ctx.params).evaluate(ctx)
        assert report.verdict == "pass"

    def test_pass_when_all_assets_present(self, tmp_path):
        ep = make_mbdf_episode(
            tmp_path,
            signals={"endpose_left": {}, "endpose_right": {}},
            cameras={"cam_high": {}},
        )
        ctx = _ctx(ep)
        report = AssetIntegrityCheck(ctx.params).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.validate() == []

    def test_missing_signal_fails_with_description(self, tmp_path):
        ep = make_mbdf_episode(
            tmp_path,
            signals={"endpose_left": {}, "endpose_right": None},
            cameras={"cam_high": {}},
        )
        ctx = _ctx(ep)
        with pytest.raises(DataDefectError) as ei:
            AssetIntegrityCheck(ctx.params).evaluate(ctx)
        assert ei.value.reason_code == "MISSING_REQUIRED_ASSET"
        assert ei.value.observed["missing_signals"] == ["endpose_right"]

    def test_missing_json_reported(self, tmp_path):
        ep = make_mbdf_episode(tmp_path)
        ctx = _ctx(ep, required_json_files=["extra.json"])
        with pytest.raises(DataDefectError) as ei:
            AssetIntegrityCheck(ctx.params).evaluate(ctx)
        assert ei.value.observed["missing_json_files"] == ["extra.json"]
