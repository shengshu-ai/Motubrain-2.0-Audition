# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Modality gating and dependency propagation for CAM-002 and CAM-003.

An episode without any camera calibration leaves the checks unverified
instead of failing them, a named camera that is absent from an existing
calibration stays a data defect, and a missing video decoder propagates as a
dependency error.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.cam_geometry import cam002
from audition.operators.cam_geometry import cam003
from audition.operators.cam_geometry import common
from audition.quality import chain
from audition.quality import plan
from audition.quality import registry
from audition.tools import testing

INTRINSIC = [[811.9, 0, 320], [0, 811.9, 240], [0, 0, 1]]

ALL_CAMERA_OPS = [cam002.CameraFovCheck, cam003.CameraExtrinsicValidityCheck]


class _Episode:
    """Minimal episode record whose converted view is already available."""

    input_id = "e1"
    episode_id = "e1"
    format = "mbdf"
    _source_view = None

    def __init__(self, view: view_lib.MbdfView) -> None:
        self._view = view


def _operator_info(operator_id: str) -> registry.OperatorInfo:
    return registry.OperatorInfo(
        entry_name=operator_id.lower(),
        package="audition",
        cls_path=f"audition.operators.cam_geometry:{operator_id}",
        operator_id=operator_id,
        variant_id="mbdf",
        version="0.1.0",
        supported_formats=("mbdf",),
        scope="episode",
        stage="post_convert",
        aggregates=False,
        cls=object,
    )


def _run_post_convert(
    op: protocols.Operator, episode: _Episode, operator_id: str
) -> reporting.OperatorReport:
    """Runs one operator through the episode chain and returns its report."""
    instance = chain.ResolvedInstance(
        planned=plan.PlannedOperator(
            instance_id="post", operator_id=operator_id
        ),
        info=_operator_info(operator_id),
        operator=op,
    )
    results = chain.ResultRegistry()
    plan_meta = {
        "plan_id": "p",
        "version": "1",
        "purpose": "demo",
        "mode": "full",
    }
    head = chain.ChainBuilder().build_episode_chain(
        [instance],
        chain.ConversionHandler(lambda ctx: None),
        results,
        lambda report, ctx: report,
        chain.ChainContext(plan_meta=plan_meta),
    )
    head.handle(
        chain.ChainContext(
            plan_meta=plan_meta, subject_id="e1", episode=episode
        )
    )
    return results.get("episode", "e1", "post")


def _make_calibrated_episode(
    tmp_path: pathlib.Path, n_frames: int = 10, with_video: bool = True
) -> pathlib.Path:
    ep = testing.make_mbdf_episode(
        tmp_path / "ep",
        n_frames=n_frames,
        cameras={"cam_high": {"intrinsic": INTRINSIC}},
    )
    extrinsic = torch.eye(4, dtype=torch.float64).repeat(n_frames, 1, 1)
    torch.save(
        {
            "cam_high": {
                "intrinsic": torch.tensor(INTRINSIC, dtype=torch.float64),
                "extrinsic": extrinsic,
            }
        },
        ep / "camera.pt",
    )
    if with_video:
        testing.write_test_video(
            ep / "cam_high.mp4", np.zeros((n_frames, 48, 64, 3), np.uint8)
        )
    return ep


class TestRequirementsModalities:
    @pytest.mark.parametrize("op_cls", ALL_CAMERA_OPS)
    def test_op_declares_camera_calibration_modality(
        self, op_cls: type[protocols.Operator]
    ) -> None:
        op = op_cls({})
        requirements = op.requirements()
        assert protocols.MODALITY_CAMERA_CALIBRATION in requirements.modalities
        assert "cam_high" in requirements.cameras


class TestModalityGatingChain:
    @pytest.mark.parametrize("op_cls", ALL_CAMERA_OPS)
    def test_missing_required_calibration_warns_unverified(
        self, tmp_path: pathlib.Path, op_cls: type[protocols.Operator]
    ) -> None:
        # An episode of a dataset that ships no camera calibration at all.
        ep = testing.make_mbdf_episode(
            tmp_path / f"ep_none_{op_cls.operator_id}", cameras={}
        )
        op = op_cls({})
        report = _run_post_convert(
            op,
            _Episode(view_lib.MbdfView(str(ep), "e1")),
            operator_id=op_cls.operator_id,
        )
        assert (report.execution_status, report.reason_code) == (
            "completed",
            "MISSING_REQUIRED_ASSET",
        )
        assert report.verdict == "warn"
        assert report.evidence["verification_performed"] is False
        assert (
            report.evidence["inputs"][0]["ref"]["name"]
            == "modality:" + protocols.MODALITY_CAMERA_CALIBRATION
        )
        assert report.validate() == []

    @pytest.mark.parametrize("op_cls", ALL_CAMERA_OPS)
    def test_named_camera_missing_stays_data_defect(
        self, tmp_path: pathlib.Path, op_cls: type[protocols.Operator]
    ) -> None:
        # The calibration exists for cam_high, but the operator is asked for
        # a camera that is not in it.
        ep = _make_calibrated_episode(
            tmp_path / f"ep_exist_{op_cls.operator_id}"
        )
        view = view_lib.MbdfView(str(ep), "e1")
        record = protocols.EpisodeRecord(
            input_id="i",
            episode_id="e1",
            uri=str(ep),
            format="mbdf",
            input_digest="d",
        )
        ctx = protocols.EvaluationContext(
            params={"cameras": ["cam_missing"]},
            view=view,
            episode=record,
        )
        op = op_cls({"cameras": ["cam_missing"]})
        with pytest.raises(status.DataDefectError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET


class TestDependencyMissingPropagation:
    def test_extrinsic_frame_axis_propagates_dependency_missing(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ep = _make_calibrated_episode(tmp_path / "ep_axis", with_video=True)
        view = view_lib.MbdfView(str(ep), "e1")
        ctx = protocols.EvaluationContext(
            params={"cameras": ["cam_high"]},
            view=view,
            episode=protocols.EpisodeRecord(
                input_id="i",
                episode_id="e1",
                uri=str(ep),
                format="mbdf",
                input_digest="d",
            ),
        )
        monkeypatch.setitem(sys.modules, "av", None)
        with pytest.raises(status.DependencyMissingError):
            common.extrinsic_frame_axis(ctx, "cam_high")
