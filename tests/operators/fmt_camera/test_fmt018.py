# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-018 (IntrinsicConstructibilityCheck).

Covers the operator contract, the pass cases, every reason code and the
structured handling of defective input.
"""

import pathlib
from typing import Any

import pytest
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_camera import fmt018
from audition.tools import testing
from tests.operators.fmt_camera import fmtcamera_helpers as helpers

Op = fmt018.IntrinsicConstructibilityCheck


def run(ep: pathlib.Path, **params: Any) -> reporting.OperatorReport:
    params.setdefault("cameras", ["cam_a"])
    return Op(params).evaluate(helpers.make_ctx(ep, params))


class TestContract:
    def test_valid_operator(self) -> None:
        testing.assert_valid_operator(Op, {"cameras": ["cam_a"]})
        assert Op.operator_id == "FMT-018"
        assert Op.stage == "post_convert"
        assert Op.scope == "episode"
        assert Op.supported_formats == ("mbdf",)

    def test_cameras_required_no_default(self) -> None:
        spec = Op.params_spec()
        assert "cameras" in spec["required"]
        assert spec["properties"]["cameras"]["minItems"] == 1
        assert "default" not in spec["properties"]["cameras"]
        assert (
            spec["properties"]["require_rectification_model"]["default"]
            == "pinhole"
        )

    def test_requirements_declare_modality(self) -> None:
        requirements = Op({"cameras": ["cam_a", "cam_b"]}).requirements()
        assert requirements.cameras == ("cam_a", "cam_b")
        assert protocols.MODALITY_CAMERA_CALIBRATION in requirements.modalities


class TestPass:
    def test_static_3x3(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        report = run(ep)
        assert report.verdict == "pass"
        assert report.details["cameras"]["cam_a"]["form"] == "static"

    def test_per_frame_t33(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor(7)}})
        report = run(ep)
        assert report.verdict == "pass"
        details = report.details["cameras"]["cam_a"]
        assert details["form"] == "per_frame_constant" and details["shape"] == [
            7,
            3,
            3,
        ]

    def test_per_frame_varying(self, episode: helpers.EpisodeBuilder) -> None:
        k = helpers.k_tensor(4)
        k[:, 0, 0] += torch.arange(4, dtype=torch.float64)
        ep = episode({"cam_a": {"intrinsic": k}})
        assert run(ep).details["cameras"]["cam_a"]["form"] == "per_frame"

    def test_model_check_disabled(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}}, model=None)
        assert run(ep, require_rectification_model="").verdict == "pass"

    def test_multi_camera(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode(
            {
                "cam_a": {"intrinsic": helpers.k_tensor()},
                "cam_b": {"intrinsic": helpers.k_tensor(3)},
            }
        )
        assert run(ep, cameras=["cam_a", "cam_b"]).verdict == "pass"


class TestFail:
    @pytest.mark.parametrize(
        "bad",
        [
            torch.zeros(4, 4),
            torch.zeros(5, 3, 4),
            torch.zeros(9),
            torch.zeros(0, 3, 3),
            torch.zeros(2, 2, 3, 3),
        ],
    )
    def test_invalid_shape(
        self, episode: helpers.EpisodeBuilder, bad: torch.Tensor
    ) -> None:
        ep = episode({"cam_a": {"intrinsic": bad}})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        error = exc_info.value
        assert error.reason_code == fmt018.FMT_INTRINSIC_INVALID_SHAPE
        assert error.observed["cameras"]["cam_a"]["shape"] == list(bad.shape)

    def test_non_tensor_intrinsic_is_structured(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        # MbdfView.load_camera already fails on an entry that is not a
        # tensor, so the payload is unreadable: a structured defect rather
        # than an unhandled crash.
        ep = episode({"cam_a": {"intrinsic": ["a", "b"]}})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_reports_first_bad_camera_and_all_issues(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(
            {
                "cam_a": {"intrinsic": helpers.k_tensor()},
                "cam_b": {"intrinsic": torch.zeros(2, 2)},
            }
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep, cameras=["cam_a", "cam_b"])
        error = exc_info.value
        assert error.reason_code == fmt018.FMT_INTRINSIC_INVALID_SHAPE
        assert set(error.observed["cameras"]) == {"cam_b"}
        assert error.impact["affected_cameras"] == 1

    def test_model_mismatch(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode(
            {"cam_a": {"intrinsic": helpers.k_tensor()}}, model="fisheye"
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        error = exc_info.value
        assert error.reason_code == fmt018.FMT_RECTIFICATION_MODEL_MISMATCH
        assert (
            error.observed["cameras"]["cam_a"]["intrinsic_model"] == "fisheye"
        )

    def test_missing_camera(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep, cameras=["cam_a", "cam_z"])
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_empty_cameras_param(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep, cameras=[])
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET


class TestReview:
    def test_model_undeclared(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}}, model=None)
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == fmt018.INTRINSIC_MODEL_UNDECLARED

    def test_manifest_absent_is_undeclared(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        (ep / "quality_manifest.json").unlink()
        with pytest.raises(status.EvidenceInsufficientError):
            run(ep)

    def test_fail_takes_priority_over_review(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode({"cam_a": {"intrinsic": torch.zeros(4, 4)}}, model=None)
        with pytest.raises(status.DataDefectError):
            run(ep)


class TestDefectiveInput:
    def test_view_none(self) -> None:
        with pytest.raises(status.InfrastructureError):
            Op({"cameras": ["cam_a"]}).evaluate(
                protocols.EvaluationContext(params={"cameras": ["cam_a"]})
            )

    def test_entry_without_intrinsic(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode({"cam_a": {"extrinsic": torch.eye(4)}})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_entry_not_dict(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": torch.zeros(3, 3)})
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_camera_pt_corrupted(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        (ep / "camera.pt").write_bytes(b"not a torch file")
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_manifest_corrupted(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        (ep / "quality_manifest.json").write_text("{bad", encoding="utf-8")
        with pytest.raises(
            (status.DataDefectError, status.EvidenceInsufficientError)
        ):
            run(ep)
