# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for CAM-001 (CameraIntrinsicValidityCheck)."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.cam_intrinsics import check
from audition.tools import testing

Op = check.CameraIntrinsicValidityCheck

VALID_INTRINSIC = [[811.9, 0, 320], [0, 811.9, 240], [0, 0, 1]]


def make_ctx(
    tmp_path: pathlib.Path,
    cameras: dict[str, Any],
    with_video: bool = False,
    video_dims: tuple[int, int] = (640, 480),
    declare_model: bool = True,
) -> tuple[protocols.EvaluationContext, pathlib.Path]:
    ep = testing.make_mbdf_episode(tmp_path, cameras=cameras)
    if with_video:
        width, height = video_dims
        for camera in cameras:
            frames = np.zeros((10, height, width, 3), dtype=np.uint8)
            testing.write_test_video(ep / f"{camera}.mp4", frames, fps=30)
    if declare_model:
        manifest = {
            "camera_calibration": {
                camera: {
                    "intrinsic_model": "pinhole",
                    "distortion_model": "none",
                }
                for camera in cameras
            }
        }
        (ep / "quality_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    else:
        (ep / "quality_manifest.json").unlink(missing_ok=True)
    ctx = protocols.EvaluationContext(
        params={"cameras": list(cameras)},
        view=view_lib.MbdfView(str(ep), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(ep),
            format="mbdf",
            input_digest="d",
        ),
    )
    return ctx, ep


def write_calibration(ep: pathlib.Path, calibration: dict[str, Any]) -> None:
    """Declares the calibration of cam_high in the quality manifest."""
    (ep / "quality_manifest.json").write_text(
        json.dumps({"camera_calibration": {"cam_high": calibration}}),
        encoding="utf-8",
    )


class TestContract:
    def test_class_metadata(self) -> None:
        assert Op.operator_id == "CAM-001"
        assert Op.variant_id == "mbdf"
        assert Op.version == "0.3.1"
        testing.assert_valid_operator(Op, {"cameras": ["cam_high"]})

    def test_params_spec_requires_cameras(self) -> None:
        """The spec makes `cameras` required, non-empty and without default."""
        spec = Op.params_spec()
        assert "cameras" in spec.get("required", [])
        assert "default" not in spec["properties"]["cameras"]
        assert spec["properties"]["cameras"].get("minItems") == 1

    def test_requirements_without_cameras_has_no_fallback(self) -> None:
        """Without `cameras` there is no default camera to fall back to."""
        op = Op({})
        requirements = op.requirements()
        assert requirements.cameras == ()

    def test_evaluate_without_cameras_raises_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A missing or empty `cameras` is a MISSING_REQUIRED_ASSET defect."""
        ctx, _ = make_ctx(tmp_path, {"cam_high": {}})
        op = Op({})
        with pytest.raises(status.DataDefectError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"

    def test_valid_intrinsic_passes(self, tmp_path: pathlib.Path) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=True,
        )
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.observed["cam_high"]["fx"]["value"] == 811.9
        assert "cam_high" in report.details["cameras"]
        assert report.validate() == []

    def test_valid_intrinsic_without_video_passes(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Without a video the principal point check is skipped."""
        ctx, _ = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=False,
        )
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.observed["cam_high"]["fx"]["value"] == 811.9
        assert report.validate() == []

    def test_negative_fx_fails_with_quantified_description(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {
                "cam_high": {
                    "intrinsic": [[-3.2, 0, 320], [0, 811.9, 240], [0, 0, 1]]
                }
            },
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        error = exc_info.value
        assert error.reason_code == "FOCAL_NON_POSITIVE"
        assert error.observed["fx"] == {"value": -3.2, "unit": "px"}
        assert error.thresholds["fx"] == {
            "operator": ">",
            "value": 0,
            "unit": "px",
        }
        assert error.impact["ratio"] == 1.0

    def test_non_finite_fails(self, tmp_path: pathlib.Path) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {
                "cam_high": {
                    "intrinsic": [
                        [float("nan"), 0, 320],
                        [0, 811.9, 240],
                        [0, 0, 1],
                    ]
                }
            },
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert exc_info.value.reason_code == "NON_FINITE_INTRINSIC"

    def test_missing_camera(self, tmp_path: pathlib.Path) -> None:
        ctx, _ = make_ctx(tmp_path, {"cam_high": {}})
        op = Op({"cameras": ["cam_high", "cam_wrist"]})
        with pytest.raises(status.DataDefectError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"
        assert exc_info.value.observed["missing_cameras"] == ["cam_wrist"]

    def test_focal_ratio_out_of_bounds_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {
                "cam_high": {
                    "intrinsic": [[200.0, 0, 320], [0, 800.0, 240], [0, 0, 1]]
                }
            },
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert exc_info.value.reason_code == "FOCAL_RATIO_INVALID"

    def test_last_row_invalid_fails(self, tmp_path: pathlib.Path) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {
                "cam_high": {
                    "intrinsic": [
                        [811.9, 0, 320],
                        [0, 811.9, 240],
                        [0.05, 0, 1],
                    ]
                }
            },
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert exc_info.value.reason_code == "INTRINSIC_LAST_ROW_INVALID"

    def test_principal_point_invalid_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {
                "cam_high": {
                    "intrinsic": [[811.9, 0, 100], [0, 811.9, 240], [0, 0, 1]]
                }
            },
            with_video=True,
            video_dims=(640, 480),
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op(
                {"cameras": ["cam_high"], "enforce_centered_principal": True}
            ).evaluate(ctx)
        assert exc_info.value.reason_code == "PRINCIPAL_POINT_INVALID"

    def test_distortion_non_finite_fails(self, tmp_path: pathlib.Path) -> None:
        ctx, ep = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            declare_model=False,
        )
        write_calibration(
            ep,
            {
                "intrinsic_model": "pinhole",
                "distortion_model": "plumb_bob",
                "D": [float("nan"), 0.0, 0.0, 0.0],
            },
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert exc_info.value.reason_code == "DISTORTION_INVALID"

    def test_requirements_modality_calibration(self) -> None:
        op = Op({"cameras": ["cam_high"]})
        requirements = op.requirements()
        assert protocols.MODALITY_CAMERA_CALIBRATION in requirements.modalities
        assert requirements.cameras == ("cam_high",)

    def test_dependency_missing_error_propagates(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=True,
        )

        def mock_video_info(camera: str) -> dict[str, Any]:
            raise status.DependencyMissingError("PyAV missing")

        monkeypatch.setattr(ctx.view, "video_info", mock_video_info)
        with pytest.raises(status.DependencyMissingError):
            Op({"cameras": ["cam_high"]}).evaluate(ctx)

    def test_per_frame_intrinsics_support(self, tmp_path: pathlib.Path) -> None:
        per_frame = np.tile(np.array(VALID_INTRINSIC, dtype=float), (5, 1, 1))
        ctx, ep = make_ctx(tmp_path, {"cam_high": {}}, with_video=True)
        torch.save(
            {"cam_high": {"intrinsic": torch.tensor(per_frame)}},
            ep / "camera.pt",
        )
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        details = report.details["cameras"]["cam_high"]
        assert details["shape"] == [5, 3, 3]
        assert details["first_invalid_frames"] == []

    def test_per_frame_intrinsics_last_row_detection(
        self, tmp_path: pathlib.Path
    ) -> None:
        per_frame = np.tile(np.array(VALID_INTRINSIC, dtype=float), (5, 1, 1))
        # Frame 3 gets the last row [0, 0, 0.5].
        per_frame[3, 2, 2] = 0.5
        ctx, ep = make_ctx(tmp_path, {"cam_high": {}}, with_video=True)
        torch.save(
            {"cam_high": {"intrinsic": torch.tensor(per_frame)}},
            ep / "camera.pt",
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert exc_info.value.reason_code == "INTRINSIC_LAST_ROW_INVALID"
        assert exc_info.value.observed["first_invalid_frames"] == [3]

    def test_undeclared_intrinsic_model_returns_review(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx, _ = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=True,
            declare_model=False,
        )
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "warn",
        )
        assert report.disposition == "warn"
        assert report.reason_code == "INTRINSIC_MODEL_UNDECLARED"
        assert (
            "cam_high: output intrinsic model undeclared"
            in report.details["review_reasons"]
        )
        assert reporting.verification_status(report) == "partial"
        assert report.validate() == []

    def test_distortion_model_alone_is_not_intrinsic_model(
        self, tmp_path: pathlib.Path
    ) -> None:
        # Only `intrinsic_model` declares the intrinsic model; the name of a
        # distortion model must not be taken for it.
        ctx, ep = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=True,
            declare_model=False,
        )
        write_calibration(ep, {"distortion_model": "none"})
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert report.reason_code == "INTRINSIC_MODEL_UNDECLARED"

    def test_distortion_bounds_unavailable_returns_review(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx, ep = make_ctx(
            tmp_path,
            {"cam_high": {"intrinsic": VALID_INTRINSIC}},
            with_video=True,
            declare_model=False,
        )
        write_calibration(
            ep,
            {
                "intrinsic_model": "radtan",
                "distortion_model": "radtan",
                "D": [0.01, -0.005, 0.0, 0.0],
            },
        )
        report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "warn",
        )
        assert report.disposition == "warn"
        assert report.reason_code == "DISTORTION_BOUNDS_UNAVAILABLE"
        assert (
            "cam_high: distortion bounds unavailable"
            in report.details["review_reasons"]
        )
        assert report.validate() == []


def test_declared_focal_ratio_tightens_numeric_check(
    tmp_path: pathlib.Path,
) -> None:
    ctx, _ = make_ctx(
        tmp_path,
        {
            "cam_high": {
                "intrinsic": [
                    [840.0, 0.0, 320.0],
                    [0.0, 800.0, 240.0],
                    [0.0, 0.0, 1.0],
                ]
            }
        },
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        Op(
            {"cameras": ["cam_high"], "focal_ratio_bounds": [0.99, 1.01]}
        ).evaluate(ctx)
    assert exc_info.value.reason_code == "FOCAL_RATIO_INVALID"


def test_off_center_principal_point_is_candidate_without_crop_reference(
    tmp_path: pathlib.Path,
) -> None:
    ctx, _ = make_ctx(
        tmp_path,
        {
            "cam_high": {
                "intrinsic": [
                    [800.0, 0.0, 100.0],
                    [0.0, 800.0, 240.0],
                    [0.0, 0.0, 1.0],
                ]
            }
        },
        with_video=True,
    )
    report = Op({"cameras": ["cam_high"]}).evaluate(ctx)
    assert report.verdict == "warn"
    assert report.validate() == []


def test_bare_coefficients_use_named_model_bounds(tmp_path):
    ctx, ep = make_ctx(
        tmp_path, {"cam_high": {"intrinsic": VALID_INTRINSIC}}, with_video=True
    )
    write_calibration(
        ep,
        {
            "intrinsic_model": "pinhole",
            "distortion_model": "radtan",
            "distortion": [0.05, 0.01],
        },
    )
    with pytest.raises(status.DataDefectError, match="outside"):
        Op(
            {
                "cameras": ["cam_high"],
                "distortion_bounds": {"radtan": {"min": -0.02, "max": 0.02}},
            }
        ).evaluate(ctx)


@pytest.mark.parametrize(
    "native_distortion", [[0.1], {"model": "wide", "coefficients": [0.1]}]
)
def test_manifest_model_selects_bounds_with_native_coefficients(
    tmp_path, native_distortion
):
    ctx, ep = make_ctx(
        tmp_path, {"cam_high": {"intrinsic": VALID_INTRINSIC}}, with_video=True
    )
    path = ep / "meta.json"
    meta = json.loads(path.read_text())
    meta["resolved_config"] = {
        "camera_calibration": {
            "cameras": {
                "cam_high": {"model": "wide", "distortion": native_distortion}
            }
        }
    }
    path.write_text(json.dumps(meta))
    write_calibration(ep, {"intrinsic_model": "pinhole", "model": "narrow"})
    with pytest.raises(status.DataDefectError, match="outside"):
        Op(
            {
                "cameras": ["cam_high"],
                "distortion_bounds": {
                    "wide": {"min": -1, "max": 1},
                    "narrow": {"min": -0.01, "max": 0.01},
                },
            }
        ).evaluate(ctx)


@pytest.mark.parametrize(
    "nested",
    [{"coefficients": [0.2]}, {"model": "wide", "coefficients": [0.2]}],
)
def test_manifest_coefficient_mapping_uses_most_specific_model(
    tmp_path, nested
):
    ctx, ep = make_ctx(
        tmp_path, {"cam_high": {"intrinsic": VALID_INTRINSIC}}, with_video=True
    )
    path = ep / "meta.json"
    meta = json.loads(path.read_text())
    meta["resolved_config"] = {
        "camera_calibration": {
            "cameras": {"cam_high": {"model": "native", "distortion": [0.1]}}
        }
    }
    path.write_text(json.dumps(meta))
    write_calibration(
        ep,
        {
            "intrinsic_model": "pinhole",
            "model": "manifest",
            "distortion": nested,
        },
    )
    op = Op(
        {
            "cameras": ["cam_high"],
            "distortion_bounds": {
                "manifest": {"min": -0.15, "max": 0.15},
                "wide": {"min": -1, "max": 1},
            },
        }
    )
    if "model" in nested:
        assert op.evaluate(ctx).verdict == "pass"
    else:
        with pytest.raises(status.DataDefectError, match="outside"):
            op.evaluate(ctx)
