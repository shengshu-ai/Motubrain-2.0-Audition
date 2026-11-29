# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-062 (ResolutionConsistencyCheck)."""

import fractions
import json
import pathlib
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.ext_camera import ext062
from audition.operators.ext_camera import reasons
from audition.tools import testing
from tests.operators.ext_camera import extcamera_helpers

av = pytest.importorskip("av")

Op = ext062.ResolutionConsistencyCheck

PARAMS = {"cameras": ["cam"]}
INTRINSIC_64X48 = [[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]]


def _view(
    tmp_path: pathlib.Path,
    *,
    intrinsic: list[list[float]] | None = None,
    calib: dict[str, Any] | None = None,
    video: tuple[int, int, int] | None = (64, 48, 3),
    context: dict[str, Any] | None = None,
) -> view_lib.MbdfView:
    return extcamera_helpers.build_episode(
        tmp_path,
        cameras={
            "cam": {
                "K": intrinsic or INTRINSIC_64X48,
                "calibration": calib or {"intrinsic_model": "pinhole"},
                "context": context or {},
            }
        },
        videos={"cam": video} if video else None,
    )


def _write_tagged_video(
    path: pathlib.Path,
    *,
    rotation: int | None = None,
    sar: fractions.Fraction | None = None,
) -> None:
    """Writes a 64x48 video with a display rotation or sample aspect ratio."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        if rotation is not None:
            stream.set_display_rotation(rotation)
        if sar is not None:
            stream.codec_context.sample_aspect_ratio = sar
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((48, 64, 3), np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_contract_and_modalities() -> None:
    testing.assert_valid_operator(Op, PARAMS)
    modalities = Op(PARAMS).requirements().modalities
    assert (
        protocols.MODALITY_CAMERA_CALIBRATION in modalities
        and protocols.MODALITY_VIDEO in modalities
    )


def test_pass_declared(tmp_path: pathlib.Path) -> None:
    report = extcamera_helpers.run(
        Op,
        _view(
            tmp_path,
            calib={"intrinsic_model": "pinhole", "width": 64, "height": 48},
        ),
        PARAMS,
    )
    assert report.verdict == "pass", report.failures
    assert report.details["cameras"]["cam"]["width"] == 64


def test_pass_undeclared_notes(tmp_path: pathlib.Path) -> None:
    report = extcamera_helpers.run(Op, _view(tmp_path), PARAMS)
    assert report.verdict == "pass"
    assert report.details["cameras"]["cam"]["declared_note"]


def test_mismatch_fail(tmp_path: pathlib.Path) -> None:
    report = extcamera_helpers.run(
        Op,
        _view(tmp_path, context={"width": 128, "height": 96}),
        PARAMS,
    )
    assert (
        report.verdict == "fail"
        and report.reason_code == reasons.EXT_CAMERA_RESOLUTION_MISMATCH
    )


def test_swapped_fail(tmp_path: pathlib.Path) -> None:
    report = extcamera_helpers.run(
        Op,
        _view(
            tmp_path,
            calib={"intrinsic_model": "pinhole", "width": 48, "height": 64},
        ),
        PARAMS,
    )
    assert (
        report.verdict == "fail"
        and report.failures[0].observed["swapped"] is True
    )


def test_principal_out_of_frame(tmp_path: pathlib.Path) -> None:
    intrinsic = [[50.0, 0, 128.0], [0, 50.0, 96.0], [0, 0, 1]]
    report = extcamera_helpers.run(
        Op, _view(tmp_path, intrinsic=intrinsic), PARAMS
    )
    assert (
        report.verdict == "fail"
        and report.reason_code
        == reasons.EXT_CAMERA_PRINCIPAL_POINT_OUT_OF_FRAME
    )


def test_principal_off_center_review(tmp_path: pathlib.Path) -> None:
    intrinsic = [[50.0, 0, 50.0], [0, 50.0, 24.0], [0, 0, 1]]
    report = extcamera_helpers.run(
        Op, _view(tmp_path, intrinsic=intrinsic), PARAMS
    )
    assert (
        report.verdict == "warn"
        and report.reason_code == reasons.EXT_CAMERA_PRINCIPAL_POINT_OFF_CENTER
    )


def test_rotation_tagged_review(tmp_path: pathlib.Path) -> None:
    view = _view(tmp_path, video=None)
    _write_tagged_video(view._root / "cam.mp4", rotation=90)
    report = extcamera_helpers.run(Op, view, PARAMS)
    assert (
        report.verdict == "warn"
        and reasons.EXT_CAMERA_ORIENTATION_TAGGED
        in extcamera_helpers.codes(report)
    )


def test_nonsquare_pixels_review(tmp_path: pathlib.Path) -> None:
    view = _view(tmp_path, video=None)
    _write_tagged_video(view._root / "cam.mp4", sar=fractions.Fraction(4, 3))
    report = extcamera_helpers.run(Op, view, PARAMS)
    if report.details["cameras"]["cam"]["sar"] in (None, "1", "0"):
        pytest.skip("encoder did not write SAR")
    assert (
        report.verdict == "warn"
        and reasons.EXT_CAMERA_PIXEL_ASPECT_NONSQUARE
        in extcamera_helpers.codes(report)
    )


def test_missing_video_for_camera(tmp_path: pathlib.Path) -> None:
    with pytest.raises(status.DataDefectError):
        extcamera_helpers.run(Op, _view(tmp_path, video=None), PARAMS)


def test_missing_camera(tmp_path: pathlib.Path) -> None:
    with pytest.raises(status.DataDefectError):
        extcamera_helpers.run(Op, _view(tmp_path), {"cameras": ["x"]})


def test_compares_source_video_declaration(tmp_path: pathlib.Path) -> None:
    view = _view(tmp_path)
    path = pathlib.Path(view.uri) / "quality_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["videos"] = {"cam": {"width": 128, "height": 48}}
    path.write_text(json.dumps(manifest))
    report = extcamera_helpers.run(Op, view, PARAMS)
    assert report.verdict == "fail"
    assert report.details["cameras"]["cam"]["declared"] == [128, 48]


def test_resized_calibration_with_assumed_basis(tmp_path: pathlib.Path) -> None:
    view = _view(
        tmp_path,
        calib={
            "image_resolution": [64, 48],
            "calibration_resolution": [128, 96],
            "image_geometry": "full_FOV_resize_from_calibration_resolution",
            "resolution_basis": "assumed_from_previous_camera_visualization",
        },
    )
    report = extcamera_helpers.run(Op, view, PARAMS)
    assert report.verdict == "warn"
    assert report.details["cameras"]["cam"][
        "output_to_calibration_size_ratio"
    ] == [0.5, 0.5]
    # The summary describes the finding; the code stays in `reason_code`.
    assert report.reason_code == "EXT_CAMERA_RESIZE_BASIS_ASSUMED"
    assert "calibration size after resizing is assumed" in report.summary
    assert "EXT_CAMERA" not in report.summary
