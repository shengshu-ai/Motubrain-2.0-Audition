# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-053 to EXT-055, the MBDF checks after conversion.

Covers metadata fields (EXT-053), required assets (EXT-054), the capture
baseline (EXT-055).
"""

import json
import pathlib
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import status
from audition.operators.ext_structure import ext053
from audition.operators.ext_structure import ext054
from audition.operators.ext_structure import ext055
from audition.operators.ext_structure import reasons
from audition.tools import testing
from tests.operators.ext_structure import extstruct_helpers

_VIDEO_FPS = 10
_VIDEO_FRAMES = 12


@pytest.mark.parametrize(
    "cls,params",
    [
        (
            ext053.MetadataFieldCompletenessCheck,
            {"required_fields": ["episode_id"]},
        ),
        (
            ext054.RequiredAssetManifestCheck,
            {"required_assets": ["meta.json"]},
        ),
        (ext055.CaptureBaselineCheck, {"cameras": ["cam_high"]}),
    ],
)
def test_contracts(
    cls: type[protocols.Operator], params: dict[str, Any]
) -> None:
    testing.assert_valid_operator(cls, params)
    assert cls.stage == "post_convert" and cls.supported_formats == ("mbdf",)
    spec = cls.params_spec()
    assert set(params) <= set(spec["required"])
    # Mandatory parameters have no default.
    for key in spec["required"]:
        assert "default" not in spec["properties"][key]


def test_055_cameras_required_no_default() -> None:
    cameras_spec = ext055.CaptureBaselineCheck.params_spec()["properties"][
        "cameras"
    ]
    assert cameras_spec["minItems"] == 1 and "default" not in cameras_spec
    operator = ext055.CaptureBaselineCheck({"cameras": ["c"]})
    assert protocols.MODALITY_VIDEO in operator.requirements().modalities


def _meta_ep(tmp_path: pathlib.Path) -> pathlib.Path:
    return extstruct_helpers.make_mbdf(
        tmp_path / "ep",
        meta_extra={
            "device": {"id": "rig-7"},
            "capture_time": "2026-09-01T10:00:00Z",
            "config_version": "",
            "calibration": None,
        },
        manifest={"source": {"uri": "/x.mcap", "converter_version": "0.1.0"}},
    )


def test_053_pass(tmp_path: pathlib.Path) -> None:
    ep = _meta_ep(tmp_path)
    report = extstruct_helpers.run(
        ext053.MetadataFieldCompletenessCheck,
        {
            "required_fields": [
                "episode_id",
                "device.id",
                "capture_time",
                "quality_manifest.json:source.uri",
            ]
        },
        extstruct_helpers.post_ctx({}, ep),
    )
    assert report.verdict == "pass" and len(report.observed["present"]) == 4


def test_053_missing_fail_and_review(tmp_path: pathlib.Path) -> None:
    ep = _meta_ep(tmp_path)
    params = {
        "required_fields": [
            "episode_id",
            "config_version",
            "calibration",
            "operator",
            "quality_manifest.json:source.preset",
            "other.json:x",
        ]
    }
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext053.MetadataFieldCompletenessCheck,
            params,
            extstruct_helpers.post_ctx({}, ep),
        )
    assert excinfo.value.reason_code == reasons.EXT_META_FIELD_MISSING
    causes = {
        entry["field"]: entry["cause"]
        for entry in excinfo.value.observed["missing"]
    }
    assert causes == {
        "config_version": "empty",
        "calibration": "empty",
        "operator": "absent",
        "quality_manifest.json:source.preset": "absent",
        "other.json:x": "file missing",
    }
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        extstruct_helpers.run(
            ext053.MetadataFieldCompletenessCheck,
            {**params, "missing_verdict": "warn"},
            extstruct_helpers.post_ctx({}, ep),
        )
    assert excinfo.value.reason_code == reasons.EXT_META_FIELD_MISSING


def test_053_corrupt_side_file(tmp_path: pathlib.Path) -> None:
    ep = _meta_ep(tmp_path)
    (ep / "quality_manifest.json").write_text("{bad", "utf-8")
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext053.MetadataFieldCompletenessCheck,
            {"required_fields": ["quality_manifest.json:source.uri"]},
            extstruct_helpers.post_ctx({}, ep),
        )
    assert excinfo.value.reason_code == "DATA_DEFECT"
    assert excinfo.value.observed["file"] == "quality_manifest.json"
    assert excinfo.value.observed["problem"].startswith("corrupt")


def test_054_pass_and_extra_files_ok(tmp_path: pathlib.Path) -> None:
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep")
    (ep / "timestamps").mkdir()
    (ep / "timestamps" / "a.json").write_text("{}", "utf-8")
    (ep / "notes.txt").write_text("extra", "utf-8")
    report = extstruct_helpers.run(
        ext054.RequiredAssetManifestCheck,
        {
            "required_assets": [
                "meta.json",
                "camera.pt",
                {
                    "name": "timelines",
                    "pattern": "timestamps/*.json",
                    "min_count": 1,
                },
            ]
        },
        extstruct_helpers.post_ctx({}, ep),
    )
    assert report.verdict == "pass" and report.observed["extra_count"] >= 1


def test_054_missing_count_and_empty(tmp_path: pathlib.Path) -> None:
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep")
    (ep / "calib.yaml").write_bytes(b"")
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext054.RequiredAssetManifestCheck,
            {
                "required_assets": [
                    {"name": "videos", "pattern": "*.mp4", "min_count": 2},
                    {"name": "calibration", "pattern": "calib.yaml"},
                    "state.pt",
                ]
            },
            extstruct_helpers.post_ctx({}, ep),
        )
    # An existing empty file must not be downgraded like an absent file.
    assert excinfo.value.reason_code == "DATA_DEFECT"
    missing = {
        entry["name"]: entry for entry in excinfo.value.observed["missing"]
    }
    assert set(missing) == {"videos", "calibration"}
    assert missing["calibration"]["empty_files"] == ["calib.yaml"]
    report = extstruct_helpers.run(
        ext054.RequiredAssetManifestCheck,
        {
            "required_assets": [
                {
                    "name": "calibration",
                    "pattern": "calib.yaml",
                    "allow_empty": True,
                }
            ]
        },
        extstruct_helpers.post_ctx({}, ep),
    )
    assert report.verdict == "pass"


def test_054_no_substitution(tmp_path: pathlib.Path) -> None:
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep")
    (ep / "camera_backup.pt").write_bytes(b"x")
    (ep / "camera.pt").unlink()
    with pytest.raises(status.DataDefectError):
        extstruct_helpers.run(
            ext054.RequiredAssetManifestCheck,
            {"required_assets": ["camera.pt"]},
            extstruct_helpers.post_ctx({}, ep),
        )


def test_054_bad_param_structure(tmp_path: pathlib.Path) -> None:
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep")
    with pytest.raises(status.InfrastructureError):
        extstruct_helpers.run(
            ext054.RequiredAssetManifestCheck,
            {"required_assets": [{"name": "x"}]},
            extstruct_helpers.post_ctx({}, ep),
        )
    with pytest.raises(status.InfrastructureError):
        extstruct_helpers.run(
            ext054.RequiredAssetManifestCheck,
            {"required_assets": [{"pattern": "a", "min_count": 0}]},
            extstruct_helpers.post_ctx({}, ep),
        )


def _video_ep(
    tmp_path: pathlib.Path,
    *,
    manifest: dict[str, Any] | None = None,
    timeline: list[int] | None = None,
) -> pathlib.Path:
    pytest.importorskip("av")
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep", manifest=manifest)
    testing.write_test_video(
        ep / "cam_high.mp4",
        np.zeros((_VIDEO_FRAMES, 32, 48, 3), dtype=np.uint8),
        fps=_VIDEO_FPS,
    )
    if timeline is not None:
        (ep / "timestamps").mkdir(exist_ok=True)
        (ep / "timestamps" / "video_cam_high.json").write_text(
            json.dumps(
                {"timeline_id": "video_cam_high", "timestamp_ns": timeline}
            ),
            "utf-8",
        )
    return ep


def test_055_pass_params(tmp_path: pathlib.Path) -> None:
    ep = _video_ep(tmp_path)
    info = ext055.probe_video(ep / "cam_high.mp4")
    report = extstruct_helpers.run(
        ext055.CaptureBaselineCheck,
        {
            "cameras": ["cam_high"],
            "codecs": [info["codec"]],
            "pix_fmts": [info["pix_fmt"]],
            "fps": 10,
            "width": 48,
            "height": 32,
        },
        extstruct_helpers.post_ctx({}, ep),
    )
    assert report.verdict == "pass"
    assert report.observed["cameras"]["cam_high"]["video"]["width"] == 48


def test_055_mismatch_params(tmp_path: pathlib.Path) -> None:
    ep = _video_ep(tmp_path)
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {
                "cameras": ["cam_high"],
                "codecs": ["prores"],
                "fps": 30,
                "width": 48,
            },
            extstruct_helpers.post_ctx({}, ep),
        )
    assert excinfo.value.reason_code == reasons.EXT_BASELINE_MISMATCH
    keys = {entry["key"] for entry in excinfo.value.observed["mismatches"]}
    assert keys == {"codec", "fps"}


def test_055_metadata_and_timeline(tmp_path: pathlib.Path) -> None:
    ep = _video_ep(
        tmp_path,
        manifest={"videos": {"cam_high": {"width": 64, "fps": 10}}},
        timeline=[i * 100_000_000 for i in range(12)],
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"]},
            extstruct_helpers.post_ctx({}, ep),
        )
    mismatches = excinfo.value.observed["mismatches"]
    assert [(entry["source"], entry["key"]) for entry in mismatches] == [
        ("metadata", "width")
    ]
    # The timeline gives an actual sampling rate of 20 Hz, which differs
    # from the protocol rate of 10 fps. The container rate is still 10.
    fast_ep = _video_ep(
        tmp_path / "b", timeline=[i * 50_000_000 for i in range(12)]
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "fps": 10},
            extstruct_helpers.post_ctx({}, fast_ep),
        )
    info = excinfo.value.observed["cameras"]["cam_high"]["video"]
    assert info["fps_source"] == "timeline" and round(info["fps"]) == 20
    assert round(info["fps_container"]) == 10
    # With rate_source=container the container rate is compared, which
    # passes.
    assert (
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "fps": 10, "rate_source": "container"},
            extstruct_helpers.post_ctx({}, fast_ep),
        ).verdict
        == "pass"
    )
    # With check_container_rate a container rate that disagrees with the
    # timeline fails.
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "check_container_rate": True},
            extstruct_helpers.post_ctx({}, fast_ep),
        )
    assert excinfo.value.observed["mismatches"][0]["key"] == "fps_container"
    consistent_ep = _video_ep(
        tmp_path / "c", timeline=[i * 100_000_000 for i in range(12)]
    )
    assert (
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "check_container_rate": True},
            extstruct_helpers.post_ctx({}, consistent_ep),
        ).verdict
        == "pass"
    )


def test_055_undeclared_downsampling(tmp_path: pathlib.Path) -> None:
    ep = _video_ep(tmp_path)
    with pytest.raises(status.DataDefectError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "native_fps": 30},
            extstruct_helpers.post_ctx({}, ep),
        )
    assert (
        excinfo.value.reason_code
        == reasons.EXT_BASELINE_UNDECLARED_DOWNSAMPLING
    )
    declared_ep = _video_ep(
        tmp_path / "b",
        manifest={"downsampling": {"method": "drop", "from": 30}},
    )
    report = extstruct_helpers.run(
        ext055.CaptureBaselineCheck,
        {"cameras": ["cam_high"], "native_fps": 30},
        extstruct_helpers.post_ctx({}, declared_ep),
    )
    assert report.verdict == "pass"


def test_055_no_baseline_review_and_absent_camera(
    tmp_path: pathlib.Path,
) -> None:
    ep = _video_ep(tmp_path)
    with pytest.raises(status.EvidenceInsufficientError):
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"]},
            extstruct_helpers.post_ctx({}, ep),
        )
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high", "cam_wrist"], "fps": 10},
            extstruct_helpers.post_ctx({}, ep),
        )
    assert excinfo.value.observed["absent"] == ["cam_wrist"]


def test_055_corrupt_video_review(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("av")
    ep = extstruct_helpers.make_mbdf(tmp_path / "ep")
    (ep / "cam_high.mp4").write_bytes(b"not a video")
    with pytest.raises(status.EvidenceInsufficientError):
        extstruct_helpers.run(
            ext055.CaptureBaselineCheck,
            {"cameras": ["cam_high"], "fps": 10},
            extstruct_helpers.post_ctx({}, ep),
        )
