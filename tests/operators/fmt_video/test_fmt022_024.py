# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-022 to FMT-024: audits of converted video artifacts."""

import builtins
import pathlib
from typing import Any

import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_video import fmt022
from audition.operators.fmt_video import fmt023
from audition.operators.fmt_video import fmt024
from audition.tools import testing
from tests.operators.fmt_video import fmtvideo_helpers

pytest.importorskip("av")

CropAudit = fmt022.ImageTransformCropAudit
EofAudit = fmt023.VideoGraphEofConsistencyAudit
AlignmentAudit = fmt024.VideoArtifactFrameAlignmentAudit
ALL_OPERATORS = (CropAudit, EofAudit, AlignmentAudit)


def _episode(
    tmp_path: pathlib.Path,
    videos: dict[str, int],
    height: int = 32,
    width: int = 32,
) -> pathlib.Path:
    """Creates an episode with one video of the given length per camera."""
    episode = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
    for camera, n in videos.items():
        testing.write_test_video(
            episode / f"{camera}.mp4",
            fmtvideo_helpers.frames(n, height, width),
            fps=30,
        )
    return episode


def _conversion(
    params: dict[str, Any] | None = None,
    timelines: dict[str, Any] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
) -> reporting.ConversionReport:
    return reporting.ConversionReport(
        episode_id="ep",
        converter={"converter_id": "fake", "source_format": "fake"},
        params=dict(params or {}),
        execution_status="completed",
        artifacts=list(artifacts or []),
        mapping={"timelines": dict(timelines or {})},
    )


def _run(
    operator_class: type[protocols.Operator],
    episode: pathlib.Path,
    params: dict[str, Any],
    conversion: reporting.ConversionReport | None = None,
) -> reporting.OperatorReport:
    ctx = fmtvideo_helpers.post_convert_context(
        episode, params, conversion=conversion
    )
    return operator_class(ctx.params).evaluate(ctx)


@pytest.mark.parametrize(
    "operator_class,operator_id",
    [
        (CropAudit, "FMT-022"),
        (EofAudit, "FMT-023"),
        (AlignmentAudit, "FMT-024"),
    ],
)
def test_contract(
    operator_class: type[protocols.Operator], operator_id: str
) -> None:
    assert operator_class.operator_id == operator_id
    assert operator_class.stage == "post_convert"
    assert operator_class.supported_formats == ("mbdf",)
    spec = operator_class.params_spec()
    assert "cameras" in spec["required"]
    assert "default" not in spec["properties"]["cameras"]
    testing.assert_valid_operator(operator_class, {"cameras": ["cam_high"]})


@pytest.mark.parametrize("operator_class", ALL_OPERATORS)
def test_missing_cameras_param_and_view(
    operator_class: type[protocols.Operator], tmp_path: pathlib.Path
) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    with pytest.raises(status.InfrastructureError):
        _run(operator_class, episode, {})
    ctx = fmtvideo_helpers.post_convert_context(
        episode, {"cameras": ["cam_high"]}
    )
    ctx.view = None
    with pytest.raises(status.InfrastructureError):
        operator_class(ctx.params).evaluate(ctx)


@pytest.mark.parametrize("operator_class", ALL_OPERATORS)
def test_av_missing_dependency(
    operator_class: type[protocols.Operator],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    real_import = builtins.__import__

    def import_without_av(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "av":
            raise ImportError("no av")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_av)
    with pytest.raises(status.DependencyMissingError):
        _run(operator_class, episode, {"cameras": ["cam_high"]})


def test_022_pass_without_and_with_crop(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    report = _run(CropAudit, episode, {"cameras": ["cam_high"]})
    assert report.verdict == "pass" and report.validate() == []
    assert report.observed["videos"]["cam_high"]["width"] == 32
    crop = {"top": 0.1, "bottom": 0.9, "left": 0.0, "right": 1.0}
    report = _run(
        CropAudit,
        episode,
        {"cameras": ["cam_high"]},
        _conversion({"crop": crop}),
    )
    assert report.verdict == "pass"
    assert report.observed["crops"]["cam_high"]["source"] == "conversion"


@pytest.mark.parametrize(
    "crop",
    [
        {"top": 0.5, "bottom": 0.5, "left": 0.0, "right": 1.0},
        {"cam_high": {"top": 0.0, "bottom": 1.0, "left": 0.8, "right": 0.2}},
        {"top": 1.2, "bottom": 1.5, "left": 0.0, "right": 1.0},
    ],
)
def test_022_empty_crop_fails(
    tmp_path: pathlib.Path, crop: dict[str, Any]
) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(
            CropAudit,
            episode,
            {"cameras": ["cam_high"]},
            _conversion({"crop": crop}),
        )
    assert excinfo.value.reason_code == "FMT_IMAGE_TRANSFORM_EMPTY_CROP"
    problems = excinfo.value.observed["problems"]
    assert problems[0]["kind"] == "empty_crop_region"


def test_022_output_below_min_shape_fails(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(CropAudit, episode, {"cameras": ["cam_high"], "min_width": 64})
    assert excinfo.value.reason_code == "FMT_IMAGE_TRANSFORM_EMPTY_CROP"
    problems = excinfo.value.observed["problems"]
    assert problems[0]["kind"] == "output_too_small"


def test_022_malformed_crop_reviews(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_high": 5})
    with pytest.raises(status.EvidenceInsufficientError):
        _run(
            CropAudit,
            episode,
            {"cameras": ["cam_high"]},
            _conversion({"crop": {"top": "x"}}),
        )


def test_022_missing_and_unreadable_video(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(CropAudit, episode, {"cameras": ["cam_high"]})
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"
    (episode / "cam_high.mp4").write_bytes(b"garbage")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(CropAudit, episode, {"cameras": ["cam_high"]})
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"


def test_023_pass_with_declared_timelines(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 10, "cam_b": 10})
    report = _run(
        EofAudit,
        episode,
        {"cameras": ["cam_a", "cam_b"]},
        _conversion(timelines={"video_cam_a": 10, "video_cam_b": 10}),
    )
    assert report.verdict == "pass" and report.validate() == []
    target = report.observed["targets"]["cam_a"]
    assert target["declared_source"] == "conversion.mapping"


def test_023_pass_header_fallback_multirate(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 10, "cam_b": 12})
    report = _run(EofAudit, episode, {"cameras": ["cam_a", "cam_b"]})
    assert report.verdict == "pass"
    assert report.observed["targets"]["cam_b"]["declared_source"] == "header"


def test_023_declared_mismatch_fails(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 10, "cam_b": 10})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(
            EofAudit,
            episode,
            {"cameras": ["cam_a", "cam_b"]},
            _conversion(timelines={"video_cam_a": 12, "video_cam_b": 10}),
        )
    assert excinfo.value.reason_code == "FMT_GRAPH_TARGET_MISMATCH"
    assert excinfo.value.observed["mismatched"] == ["cam_a"]


def test_023_truncated_target_fails(tmp_path: pathlib.Path) -> None:
    episode = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
    testing.write_test_video(
        episode / "cam_a.mp4", fmtvideo_helpers.frames(30), fps=30
    )
    fmtvideo_helpers.truncate(
        fmtvideo_helpers.write_faststart_video(episode / "cam_b.mp4", 30), 0.5
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(EofAudit, episode, {"cameras": ["cam_a", "cam_b"]})
    assert excinfo.value.reason_code == "FMT_GRAPH_TARGET_MISMATCH"
    target = excinfo.value.observed["targets"]["cam_b"]
    assert target["declared"] == 30 and target["decoded"] < 30
    assert target["error"]


def test_023_garbage_and_missing(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(EofAudit, episode, {"cameras": ["cam_a"]})
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"
    (episode / "cam_a.mp4").write_bytes(b"garbage")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(EofAudit, episode, {"cameras": ["cam_a"]})
    assert excinfo.value.reason_code == "FMT_GRAPH_TARGET_MISMATCH"


def test_024_pass(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 8, "cam_b": 8})
    artifacts = [
        {"path": "cam_a.mp4", "size": 10, "sha256": "a"},
        {"path": "cam_b.mp4", "size": 10, "sha256": "b"},
    ]
    report = _run(
        AlignmentAudit,
        episode,
        {"cameras": ["cam_a", "cam_b"]},
        _conversion(artifacts=artifacts),
    )
    assert report.verdict == "pass" and report.validate() == []
    assert report.observed["frame_counts"] == {"cam_a": 8, "cam_b": 8}


def _alignment_defect_kinds(
    episode: pathlib.Path,
    params: dict[str, Any],
    conversion: reporting.ConversionReport | None = None,
) -> set[str]:
    """Runs FMT-024, expects a defect and returns its problem kinds."""
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(AlignmentAudit, episode, params, conversion)
    assert excinfo.value.reason_code == "FMT_VIDEO_ARTIFACT_ZERO_FRAMES"
    return {problem["kind"] for problem in excinfo.value.observed["problems"]}


def test_024_misaligned_and_tolerance(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 8, "cam_b": 10})
    kinds = _alignment_defect_kinds(episode, {"cameras": ["cam_a", "cam_b"]})
    assert kinds == {"frame_count_misaligned"}
    report = _run(
        AlignmentAudit,
        episode,
        {"cameras": ["cam_a", "cam_b"], "max_frame_diff": 2},
    )
    assert report.verdict == "pass"


def test_024_zero_frames(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 8})
    (episode / "cam_b.mp4").write_bytes(b"")
    kinds = _alignment_defect_kinds(episode, {"cameras": ["cam_a", "cam_b"]})
    assert "zero_frames" in kinds


def test_024_missing_and_duplicate(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 8})
    testing.write_test_video(
        episode / "extra" / "cam_a.mp4", fmtvideo_helpers.frames(8), fps=30
    )
    kinds = _alignment_defect_kinds(episode, {"cameras": ["cam_a", "cam_b"]})
    assert kinds == {"duplicate_video", "missing_video"}


def test_024_artifact_manifest_defects(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path, {"cam_a": 8})
    artifacts = [
        {"path": "cam_a.mp4", "size": 0, "sha256": "a"},
        {"path": "cam_a.mp4", "size": 0, "sha256": "a"},
    ]
    kinds = _alignment_defect_kinds(
        episode, {"cameras": ["cam_a"]}, _conversion(artifacts=artifacts)
    )
    assert kinds == {"duplicate_artifact", "empty_artifact"}


def test_024_video_dirs_ignores_variant_dirs(tmp_path: pathlib.Path) -> None:
    """A bitrate variant in a sibling directory is not a duplicate video."""
    episode = testing.make_mbdf_episode(tmp_path / "ep", n_frames=10)
    testing.write_test_video(
        episode / "raw_video" / "cam_a.mp4",
        fmtvideo_helpers.frames(8),
        fps=30,
    )
    testing.write_test_video(
        episode / "raw_video_low_bitrate" / "cam_a.mp4",
        fmtvideo_helpers.frames(8),
        fps=30,
    )
    kinds = _alignment_defect_kinds(episode, {"cameras": ["cam_a"]})
    assert "duplicate_video" in kinds
    report = _run(
        AlignmentAudit,
        episode,
        {"cameras": ["cam_a"], "video_dirs": ["raw_video"]},
    )
    assert report.verdict == "pass"
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        _run(
            AlignmentAudit, episode, {"cameras": ["cam_a"], "video_dirs": [""]}
        )
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"
    kinds = {problem["kind"] for problem in excinfo.value.observed["problems"]}
    assert kinds == {"missing_video"}
