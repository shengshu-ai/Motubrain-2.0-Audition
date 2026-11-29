# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract shared by the video operators.

Covers the operator metadata, the required ``cameras`` parameter, the
declared video modality and the structured errors raised for incomplete
input.
"""

from importlib import metadata
import pathlib
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import status
from audition.operators.ext_video import ext014_freeze
from audition.operators.ext_video import ext015_cadence
from audition.operators.ext_video import ext019_low_visibility
from audition.operators.ext_video import ext040_brightness
from audition.operators.ext_video import ext043_flicker_color
from audition.operators.ext_video import ext044_bitrate
from audition.operators.ext_video import vid002_frame_exposure
from audition.tools import testing
from tests.operators.ext_video import extvideo_helpers

ALL_OPERATORS = (
    ext014_freeze.VideoFreezeCheck,
    ext015_cadence.FrameCadenceCheck,
    ext019_low_visibility.LowVisibilityRunCheck,
    vid002_frame_exposure.FrameExposureCheck,
    ext040_brightness.BrightnessRangeCheck,
    ext043_flicker_color.FlickerColorCastCheck,
    ext044_bitrate.BitrateVolumeCheck,
)
IDS = {
    "EXT-014",
    "EXT-019",
    "VID-002",
    "EXT-015",
    "EXT-040",
    "EXT-043",
    "EXT-044",
}
NO_DECODE = {"EXT-044"}


def _operator_id(operator_class: type[protocols.Operator]) -> str:
    return operator_class.operator_id


def _episode_without_video(tmp_path: pathlib.Path) -> pathlib.Path:
    """Creates an episode that has a video timeline but no video file."""
    return extvideo_helpers.make_episode(
        tmp_path,
        None,
        n_frames=30,
        timestamps_ns=np.arange(30) * 33_333_333,
    )


def test_all_ids_covered_and_entry_points_registered() -> None:
    assert {cls.operator_id for cls in ALL_OPERATORS} == IDS
    registered = {
        entry.value
        for entry in metadata.entry_points(group="audition.operators")
        if entry.value.startswith("audition.operators.ext_video.")
    }
    assert len(registered) == len(ALL_OPERATORS)


@pytest.mark.parametrize("cls", ALL_OPERATORS, ids=_operator_id)
def test_contract_metadata(cls: type[protocols.Operator]) -> None:
    testing.assert_valid_operator(cls, {"cameras": ["cam_high"]})
    assert cls.variant_id == "mbdf" and cls.supported_formats == ("mbdf",)
    assert cls.stage == "post_convert" and cls.scope == "episode"
    spec = cls.params_spec()
    assert "cameras" in spec["required"]
    cameras = spec["properties"]["cameras"]
    assert "default" not in cameras and cameras["minItems"] >= 1
    requirements = cls({"cameras": ["cam_a"]}).requirements()
    assert protocols.MODALITY_VIDEO in requirements.modalities
    assert requirements.videos == ("cam_a",)
    if cls.operator_id == "VID-002":
        assert spec["properties"]["max_frames"]["default"] is None
    elif cls.operator_id not in NO_DECODE:
        assert spec["properties"]["max_frames"]["minimum"] == 0
        assert spec["properties"]["max_frames"]["default"] == 0


@pytest.mark.parametrize("cls", ALL_OPERATORS, ids=_operator_id)
def test_empty_cameras_structured(
    cls: type[protocols.Operator], tmp_path: pathlib.Path
) -> None:
    ctx = extvideo_helpers.make_context(
        _episode_without_video(tmp_path), cameras=[]
    )
    with pytest.raises(status.EvidenceInsufficientError):
        cls(ctx.params).evaluate(ctx)


@pytest.mark.parametrize("cls", ALL_OPERATORS, ids=_operator_id)
def test_view_missing_structured(cls: type[protocols.Operator]) -> None:
    params = {"cameras": ["cam_high"]}
    with pytest.raises(status.EvidenceInsufficientError):
        cls(params).evaluate(
            protocols.EvaluationContext(params=params, view=None)
        )


@pytest.mark.parametrize("cls", ALL_OPERATORS, ids=_operator_id)
def test_missing_video_structured(
    cls: type[protocols.Operator], tmp_path: pathlib.Path
) -> None:
    pytest.importorskip("av")
    ctx = extvideo_helpers.make_context(_episode_without_video(tmp_path))
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        cls(ctx.params).evaluate(ctx)
    assert excinfo.value.reason_code in {
        "EXT_VIDEO_PIXELS_UNAVAILABLE",
        "EXT_VIDEO_CONTAINER_UNREADABLE",
    }


@pytest.mark.parametrize("cls", ALL_OPERATORS, ids=_operator_id)
def test_dependency_missing_propagates(
    cls: type[protocols.Operator],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = extvideo_helpers.make_context(_episode_without_video(tmp_path))

    def raise_missing(*args: Any, **kwargs: Any) -> None:
        raise status.DependencyMissingError("PyAV missing")

    monkeypatch.setattr(ctx.view, "open_video", raise_missing)
    monkeypatch.setattr(ctx.view, "video_info", raise_missing)
    with pytest.raises(status.DependencyMissingError):
        cls(ctx.params).evaluate(ctx)
