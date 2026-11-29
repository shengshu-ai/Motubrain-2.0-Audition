# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Multi-rate episodes whose extrinsics are sampled per video frame.

When a camera has a video its extrinsics are bound to the video frame axis
and are not compared with the number of state rows. Without a video they
stay on the state axis.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.cam_geometry import cam003
from audition.operators.cam_geometry import common
from audition.tools import testing

INTRINSIC = [[811.9, 0, 320], [0, 811.9, 240], [0, 0, 1]]


def _ctx(
    tmp_path: pathlib.Path,
    n_state: int = 10,
    n_video: int = 4,
    n_extrinsic: int = 4,
    video: bool = True,
) -> protocols.EvaluationContext:
    ep = testing.make_mbdf_episode(
        tmp_path / "ep",
        n_frames=n_state,
        cameras={"cam_high": {"intrinsic": INTRINSIC}},
    )
    extrinsic = torch.eye(4, dtype=torch.float64).repeat(n_extrinsic, 1, 1)
    extrinsic[:, 2, 3] = 0.3
    torch.save(
        {
            "cam_high": {
                "intrinsic": torch.tensor(INTRINSIC, dtype=torch.float64),
                "extrinsic": extrinsic,
            }
        },
        ep / "camera.pt",
    )
    if video:
        testing.write_test_video(
            ep / "cam_high.mp4", np.zeros((n_video, 48, 64, 3), np.uint8)
        )
    record = protocols.EpisodeRecord(
        input_id="i",
        episode_id="ep",
        uri=str(ep),
        format="mbdf",
        input_digest="d",
    )
    return protocols.EvaluationContext(
        params={"cameras": ["cam_high"]},
        view=view_lib.MbdfView(str(ep), "ep"),
        episode=record,
    )


def test_axis_binds_video_when_present(tmp_path: pathlib.Path) -> None:
    assert common.extrinsic_frame_axis(_ctx(tmp_path), "cam_high") == (
        4,
        "video_frame",
        "video_cam_high",
    )


def test_axis_propagates_dependency_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(status.DependencyMissingError):
        common.extrinsic_frame_axis(ctx, "cam_high")


def test_axis_falls_back_to_state_without_video(
    tmp_path: pathlib.Path,
) -> None:
    ctx = _ctx(tmp_path, n_extrinsic=10, video=False)
    assert common.extrinsic_frame_axis(ctx, "cam_high") == (
        10,
        "state_frame",
        "state",
    )


def test_cam003_accepts_per_video_frame_extrinsics(
    tmp_path: pathlib.Path,
) -> None:
    ctx = _ctx(tmp_path)
    report = cam003.CameraExtrinsicValidityCheck(ctx.params).evaluate(ctx)
    assert (
        report.execution_status == "completed" and report.verdict == "pass"
    ), report.summary


@pytest.mark.parametrize(
    "direction", ["camera_to_mount", "mount_to_camera", "world"]
)
def test_cam003_validates_mount_distance_in_declared_coordinates(
    tmp_path: pathlib.Path, direction: str
) -> None:
    import json

    ctx = _ctx(tmp_path, n_state=4, video=False)
    ep = pathlib.Path(ctx.episode.uri)
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[0, 3] = 0.25
    source, target = "cam_high", "mount"
    quality = {}
    if direction == "mount_to_camera":
        source, target = target, source
        matrix = torch.linalg.inv(matrix)
    if direction == "world":
        # A fixed camera offset on a parent whose world pose moves each frame.
        target = "world"
        parent = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
        parent[:, 0, 3] = torch.arange(4)
        state = torch.load(ep / "state.pt", weights_only=True)
        torch.save({**state, "mount_pose": parent}, ep / "state.pt")
        quality["frame_poses"] = {
            "mount": {
                "key": "mount_pose",
                "maps_from": "mount",
                "maps_to": "world",
            }
        }
        matrix = parent @ matrix
    torch.save(
        {
            "cam_high": {
                "intrinsic": torch.tensor(INTRINSIC),
                "extrinsic": matrix,
            }
        },
        ep / "camera.pt",
    )
    quality["cameras"] = {
        "cam_high": {
            "optical_frame": "cam_high",
            "extrinsic": {
                "mount_parent_frame": "mount",
                "maps_from": source,
                "maps_to": target,
            },
        }
    }
    path = ep / "meta.json"
    metadata = json.loads(path.read_text())
    if direction == "world":
        metadata["signals"].append("mount_pose")
    path.write_text(json.dumps({**metadata, "quality_context": quality}))
    options = {"cam_high": {"distance_max": 0.3}}
    op_type = cam003.CameraExtrinsicValidityCheck
    params = {**ctx.params, "options": options}
    report = op_type(params).evaluate(ctx)
    assert report.verdict == "pass"
    assert report.details["cameras"]["cam_high"][
        "distance_max"
    ] == pytest.approx(0.25)
    options["cam_high"]["distance_max"] = 0.2
    with pytest.raises(status.DataDefectError) as error:
        op_type(params).evaluate(ctx)
    assert error.value.reason_code == "MOUNTING_DISTANCE_EXCEEDED"

    if direction == "world":
        del quality["frame_poses"]
        path.write_text(json.dumps({**metadata, "quality_context": quality}))
        ctx.view = view_lib.MbdfView(str(ep), "ep")
        report = op_type(params).evaluate(ctx)
        assert report.evidence["verification_performed"] is False
        assert (
            "missing pose context"
            in report.details["cameras"]["cam_high"]["mounting_unverified"]
        )


@pytest.mark.parametrize("shape", [(0, 4, 4), (2, 4, 4)])
def test_extrinsic_shape_rejects_empty_or_wrong_length(shape):
    with pytest.raises(status.DataDefectError, match="extrinsics"):
        common.ensure_extrinsic_shape(np.zeros(shape), length=3)
