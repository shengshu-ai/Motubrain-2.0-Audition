# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CAM-002 with per-frame intrinsics.

Intrinsics of shape [T, 3, 3] are evaluated frame by frame and the worst
frame decides the verdict.
"""

import pathlib

import numpy as np
import pytest
import torch

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.cam_geometry import cam002
from audition.tools import testing


def _ctx(
    tmp_path: pathlib.Path, intrinsics: list[list[list[float]]]
) -> protocols.EvaluationContext:
    ep = testing.make_mbdf_episode(
        tmp_path / "ep",
        n_frames=len(intrinsics),
        cameras={
            "cam": {
                "intrinsic": [[800, 0, 320], [0, 800, 240], [0, 0, 1]],
                "extrinsic": True,
            }
        },
    )
    cameras = torch.load(ep / "camera.pt", weights_only=True)
    cameras["cam"]["intrinsic"] = torch.tensor(
        np.asarray(intrinsics, dtype=np.float64)
    )
    torch.save(cameras, ep / "camera.pt")
    testing.write_test_video(
        ep / "cam.mp4",
        np.zeros((len(intrinsics), 480, 640, 3), dtype=np.uint8),
        fps=30,
    )
    record = protocols.EpisodeRecord(
        input_id="ep",
        episode_id="ep",
        uri=str(ep),
        format="mbdf",
        input_digest="d",
    )
    return protocols.EvaluationContext(
        params={}, view=view_lib.MbdfView(str(ep), "ep"), episode=record
    )


def _intrinsic(focal: float, width: int = 640) -> list[list[float]]:
    return [[focal, 0, width / 2], [0, focal, 240], [0, 0, 1]]


def test_per_frame_intrinsics_pass(tmp_path: pathlib.Path) -> None:
    report = cam002.CameraFovCheck({"cameras": ["cam"]}).evaluate(
        _ctx(tmp_path, [_intrinsic(300), _intrinsic(310)])
    )
    details = report.details["cameras"]["cam"]
    assert report.verdict == "pass" and details["min"] < details["max"]


def test_per_frame_worst_frame_fails(tmp_path: pathlib.Path) -> None:
    # A focal length of 100 px gives a field of view of about 145 degrees.
    with pytest.raises(status.DataDefectError) as exc_info:
        cam002.CameraFovCheck({"cameras": ["cam"]}).evaluate(
            _ctx(tmp_path, [_intrinsic(300), _intrinsic(100)])
        )
    assert exc_info.value.reason_code == "FOV_OUT_OF_BOUNDS"
