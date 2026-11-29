# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of ``camera.<name>`` pose signals.

Such a signal is read from the camera extrinsics. Extrinsics declared as
w2c are inverted to obtain c2w poses.
"""

import json
import pathlib

import numpy as np
import pytest
import torch

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.flt_motion import flt007
from audition.tools import testing

N_FRAMES = 30


def _ctx(
    tmp_path: pathlib.Path, c2w: np.ndarray, *, store_w2c: bool
) -> protocols.EvaluationContext:
    """Builds an episode whose camera follows the given c2w poses.

    Args:
        tmp_path: Directory the episode is written below.
        c2w: Camera-to-world poses of shape [T, 4, 4].
        store_w2c: Whether to store the inverse poses and declare the
            extrinsics as w2c.

    Returns:
        An evaluation context that reads the episode.
    """
    episode_dir = testing.make_mbdf_episode(
        tmp_path / "ep",
        n_frames=N_FRAMES,
        cameras={
            "head_right_camera": {
                "intrinsic": [[800, 0, 320], [0, 800, 240], [0, 0, 1]],
                "extrinsic": True,
            }
        },
    )
    extrinsic = np.linalg.inv(c2w) if store_w2c else c2w
    cameras = torch.load(episode_dir / "camera.pt", weights_only=True)
    cameras["head_right_camera"]["extrinsic"] = torch.tensor(
        extrinsic, dtype=torch.float64
    )
    torch.save(cameras, episode_dir / "camera.pt")
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["quality_context"] = {
        "cameras": {
            "head_right_camera": {
                "extrinsic": {
                    "maps_from": "world",
                    "maps_to": "head_right_camera",
                    "convention": "w2c" if store_w2c else "c2w",
                }
            }
        }
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    record = protocols.EpisodeRecord(
        input_id="ep",
        episode_id="ep",
        uri=str(episode_dir),
        format="mbdf",
        input_digest="d",
    )
    return protocols.EvaluationContext(
        params={},
        view=view_lib.MbdfView(str(episode_dir), "ep"),
        episode=record,
    )


def _poses(x_positions: np.ndarray) -> np.ndarray:
    """Returns identity-rotation poses translated along x."""
    poses = np.repeat(np.eye(4)[None], len(x_positions), axis=0)
    poses[:, 0, 3] = x_positions
    return poses


@pytest.mark.parametrize("store_w2c", [True, False])
def test_origin_distance_uses_camera_c2w_translation(
    tmp_path: pathlib.Path, store_w2c: bool
) -> None:
    # The camera origin moves 4 m.
    c2w = _poses(np.linspace(0.0, 4.0, N_FRAMES))
    ctx = _ctx(tmp_path, c2w, store_w2c=store_w2c)
    operator = flt007.CameraOriginDistanceCheck(
        {"signal": "camera.head_right_camera", "max_distance": 3.0}
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        operator.evaluate(ctx)
    assert exc_info.value.reason_code == "CAMERA_ORIGIN_DISTANCE_EXCEEDED"
