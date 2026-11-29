# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the `fmt_camera` operators.

Writes timelines and the quality manifest of an episode and builds
evaluation contexts. The helpers live in a module of their own rather than
in the conftest, because conftest modules of different test packages share
one name and would shadow each other when all tests are collected together.
"""

from collections.abc import Callable
import json
import pathlib
from typing import Any

import torch

from audition import protocols
from audition.formats.mbdf import view as view_lib

INTRINSIC = [[811.9, 0.0, 320.0], [0.0, 811.9, 240.0], [0.0, 0.0, 1.0]]

# Signature of the `episode` fixture: builds an episode directory from the
# entries to store in camera.pt.
EpisodeBuilder = Callable[..., pathlib.Path]


def write_timeline(
    ep: pathlib.Path,
    timeline_id: str,
    n: int,
    *,
    t0_ns: int = 0,
    step_ns: int = 33_333_333,
) -> None:
    """Writes a uniformly spaced timeline of `n` timestamps."""
    directory = ep / "timestamps"
    directory.mkdir(exist_ok=True)
    timestamps = [t0_ns + i * step_ns for i in range(n)]
    (directory / f"{timeline_id}.json").write_text(
        json.dumps(
            {
                "timeline_id": timeline_id,
                "clock_id": "test",
                "unit": "ns",
                "timestamp_ns": timestamps,
                "source_index": list(range(n)),
                "is_sensor_timestamp": False,
            }
        ),
        encoding="utf-8",
    )


def write_manifest(
    ep: pathlib.Path, cameras: dict[str, Any] | None, **extra: Any
) -> None:
    """Writes quality_manifest.json with the given camera calibration."""
    body = dict(extra)
    if cameras is not None:
        body["camera_calibration"] = cameras
    (ep / "quality_manifest.json").write_text(
        json.dumps(body), encoding="utf-8"
    )


def make_ctx(
    ep: pathlib.Path, params: dict[str, Any]
) -> protocols.EvaluationContext:
    """Returns an evaluation context for the episode at `ep`."""
    return protocols.EvaluationContext(
        params=params,
        view=view_lib.MbdfView(str(ep), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(ep),
            format="mbdf",
            input_digest="d",
        ),
    )


def k_tensor(t: int | None = None) -> torch.Tensor:
    """Returns valid intrinsics, [3, 3] or repeated to [t, 3, 3]."""
    k = torch.tensor(INTRINSIC, dtype=torch.float64)
    return k if t is None else k.repeat(t, 1, 1)


def eye4(t: int | None = None) -> torch.Tensor:
    """Returns identity extrinsics, [4, 4] or repeated to [t, 4, 4]."""
    identity = torch.eye(4, dtype=torch.float64)
    return identity if t is None else identity.repeat(t, 1, 1)
