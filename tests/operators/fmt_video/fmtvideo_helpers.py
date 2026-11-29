# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the converted video artifact audits.

The module builds evaluation contexts on converted episodes and writes
videos that can be truncated to end before their declared frame count.
"""

import pathlib
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view


def post_convert_context(
    episode: pathlib.Path,
    params: dict[str, Any],
    *,
    conversion: reporting.ConversionReport | None = None,
) -> protocols.EvaluationContext:
    """Returns a post-conversion evaluation context for the episode."""
    return protocols.EvaluationContext(
        params=dict(params),
        view=mbdf_view.MbdfView(str(episode), "ep"),
        conversion=conversion,
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(episode),
            format="mbdf",
            input_digest="d",
        ),
    )


def frames(
    n: int, height: int = 32, width: int = 32, seed: int = 0
) -> np.ndarray:
    """Returns random RGB frames."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (n, height, width, 3), dtype=np.uint8)


def write_faststart_video(
    path: pathlib.Path,
    n: int,
    *,
    height: int = 32,
    width: int = 32,
    fps: int = 30,
) -> pathlib.Path:
    """Writes an mp4 whose index precedes the media data (faststart).

    After such a file is truncated, its stream header still declares the
    original frame count, which produces a premature end of stream.
    """
    av = pytest.importorskip("av")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", options={"movflags": "faststart"}) as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"qp": "0"}
        for frame in frames(n, height, width):
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(frame, format="rgb24")
            ):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def truncate(path: pathlib.Path, ratio: float = 0.5) -> pathlib.Path:
    """Cuts a file down to the given share of its size."""
    path = pathlib.Path(path)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * ratio)])
    return path
