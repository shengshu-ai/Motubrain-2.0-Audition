# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the video audit operators.

The module has a name of its own so that it cannot be confused with the
helper modules of other test packages.
"""

from collections.abc import Sequence
import json
import pathlib
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing

HEIGHT, WIDTH = 48, 64
CAMERA = "cam_high"


def noise_frames(
    n: int, seed: int = 0, height: int = HEIGHT, width: int = WIDTH
) -> np.ndarray:
    """Returns grey noise frames.

    The three channels are equal so that chroma subsampling in the encoder
    does not change the luma.
    """
    rng = np.random.default_rng(seed)
    grey = rng.integers(30, 220, size=(n, height, width), dtype=np.uint8)
    return np.repeat(grey[..., None], 3, axis=-1)


def flat_frames(
    n: int, value: int = 128, height: int = HEIGHT, width: int = WIDTH
) -> np.ndarray:
    """Returns frames filled with one grey value."""
    return np.full((n, height, width, 3), value, dtype=np.uint8)


def make_episode(
    tmp_path: pathlib.Path,
    frames: np.ndarray | None = None,
    *,
    fps: int = 30,
    timestamps_ns: Sequence[float] | None = None,
    n_frames: int | None = None,
) -> pathlib.Path:
    """Creates an episode with one camera and, optionally, its video.

    Args:
        tmp_path: Directory in which the episode is created.
        frames: Frames of the camera video; None writes no video.
        fps: Frame rate of the video.
        timestamps_ns: Timeline of the video; None writes no timeline.
        n_frames: Frame count of the episode signals.

    Returns:
        The episode directory.
    """
    episode = testing.make_mbdf_episode(
        tmp_path / "ep",
        cameras={CAMERA: {}},
        n_frames=n_frames or 120,
    )
    if frames is not None:
        testing.write_test_video(episode / f"{CAMERA}.mp4", frames, fps=fps)
    if timestamps_ns is not None:
        (episode / "timestamps").mkdir(exist_ok=True)
        (episode / "timestamps" / f"video_{CAMERA}.json").write_text(
            json.dumps(
                {
                    "timeline_id": f"video_{CAMERA}",
                    "clock_id": "test",
                    "unit": "ns",
                    "timestamp_ns": [int(t) for t in timestamps_ns],
                }
            ),
            encoding="utf-8",
        )
    return episode


def make_context(
    episode: pathlib.Path, **params: Any
) -> protocols.EvaluationContext:
    """Returns an evaluation context for the episode and the parameters."""
    merged = {"cameras": [CAMERA]}
    merged.update(params)
    return protocols.EvaluationContext(
        params=merged,
        view=mbdf_view.MbdfView(str(episode), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(episode),
            format="mbdf",
            input_digest="d",
        ),
    )


def run_operator(
    operator_class: type[protocols.Operator],
    episode: pathlib.Path,
    **params: Any,
) -> reporting.OperatorReport:
    """Evaluates an operator on the episode and validates the report."""
    ctx = make_context(episode, **params)
    report = operator_class(ctx.params).evaluate(ctx)
    assert report.validate() == [], report.validate()
    return report


def reasons_of(report: reporting.OperatorReport) -> set[str]:
    """Returns the reason codes of the failures of a report."""
    return {failure.reason_code for failure in report.failures}
