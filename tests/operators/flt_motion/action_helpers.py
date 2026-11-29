# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers that build evaluation contexts for the motion operator tests.

The helpers live in a regular module rather than in a conftest file: every
test package would have a conftest of the same name, and those clash when
all tests are collected in one run.
"""

import pathlib

import numpy as np
import torch

from audition import protocols
from audition.formats.mbdf import view as view_lib
from audition.tools import testing


def create_test_episode(
    tmp_path: pathlib.Path, *, signals: dict[str, np.ndarray]
) -> protocols.EvaluationContext:
    """Writes a synthetic episode and returns a context that reads it.

    Args:
        tmp_path: Directory the episode is written to.
        signals: Signal values by key; they are stored as float64 tensors.

    Returns:
        An evaluation context with an episode view and an episode record.
    """
    n_frames = next(iter(signals.values())).shape[0] if signals else 10
    signal_tensors = {
        name: torch.as_tensor(values, dtype=torch.float64)
        for name, values in signals.items()
    }
    episode_dir = testing.make_mbdf_episode(
        tmp_path,
        episode_id="ep_test",
        n_frames=n_frames,
        signals={name: {} for name in signals},
        defects=signal_tensors,
    )
    record = protocols.EpisodeRecord(
        input_id="inp_test",
        episode_id="ep_test",
        uri=str(episode_dir),
        format="mbdf",
        input_digest="digest_test",
    )
    return protocols.EvaluationContext(
        params={},
        view=view_lib.MbdfView(str(episode_dir), "ep_test"),
        episode=record,
    )
