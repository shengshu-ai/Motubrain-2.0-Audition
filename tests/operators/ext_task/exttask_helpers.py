# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the task and sample validity operators."""

import json
import pathlib
import shutil
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing

NS = 1_000_000_000

_EPISODE_ID = "ep_ext"


def build_episode(
    tmp_path: pathlib.Path,
    *,
    n_frames: int = 30,
    fps: float = 10.0,
    signals: dict[str, Any] | None = None,
    quality_context: dict[str, Any] | None = None,
    json_files: dict[str, Any] | None = None,
    timeline: list[int] | bool = True,
    instruction: str = "Pick up the red block",
) -> pathlib.Path:
    """Builds a synthetic MBDF episode.

    Args:
        tmp_path: Directory in which the episode directory is created.
        n_frames: Number of frames of the default signals.
        fps: Frame rate of the generated timeline.
        signals: Extra signals as `{name: array[T, ...]}`.
        quality_context: Value written to `meta["quality_context"]`.
        json_files: Extra files as `{name: content}`. A string is written
            verbatim, anything else is serialized as JSON.
        timeline: True writes an evenly spaced `state` timeline, False
            writes none, and a list is written as the timestamps.
        instruction: Task instruction written to `meta.json`.

    Returns:
        The episode directory.
    """
    extra_signals = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in (signals or {}).items()
    }
    episode_dir = testing.make_mbdf_episode(
        tmp_path / _EPISODE_ID,
        episode_id=_EPISODE_ID,
        n_frames=n_frames,
        instruction=instruction,
        defects=extra_signals or None,
    )
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if extra_signals:
        meta["signals"] = sorted(set(meta["signals"]) | set(extra_signals))
    if quality_context is not None:
        meta["quality_context"] = quality_context
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if timeline is not False:
        if isinstance(timeline, list):
            timestamps = list(timeline)
        else:
            timestamps = [int(i * NS / fps) for i in range(n_frames)]
        write_timeline(episode_dir, "state", timestamps)
    for name, payload in (json_files or {}).items():
        if isinstance(payload, str):
            text = payload
        else:
            text = json.dumps(payload, ensure_ascii=False)
        (episode_dir / name).write_text(text, encoding="utf-8")
    return episode_dir


def write_timeline(
    episode_dir: pathlib.Path, timeline_id: str, timestamps: list[int]
) -> None:
    """Writes `timestamps/<timeline_id>.json` into an episode directory."""
    (episode_dir / "timestamps").mkdir(exist_ok=True)
    (episode_dir / "timestamps" / f"{timeline_id}.json").write_text(
        json.dumps(
            {
                "timeline_id": timeline_id,
                "unit": "ns",
                "timestamp_ns": timestamps,
            }
        ),
        encoding="utf-8",
    )


def ctx_for(
    episode_dir: pathlib.Path, params: dict[str, Any] | None = None
) -> protocols.EvaluationContext:
    """Returns an evaluation context for an episode directory."""
    episode_id = episode_dir.name
    return protocols.EvaluationContext(
        params=dict(params or {}),
        view=mbdf_view.MbdfView(str(episode_dir), episode_id),
        episode=protocols.EpisodeRecord(
            input_id=episode_id,
            episode_id=episode_id,
            uri=str(episode_dir),
            format="mbdf",
            input_digest="d",
        ),
    )


def run(
    operator_class: type[protocols.Operator],
    episode_dir: pathlib.Path,
    params: dict[str, Any] | None = None,
) -> reporting.OperatorReport:
    """Evaluates an operator on an episode directory."""
    params = dict(params or {})
    return operator_class(params).evaluate(ctx_for(episode_dir, params))


def ramp(
    n: int, start_move: int = 0, end_move: int | None = None, dims: int = 3
) -> np.ndarray:
    """Returns a signal that moves at constant speed between two frames.

    The signal advances by one unit per frame inside
    `[start_move, end_move)` and is static everywhere else.
    """
    end_move = n if end_move is None else end_move
    values = np.zeros((n, dims))
    position = 0.0
    for i in range(n):
        if start_move < i <= end_move - 1:
            position += 1.0
        values[i] = position
    return values


def to_mbdf_new_layout(episode_dir: pathlib.Path) -> pathlib.Path:
    """Rewrites an episode into the `mbdf-new` layout.

    In that layout `meta.json` lists neither signals, cameras nor the frame
    count, and the episode has no `timestamps/` directory.
    """
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "signals",
        "cameras",
        "frame_count",
        "signal_specs",
        "timelines",
    ):
        meta.pop(key, None)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(episode_dir / "timestamps", ignore_errors=True)
    return episode_dir
