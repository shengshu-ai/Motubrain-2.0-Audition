# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers of the timeline checks.

Builds minimal MBDF episodes with a `timestamps/` directory under
``tmp_path``.
"""

from collections.abc import Iterable
import json
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing

# Nanoseconds per millisecond.
MS = 1_000_000
# Epoch-domain origin; large enough to show that int64 precision is kept.
T0 = 1_700_000_000_000_000_000


def ts_ms(values_ms: Iterable[float], t0: int = T0) -> list[int]:
    """Converts millisecond offsets to integer epoch nanoseconds."""
    return [int(t0 + round(value * MS)) for value in values_ms]


def write_timeline(
    episode_dir: pathlib.Path,
    timeline_id: str,
    stamps: list[Any],
    *,
    unit: str = "ns",
    declare: bool = True,
    raw: Any = None,
) -> None:
    """Writes a timeline file and optionally declares it in the manifest.

    Args:
        episode_dir: Episode root.
        timeline_id: Timeline to write.
        stamps: Timestamps in `unit`.
        unit: Unit recorded in the file.
        declare: Whether to add the timeline to `quality_manifest.json`.
        raw: Payload written instead of the generated one; a string is
            written as is, anything else as JSON.
    """
    timestamps_dir = episode_dir / "timestamps"
    timestamps_dir.mkdir(exist_ok=True)
    payload = (
        raw
        if raw is not None
        else {
            "timeline_id": timeline_id,
            "clock_id": "test",
            "unit": unit,
            "timestamp_ns": list(stamps),
            "source_index": list(range(len(stamps))),
            "is_sensor_timestamp": False,
        }
    )
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (timestamps_dir / f"{timeline_id}.json").write_text(text, encoding="utf-8")
    if declare:
        manifest_path = episode_dir / "quality_manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        length = len(stamps) if isinstance(stamps, list) else None
        manifest.setdefault("timelines", {})[timeline_id] = {
            "clock_id": "test",
            "length": length,
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def make_ep(
    tmp_path: pathlib.Path,
    *,
    timelines: dict[str, list[Any]] | None = None,
    n_frames: int = 10,
    signals: dict[str, Any] | None = None,
    defects: dict[str, Any] | None = None,
    signal_specs: dict[str, dict[str, Any]] | None = None,
    name: str = "ep",
) -> pathlib.Path:
    """Builds a synthetic MBDF episode with the given timelines.

    Args:
        tmp_path: Directory the episode is created in.
        timelines: Timestamps in nanoseconds by timeline id.
        n_frames: Number of frames of the default signals.
        signals: Signals passed to the episode builder.
        defects: Extra tensors written to the state container.
        signal_specs: Value stored as `signal_specs` in the metadata.
        name: Directory name of the episode.

    Returns:
        The episode root.
    """
    episode_dir = testing.make_mbdf_episode(
        tmp_path / name, n_frames=n_frames, signals=signals, defects=defects
    )
    if signal_specs:
        meta_path = episode_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["signal_specs"] = signal_specs
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    for timeline_id, stamps in (timelines or {}).items():
        write_timeline(episode_dir, timeline_id, stamps)
    return episode_dir


def ctx_for(
    episode_dir: pathlib.Path, params: dict[str, Any]
) -> protocols.EvaluationContext:
    """Returns an evaluation context over the episode."""
    return protocols.EvaluationContext(
        params=params,
        view=mbdf_view.MbdfView(str(episode_dir), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(episode_dir),
            format="mbdf",
            input_digest="d",
        ),
    )


def run(
    operator_class: type[protocols.Operator],
    episode_dir: pathlib.Path,
    **params: Any,
) -> reporting.OperatorReport:
    """Evaluates an operator on the episode with the given parameters."""
    ctx = ctx_for(episode_dir, params)
    return operator_class(params).evaluate(ctx)
