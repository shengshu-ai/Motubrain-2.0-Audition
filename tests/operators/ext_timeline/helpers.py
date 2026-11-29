# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the timeline operators.

Builds MBDF episodes with timeline files in a temporary directory and
evaluates an operator on them.
"""

from collections.abc import Sequence
import json
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing

_NS_PER_MS = 1_000_000
# Epoch-domain origin, so that the tests exercise int64 precision.
_ORIGIN_NS = 1_700_000_000_000_000_000
_EPISODE_ID = "ep"


def ts_ms(values_ms: Sequence[float]) -> list[int]:
    """Converts millisecond offsets to epoch-domain nanoseconds."""
    return [int(_ORIGIN_NS + round(value * _NS_PER_MS)) for value in values_ms]


def uniform_ms(n: int, period_ms: float, start_ms: float = 0.0) -> list[int]:
    """Returns `n` evenly spaced timestamps in nanoseconds."""
    return ts_ms([start_ms + i * period_ms for i in range(n)])


def write_timeline(
    episode: pathlib.Path,
    timeline_id: str,
    timestamps_ns: Sequence[int],
    *,
    clock_id: str = "mcap_log_time",
    is_sensor: bool = False,
    source_index: Sequence[int] | None = None,
    raw: dict[str, Any] | str | None = None,
) -> None:
    """Writes a timeline file and registers it in the quality manifest.

    Args:
        episode: Episode directory.
        timeline_id: Id of the timeline.
        timestamps_ns: Timestamps in nanoseconds.
        clock_id: Id of the clock that produced the timestamps.
        is_sensor: Whether the timestamps are sensor timestamps.
        source_index: Source index per entry; consecutive by default.
        raw: File content that replaces the generated payload; a string is
            written verbatim, which allows invalid JSON.
    """
    directory = episode / "timestamps"
    directory.mkdir(exist_ok=True)
    if raw is not None:
        payload = raw
    else:
        payload = {
            "timeline_id": timeline_id,
            "clock_id": clock_id,
            "unit": "ns",
            "timestamp_ns": list(timestamps_ns),
            "source_index": list(
                source_index
                if source_index is not None
                else range(len(timestamps_ns))
            ),
            "is_sensor_timestamp": is_sensor,
        }
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (directory / f"{timeline_id}.json").write_text(text, encoding="utf-8")
    manifest_path = episode / "quality_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    manifest.setdefault("timelines", {})[timeline_id] = {
        "clock_id": clock_id,
        "is_sensor_timestamp": is_sensor,
        "length": len(timestamps_ns)
        if isinstance(timestamps_ns, list)
        else None,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def make_episode(
    tmp_path: pathlib.Path, timelines: dict[str, Any] | None = None
) -> pathlib.Path:
    """Builds an episode with the given timelines.

    Args:
        tmp_path: Directory that receives the episode directory.
        timelines: Timeline id to either a timestamp list or a tuple of a
            timestamp list and keyword arguments for `write_timeline`.

    Returns:
        The episode directory.
    """
    episode = testing.make_mbdf_episode(tmp_path / _EPISODE_ID, n_frames=5)
    for timeline_id, spec in (timelines or {}).items():
        if isinstance(spec, tuple):
            write_timeline(episode, timeline_id, spec[0], **spec[1])
        else:
            write_timeline(episode, timeline_id, spec)
    return episode


def run(
    operator_class: type[protocols.Operator],
    episode: pathlib.Path,
    **params: Any,
) -> reporting.OperatorReport:
    """Evaluates an operator on an episode and validates its report.

    Args:
        operator_class: Operator under test.
        episode: Episode directory built by `make_episode`.
        **params: Plan parameters of the operator.

    Returns:
        The report, already checked to be structurally valid.
    """
    ctx = protocols.EvaluationContext(
        params=params,
        view=mbdf_view.MbdfView(str(episode), _EPISODE_ID),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id=_EPISODE_ID,
            uri=str(episode),
            format="mbdf",
            input_digest="d",
        ),
    )
    report = operator_class(params).evaluate(ctx)
    errors = report.validate()
    assert not errors, errors
    return report
