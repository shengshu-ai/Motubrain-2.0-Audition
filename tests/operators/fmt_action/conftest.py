# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared fixtures of the action check tests.

Every MBDF episode is built under ``tmp_path``.
"""

from collections.abc import Callable
import json
import pathlib
from typing import Any

import pytest

from audition import protocols
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing


@pytest.fixture
def make_ctx(
    tmp_path: pathlib.Path,
) -> Callable[..., protocols.EvaluationContext]:
    """Returns a builder of evaluation contexts over a synthetic episode.

    The builder accepts the operator parameters followed by the keyword
    arguments `tensors` (`{name: array}` written to the state container),
    `timelines` (`{id: [ns, ...]}`, or raw file text to write as is), `specs`
    (`{name: {...}}` stored as `signal_specs`) and `n_frames`.
    """

    def _make(
        params: dict[str, Any],
        tensors: dict[str, Any] | None = None,
        timelines: dict[str, Any] | None = None,
        specs: dict[str, dict[str, Any]] | None = None,
        n_frames: int = 8,
    ) -> protocols.EvaluationContext:
        episode_dir = testing.make_mbdf_episode(
            tmp_path / "ep", n_frames=n_frames, defects=tensors or {}
        )
        if timelines:
            (episode_dir / "timestamps").mkdir(exist_ok=True)
            for timeline_id, stamps in timelines.items():
                payload = (
                    stamps
                    if isinstance(stamps, str)
                    else json.dumps(
                        {
                            "timeline_id": timeline_id,
                            "unit": "ns",
                            "timestamp_ns": stamps,
                        }
                    )
                )
                (episode_dir / "timestamps" / f"{timeline_id}.json").write_text(
                    payload, encoding="utf-8"
                )
        if specs:
            meta_path = episode_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["signal_specs"] = specs
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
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

    return _make
