# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the task annotation operators."""

import json
import pathlib
from typing import Any

from audition import protocols
from audition.formats.mbdf import view as mbdf_view


def write_json(path: pathlib.Path, content: Any) -> None:
    """Writes `content` as UTF-8 JSON, keeping non-ASCII text readable."""
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def make_context(
    episode_dir: pathlib.Path, episode_id: str
) -> protocols.EvaluationContext:
    """Returns an evaluation context for an MBDF episode directory."""
    return protocols.EvaluationContext(
        params={},
        view=mbdf_view.MbdfView(str(episode_dir), episode_id),
        episode=protocols.EpisodeRecord(
            input_id=episode_id,
            episode_id=episode_id,
            uri=str(episode_dir),
            format="mbdf",
            input_digest="digest",
        ),
    )
