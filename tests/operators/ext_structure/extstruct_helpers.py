# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Builds MBDF fixtures and evaluation contexts for structure checks."""

import json
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing


def make_mbdf(
    root: pathlib.Path,
    *,
    meta_extra: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    signal_specs: dict[str, Any] | None = None,
    signals: tuple[str, ...] = ("endpose_left", "endpose_right"),
) -> pathlib.Path:
    """Builds a minimal MBDF episode.

    Args:
        root: Directory of the episode.
        meta_extra: Entries merged into ``meta.json``.
        manifest: Entries merged into ``quality_manifest.json``.
        signal_specs: Value of ``signal_specs`` in ``meta.json``.
        signals: Signal keys of the episode.

    Returns:
        The episode directory.
    """
    episode = testing.make_mbdf_episode(
        root, signals={signal: {} for signal in signals}
    )
    meta = json.loads((episode / "meta.json").read_text("utf-8"))
    meta.update(meta_extra or {})
    if signal_specs is not None:
        meta["signal_specs"] = signal_specs
    manifest_path = episode / "quality_manifest.json"
    content = (
        json.loads(manifest_path.read_text("utf-8"))
        if manifest_path.is_file()
        else {}
    )
    if manifest:
        content.update(manifest)
        manifest_path.write_text(json.dumps(content), "utf-8")
    (episode / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), "utf-8"
    )
    return episode


def post_ctx(
    params: dict[str, Any], episode: pathlib.Path
) -> protocols.EvaluationContext:
    """Builds the context of a check that runs after conversion."""
    return protocols.EvaluationContext(
        params=params,
        view=mbdf_view.MbdfView(str(episode), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="ep",
            episode_id="ep",
            uri=str(episode),
            format="mbdf",
            input_digest="d",
        ),
    )


def run(
    operator_class: type[protocols.Operator],
    params: dict[str, Any],
    ctx: protocols.EvaluationContext,
) -> reporting.OperatorReport:
    """Evaluates an operator built from the given parameters."""
    return operator_class(params).evaluate(ctx)
