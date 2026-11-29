# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Fixtures for the instruction check tests."""

import itertools
import json
import pathlib
from typing import Any

import pytest

from audition import protocols
from audition.formats.mbdf import view as view_lib
from audition.tools import testing
from tests.operators.fmt_instruction import fmtinstruction_helpers as helpers

N_FRAMES = 10


@pytest.fixture
def make_ctx(tmp_path: pathlib.Path) -> helpers.MakeContext:
    """Returns a factory that builds an operator and its evaluation context.

    Each call of the factory creates a fresh MBDF episode with `N_FRAMES`
    frames. ``instructions.json`` is written from `raw` when that is given,
    otherwise from `payload` when one is passed, and is left out when
    neither is. The default of `payload` is ``...`` because ``None`` is a
    payload that tests need to write.
    """
    episode_numbers = itertools.count(1)

    def _make(
        op_cls: type[protocols.Operator],
        payload: Any = ...,
        *,
        raw: str | None = None,
        n_frames: int = N_FRAMES,
        **params: Any,
    ) -> tuple[protocols.Operator, protocols.EvaluationContext]:
        episode_dir = testing.make_mbdf_episode(
            tmp_path / f"ep{next(episode_numbers)}", n_frames=n_frames
        )
        if raw is not None:
            (episode_dir / "instructions.json").write_text(
                raw, encoding="utf-8"
            )
        elif payload is not ...:
            (episode_dir / "instructions.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        ctx = protocols.EvaluationContext(
            params=params,
            view=view_lib.MbdfView(str(episode_dir), "ep"),
            episode=protocols.EpisodeRecord(
                input_id="i",
                episode_id="ep",
                uri=str(episode_dir),
                format="mbdf",
                input_digest="d",
            ),
        )
        return op_cls(params), ctx

    return _make
