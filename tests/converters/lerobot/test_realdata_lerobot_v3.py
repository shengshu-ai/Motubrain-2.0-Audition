# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Converter smoke tests for an optional local LeRobot v3 sample.

Set ``AUDITION_REALDATA_LEROBOT_V3`` to a v3.0 dataset root to enable.
Skipped when the environment variable is unset or the path is missing.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from audition.converters.lerobot import converter as converter_lib
from audition.converters.lerobot import layout as layout_lib
from audition.converters.lerobot import view as view_lib

_ENV = "AUDITION_REALDATA_LEROBOT_V3"


def _root() -> pathlib.Path | None:
    raw = os.environ.get(_ENV, "").strip()
    if not raw:
        return None
    path = pathlib.Path(raw).expanduser()
    return path if path.is_dir() else None


pytestmark = pytest.mark.skipif(
    _root() is None,
    reason=f"set {_ENV} to a local LeRobot v3.0 dataset root",
)


@pytest.fixture(scope="module")
def dataset_root() -> pathlib.Path:
    root = _root()
    assert root is not None
    return root


def test_realdata_is_lerobot_v3(dataset_root: pathlib.Path) -> None:
    assert layout_lib.is_supported_root(dataset_root)
    layout = layout_lib.open_layout(dataset_root)
    assert isinstance(layout, layout_lib.LayoutV3)
    assert layout.version.startswith("v3")


def test_realdata_converter_matches_and_lists_episodes(
    dataset_root: pathlib.Path,
) -> None:
    converter = converter_lib.LerobotConverter()
    uri = dataset_root.as_posix()
    assert converter.matches(uri)
    episodes = list(converter.iter_episodes(uri, {}))
    assert episodes, "expected at least one episode"
    assert all(ep.format == "lerobot" for ep in episodes)


def test_realdata_open_view(dataset_root: pathlib.Path) -> None:
    converter = converter_lib.LerobotConverter()
    params = converter_lib.LerobotConverter.resolve_params({})
    episode = next(converter.iter_episodes(dataset_root.as_posix(), params))
    view = converter.open_view(episode, params)
    assert isinstance(view, view_lib.LerobotView)
    assert view.format == "lerobot"
    assert isinstance(view.layout, layout_lib.LayoutV3)
    assert view.num_rows() > 0
