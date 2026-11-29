# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Smoke tests against an optional local LeRobot v3 dataset.

Set ``AUDITION_REALDATA_LEROBOT_V3`` to a v3.0 dataset root to enable;
otherwise the module is skipped so CI without real data still passes.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from audition.converters.lerobot import converter as converter_lib
from audition.converters.lerobot import layout as layout_lib


def _root() -> pathlib.Path | None:
    raw = os.environ.get("AUDITION_REALDATA_LEROBOT_V3", "").strip()
    if not raw:
        return None
    path = pathlib.Path(raw).expanduser()
    return path if path.is_dir() else None


REALDATA_ROOT = _root()

pytestmark = pytest.mark.skipif(
    REALDATA_ROOT is None,
    reason="set AUDITION_REALDATA_LEROBOT_V3 to a LeRobot v3.0 dataset root",
)


def test_realdata_v3_matches_layout_iter_and_open_view() -> None:
    """matches, LayoutV3, at least one episode, and open_view succeed."""
    converter = converter_lib.LerobotConverter()
    root = str(REALDATA_ROOT)
    assert converter.matches(root)

    info_path = REALDATA_ROOT / "meta" / "info.json"
    assert info_path.is_file()
    layout = layout_lib.open_layout(REALDATA_ROOT)
    assert isinstance(layout, layout_lib.LayoutV3)
    assert layout.version.startswith("v3")

    episodes = list(converter.iter_episodes(root, {}))
    assert len(episodes) >= 1
    assert all(episode.format == "lerobot" for episode in episodes)

    params = converter.resolve_params({})
    view = converter.open_view(episodes[0], params)
    assert isinstance(view.layout, layout_lib.LayoutV3)
    assert view.info.get("codebase_version", "").startswith("v3")
    assert view.num_rows() > 0
    assert view.columns()
    container = view.container_info()
    assert container["ok"] is True
    assert container["codebase_version"].startswith("v3")
