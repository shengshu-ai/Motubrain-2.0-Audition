# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for reading MBDF atomic-action annotations.

Covers confidence filtering, selection by part and label, and interval
merging, for both places the fine-segment list can be stored: directly under
the annotation key, or in the ``fines`` entry of an object under that key.
"""

import json
import pathlib
from typing import Any

from audition.formats.mbdf import annotations
from audition.formats.mbdf import view as view_lib
from audition.tools import testing

# Two fine segments. Each one carries the atomic segments of the body parts
# that are annotated within its frame range.
FINES = [
    {
        "fine_index": 0,
        "start_frame": 0,
        "end_frame": 29,
        "left_arm": [
            {
                "start_frame": 0,
                "end_frame": 9,
                "atomic_action": "Idle",
                "confidence": 0.9,
            },
            {
                "start_frame": 10,
                "end_frame": 29,
                "atomic_action": "Hold",
                "confidence": 0.7,
            },
        ],
        "right_arm": [
            {
                "start_frame": 0,
                "end_frame": 29,
                "atomic_action": "Idle",
                "confidence": 0.95,
            }
        ],
    },
    {
        "fine_index": 1,
        "start_frame": 30,
        "end_frame": 49,
        "left_arm": [
            {
                "start_frame": 30,
                "end_frame": 49,
                "atomic_action": "Idle",
                "confidence": 0.85,
            }
        ],
    },
]


def _view(tmp_path: pathlib.Path, payload: Any) -> view_lib.MbdfView:
    """Returns a view of an episode whose instructions.json is `payload`."""
    episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=50)
    (episode_dir / "instructions.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return view_lib.MbdfView(str(episode_dir), "ep")


def test_filter_by_confidence_label_part(tmp_path: pathlib.Path) -> None:
    view = _view(tmp_path, {"qwen3.8max_atomic_v11": FINES})
    segments, stats = annotations.load_atomic_segments(
        view, labels=["idle"], parts=["left_arm"]
    )
    assert [(s.start, s.end) for s in segments] == [(0, 9), (30, 49)]
    assert stats["n_total"] == 2 and stats["n_low_confidence"] == 0
    segments, stats = annotations.load_atomic_segments(view, labels=["Hold"])
    # The only Hold segment has confidence 0.7, below the 0.8 default.
    assert segments == [] and stats["n_low_confidence"] == 1


def test_missing_key_reported_not_raised(tmp_path: pathlib.Path) -> None:
    view = _view(tmp_path, {"sub_instructions": []})
    segments, stats = annotations.load_atomic_segments(view)
    assert segments == [] and "missing" in stats


def test_intervals_merge_and_clip(tmp_path: pathlib.Path) -> None:
    # The list is stored in the "fines" entry of an object under the key.
    view = _view(tmp_path, {"qwen3.8max_atomic_v11": {"fines": FINES}})
    segments, _ = annotations.load_atomic_segments(view, labels=["Idle"])
    intervals = annotations.intervals_by_part(segments, length=40)
    assert intervals == {
        "left_arm": [(0, 9), (30, 39)],
        "right_arm": [(0, 29)],
    }
