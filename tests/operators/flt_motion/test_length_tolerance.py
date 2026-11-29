# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of the length tolerance between signals that are checked together.

A relative length difference of at most 3e-4 is accepted; the signals are
then aligned at the head and truncated to the shortest length.
"""

import json
import pathlib

import numpy as np
import pytest

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.operators.flt_motion import flt004
from audition.operators.flt_motion import reasons
from tests.operators.flt_motion import action_helpers

# Relative difference 1.49e-4, inside the default tolerance.
LONG, SHORT = 20188, 20185
# Relative difference 1e-2, beyond the tolerance.
BIG, SMALL = 1000, 990

_PARAMS = {"time_mode": "nominal", "signals": ["qpos_left", "qpos_right"]}


def _moving(n_frames: int, n_channels: int) -> np.ndarray:
    """Returns a signal in which every channel increases steadily."""
    ramp = np.arange(n_frames, dtype=np.float64)[:, None]
    return ramp.repeat(n_channels, axis=1) * 0.01


def _arm_signals(n_left: int, n_right: int) -> dict[str, np.ndarray]:
    """Returns a left and a right arm signal of the given lengths."""
    return {
        "qpos_left": _moving(n_left, 7),
        "qpos_right": _moving(n_right, 7),
    }


def _with_timelines(
    ctx: protocols.EvaluationContext,
    starts_ms: dict[str, float],
    hz: float | dict[str, float] = 250.0,
) -> protocols.EvaluationContext:
    """Gives every signal a timeline of its own.

    This models a dataset whose streams are captured independently, each
    with its own start time and rate.

    Args:
        ctx: Context of an episode on disk; its view is replaced.
        starts_ms: Start time of each signal in milliseconds.
        hz: Sampling rate, either one value or one per signal.

    Returns:
        The same context with a view that sees the new timelines.
    """
    root = pathlib.Path(ctx.view.uri)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    specs = meta.setdefault("signal_specs", {})
    (root / "timestamps").mkdir(exist_ok=True)
    for name, start in starts_ms.items():
        n_frames = int(ctx.view.load_signal(name).shape[0])
        rate = hz[name] if isinstance(hz, dict) else hz
        timestamps = [
            int((start + index * 1000.0 / rate) * 1e6)
            for index in range(n_frames)
        ]
        (root / "timestamps" / f"tl_{name}.json").write_text(
            json.dumps(
                {
                    "timeline_id": f"tl_{name}",
                    "clock_id": "test_clock",
                    "unit": "ns",
                    "timestamp_ns": timestamps,
                }
            ),
            encoding="utf-8",
        )
        specs.setdefault(name, {}).update(
            {"frame": "world", "timeline_id": f"tl_{name}", "unit": "m"}
        )
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ctx.view = view_lib.MbdfView(str(root), ctx.view.episode_id)
    return ctx


def test_exceeds_tolerance_fails(tmp_path: pathlib.Path) -> None:
    ctx = action_helpers.create_test_episode(
        tmp_path, signals=_arm_signals(BIG, SMALL)
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        flt004.StaticFramesCheck(_PARAMS).evaluate(ctx)
    error = exc_info.value
    assert error.reason_code == reasons.SIGNAL_LENGTH_MISMATCH
    assert error.observed["ratio"] == pytest.approx(0.01)
    assert error.observed["tolerance"] == 3e-4
    assert sorted(error.observed["lengths"].values()) == [SMALL, BIG]


def test_zero_tolerance_is_strict(tmp_path: pathlib.Path) -> None:
    ctx = action_helpers.create_test_episode(
        tmp_path, signals=_arm_signals(LONG, SHORT)
    )
    operator = flt004.StaticFramesCheck(
        {**_PARAMS, "length_tolerance_ratio": 0}
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        operator.evaluate(ctx)
    assert exc_info.value.reason_code == reasons.SIGNAL_LENGTH_MISMATCH
    assert exc_info.value.observed["tolerance"] == 0.0


def test_equal_lengths_no_alignment_record(tmp_path: pathlib.Path) -> None:
    ctx = action_helpers.create_test_episode(
        tmp_path, signals=_arm_signals(50, 50)
    )
    report = flt004.StaticFramesCheck(_PARAMS).evaluate(ctx)
    assert "length_alignment" not in report.details
    assert report.masks[0].length == 50


def test_truncated_tail_defect_not_counted(tmp_path: pathlib.Path) -> None:
    """Stillness in the truncated tail of the longer signal is not judged."""
    left = _moving(LONG, 2)
    # The last 3 frames are still. That is shorter than the threshold
    # anyway; the test only verifies that the truncated tail is not read.
    left[SHORT:] = left[SHORT - 1]
    ctx = action_helpers.create_test_episode(
        tmp_path, signals={"a": left, "b": _moving(SHORT, 2)}
    )
    report = flt004.StaticFramesCheck(
        {"time_mode": "nominal", "signals": ["a", "b"]}
    ).evaluate(ctx)
    assert report.details["n_static_steps"] == 0


def test_timestamp_alignment_rejects_large_window_count_spread(
    tmp_path: pathlib.Path,
) -> None:
    signals = _arm_signals(BIG, SMALL)
    left, right = list(signals)
    ctx = action_helpers.create_test_episode(tmp_path, signals=signals)
    # Over the same time span the right signal has 10 samples fewer
    # (dropped frames): the sample counts inside the common window differ
    # by 1%, which is more than 3e-4.
    ctx = _with_timelines(
        ctx,
        {left: 0.0, right: 0.0},
        hz={left: 250.0, right: 250.0 * (SMALL - 1) / (BIG - 1)},
    )
    operator = flt004.StaticFramesCheck({**_PARAMS, "time_mode": "timestamp"})
    with pytest.raises(status.DataDefectError) as exc_info:
        operator.evaluate(ctx)
    assert exc_info.value.reason_code == reasons.SIGNAL_LENGTH_MISMATCH
