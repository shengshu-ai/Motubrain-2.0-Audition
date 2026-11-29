# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of EXT-022 in `endpoint_delta` idle mode and of length tolerance."""

import json
import pathlib

import numpy as np
import pytest

from audition import status
from audition.operators.ext_task import ext022
from audition.operators.ext_task import reasons
from tests.operators.ext_task import exttask_helpers as helpers

PARAMS = {
    "signals": ["qa", "qb"],
    "idle_mode": "endpoint_delta",
    "static_threshold": 0.05,
}


def _signal(
    n: int = 100, head: int = 10, tail: int = 7, drift: float = 0.03
) -> np.ndarray:
    """Returns a signal that waits at both ends and moves in between.

    The first `head` and the last `tail` frames only drift within the
    threshold; the frames in between move by a large amount.
    """
    values = np.zeros((n, 3))
    values[:head] = np.linspace(0, drift, head)[:, None]
    values[head : n - tail] = np.linspace(0.2, 0.8, n - head - tail)[:, None]
    values[n - tail :] = 1.0 + np.linspace(drift, 0, tail)[:, None]
    return values


def _timestamps(n: int, fps: float = 250.0, offset_ns: int = 0) -> list[int]:
    return [offset_ns + int(i * 1e9 / fps) for i in range(n)]


def test_head_tail_counts_and_sampling_mask(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path,
        n_frames=100,
        signals={"qa": _signal(), "qb": _signal(head=12, tail=5)},
    )
    report = helpers.run(ext022.IdleBoundaryCheck, episode, PARAMS)
    # Both signals must be within the threshold of their first or last
    # frame, so the shorter wait wins: 10 frames at the head, 5 at the tail.
    assert report.verdict == "pass"
    assert (
        report.observed["head_idle_frames"] == 10
        and report.observed["tail_idle_frames"] == 5
    )
    assert (
        report.observed["leading_end_frame"] == 9
        and report.observed["trailing_start_frame"] == 95
    )
    (mask,) = report.masks
    assert mask.usage == "sampling_exclusion" and not mask.participates_in_gate
    assert mask.rle == [[0, 9], [95, 99]]
    assert [warning["code"] for warning in report.warnings] == [
        reasons.EXT_TASK_ENDPOINT_WAITING
    ]


def test_no_waiting_no_warning(tmp_path: pathlib.Path) -> None:
    # Each frame moves by 0.2, far above the threshold.
    values = np.linspace(0, 10, 50)[:, None].repeat(2, axis=1)
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        helpers.build_episode(
            tmp_path, n_frames=50, signals={"qa": values, "qb": values}
        ),
        PARAMS,
    )
    # The first and last frame always count as waiting, but there is no
    # warning without waiting beyond these endpoint frames.
    assert report.verdict == "pass" and report.warnings == []
    assert (
        report.observed["head_idle_frames"]
        == report.observed["tail_idle_frames"]
        == 1
    )


def test_all_within_threshold_review(tmp_path: pathlib.Path) -> None:
    values = np.zeros((40, 2))
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        helpers.build_episode(
            tmp_path, n_frames=40, signals={"qa": values, "qb": values}
        ),
        PARAMS,
    )
    assert (
        report.verdict == "warn"
        and report.reason_code == reasons.EXT_TASK_NO_ACTIVE_EVENT
    )


def test_unequal_streams_within_tolerance_merge_by_timestamp(
    tmp_path: pathlib.Path,
) -> None:
    """Streams whose lengths differ by 1% are merged by timestamp.

    Each stream is judged on its own axis and the result is merged onto the
    reference axis.
    """
    signal_a = _signal(n=100, head=10, tail=7)
    signal_b = _signal(n=99, head=12, tail=5)
    episode = helpers.build_episode(
        tmp_path,
        n_frames=100,
        signals={"qa": signal_a, "qb": signal_b},
        timeline=False,
    )
    helpers.write_timeline(episode, "ta", _timestamps(100))
    # Stream b starts one frame later than stream a.
    helpers.write_timeline(
        episode, "tb", _timestamps(99, offset_ns=int(1e9 / 250))
    )
    meta = json.loads((episode / "meta.json").read_text())
    meta["signal_specs"] = {"qa": {"frame": "ta"}, "qb": {"frame": "tb"}}
    (episode / "meta.json").write_text(json.dumps(meta))
    report = helpers.run(
        ext022.IdleBoundaryCheck, episode, {**PARAMS, "timeline_id": "ta"}
    )
    assert report.verdict == "pass" and report.observed["merge"] == "timestamp"
    # Stream a leaves at frame 10. Stream b leaves at its own frame 12,
    # which is frame 13 on the axis of a. The earliest departure wins.
    assert report.observed["head_idle_frames"] == 10
    # The trailing wait of a starts at frame 93. That of b starts at its own
    # frame 94, which is frame 95 on the axis of a. The later start wins,
    # which leaves 5 trailing frames.
    assert report.observed["tail_idle_frames"] == 5


def test_unequal_streams_over_tolerance_review(tmp_path: pathlib.Path) -> None:
    # The lengths differ by 10%, more than the default tolerance of 3%.
    signal_a, signal_b = _signal(n=100), _signal(n=90)
    episode = helpers.build_episode(
        tmp_path, n_frames=100, signals={"qa": signal_a, "qb": signal_b}
    )
    for mode in ("endpoint_delta", "step"):
        # The chain records this error as a warning.
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            helpers.run(
                ext022.IdleBoundaryCheck, episode, {**PARAMS, "idle_mode": mode}
            )
        assert exc_info.value.observed[
            "max_length_mismatch_ratio"
        ] == pytest.approx(0.1)


def test_step_mode_truncates_within_tolerance(tmp_path: pathlib.Path) -> None:
    # The lengths differ by 2%, within the default tolerance of 3%.
    signal_a, signal_b = _signal(n=100), _signal(n=98)
    episode = helpers.build_episode(
        tmp_path, n_frames=100, signals={"qa": signal_a, "qb": signal_b}
    )
    report = helpers.run(
        ext022.IdleBoundaryCheck, episode, {"signals": ["qa", "qb"]}
    )
    assert (
        report.execution_status == "completed"
        and report.observed["n_frames"] == 98
    )


def test_tail_whole_signal_near_last_frame(tmp_path: pathlib.Path) -> None:
    """A signal that stays near its last frame does not shorten the tail.

    The signal leaves the threshold of its first frame but stays within the
    threshold of its last frame throughout. Its trailing wait is the whole
    signal and must not collapse to zero frames.
    """
    n = 60
    signal_a = np.zeros((n, 1))
    # The middle part leaves the first frame: 0.07 > 0.05.
    signal_a[10:20] = 0.07
    # The last frame is 0.03, so both 0 and 0.07 are within 0.05 of it.
    signal_a[20:] = 0.03
    assert np.all(np.abs(signal_a - signal_a[-1]) <= 0.05) and not np.all(
        np.abs(signal_a - signal_a[0]) <= 0.05
    )
    # An ordinary signal with 12 trailing waiting frames.
    signal_b = _signal(n=n, head=8, tail=12)
    episode = helpers.build_episode(
        tmp_path, n_frames=n, signals={"qa": signal_a, "qb": signal_b}
    )
    report = helpers.run(ext022.IdleBoundaryCheck, episode, PARAMS)
    # Signal qa does not constrain the tail, so the 12 frames of qb remain.
    assert report.observed["tail_idle_frames"] == 12


def test_step_mode_short_hold_signal_within_tolerance(
    tmp_path: pathlib.Path,
) -> None:
    """A hold signal slightly shorter than the timeline is accepted.

    The hold signal is 0.5% shorter, within the tolerance of 3%, and the
    common length is the shortest one.
    """
    n = 1000
    values = np.zeros((n, 1))
    values[100:900, 0] = np.linspace(0, 10, 800)
    values[900:, 0] = 10
    hold = np.zeros((995, 1))
    episode = helpers.build_episode(
        tmp_path, n_frames=n, signals={"qa": values, "hold": hold}
    )
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        episode,
        {"signals": ["qa"], "hold_signals": ["hold"]},
    )
    assert (
        report.execution_status == "completed"
        and report.observed["n_frames"] == 995
    )
