# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of the frame-axis fallback of EXT-022.

Episodes without native timestamps derive their time base from the nominal
frame rate given by the `fps` parameter.
"""

import pathlib

import numpy as np
import pytest

from audition import protocols
from audition import status
from audition.formats.mbdf import view as mbdf_view
from audition.operators.ext_task import common
from audition.operators.ext_task import ext022
from audition.quality import runner
from tests.operators.ext_task import exttask_helpers as helpers

_PARAMS = {"signals": ["arm"]}


def _episode_without_timestamps(
    tmp_path: pathlib.Path,
    arm: np.ndarray | None = None,
    n: int = 30,
) -> pathlib.Path:
    episode = helpers.build_episode(
        tmp_path,
        n_frames=n,
        signals={"arm": helpers.ramp(n) if arm is None else arm},
        timeline=False,
    )
    return helpers.to_mbdf_new_layout(episode)


def test_requirements_timelines_only_without_fps() -> None:
    assert ext022.IdleBoundaryCheck(_PARAMS).requirements().timelines == (
        "state",
    )
    assert ext022.IdleBoundaryCheck(
        {**_PARAMS, "timeline_id": "arm_left"}
    ).requirements().timelines == ("arm_left",)
    assert (
        ext022.IdleBoundaryCheck({**_PARAMS, "fps": 30})
        .requirements()
        .timelines
        == ()
    )


def test_fps_fallback_completes_without_native_timestamps(
    tmp_path: pathlib.Path,
) -> None:
    episode = _episode_without_timestamps(tmp_path)
    view = mbdf_view.MbdfView(str(episode), episode.name)
    assert view.layout == "mbdf-new" and view.list_timelines() == []
    report = helpers.run(
        ext022.IdleBoundaryCheck, episode, {**_PARAMS, "fps": 10}
    )
    assert report.execution_status == "completed" and report.validate() == []
    assert report.details["time_source"] == common.FRAME_AXIS_SOURCE
    assert (
        report.details["time_note"] == common.FRAME_AXIS_NOTE
        and report.details["fps"] == 10.0
    )
    assert report.masks[0].length == 30


def test_without_fps_missing_timeline_still_review(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(
            ext022.IdleBoundaryCheck,
            _episode_without_timestamps(tmp_path),
            _PARAMS,
        )


def test_native_timeline_preferred_over_fps(
    tmp_path: pathlib.Path,
) -> None:
    episode = helpers.build_episode(
        tmp_path, n_frames=30, signals={"arm": helpers.ramp(30)}
    )
    report = helpers.run(
        ext022.IdleBoundaryCheck, episode, {**_PARAMS, "fps": 99}
    )
    assert (
        report.details["time_source"] == "timeline:state"
        and "time_note" not in report.details
    )


def test_broken_timeline_not_masked_by_fps(
    tmp_path: pathlib.Path,
) -> None:
    """A timeline that exists but does not increase still warns.

    The frame-rate fallback must not hide it.
    """
    episode = helpers.build_episode(
        tmp_path,
        n_frames=30,
        signals={"arm": helpers.ramp(30)},
        timeline=[0] * 30,
    )
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(ext022.IdleBoundaryCheck, episode, {**_PARAMS, "fps": 10})


def test_ext022_frame_axis_idle_seconds(tmp_path: pathlib.Path) -> None:
    report = helpers.run(
        ext022.IdleBoundaryCheck,
        _episode_without_timestamps(tmp_path, helpers.ramp(30, 10, 20)),
        {"signals": ["arm"], "fps": 10},
    )
    assert report.verdict == "warn"
    assert report.observed["head_idle_s"] == pytest.approx(1.0)


def test_fps_with_empty_signal_review(tmp_path: pathlib.Path) -> None:
    episode = _episode_without_timestamps(tmp_path, np.zeros((0, 1)), n=0)
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(
            ext022.IdleBoundaryCheck, episode, {"signals": ["arm"], "fps": 10}
        )


@pytest.mark.parametrize("fps", [0, -1])
def test_fps_must_be_positive(fps: int) -> None:
    errors = protocols.validate_params_against_spec(
        {"signals": ["arm"], "fps": fps}, ext022.IdleBoundaryCheck.params_spec()
    )
    assert errors


def test_chain_gate_respects_fps(tmp_path: pathlib.Path) -> None:
    """The native-timeline gate of the chain honours the frame rate.

    Without `fps` the result is a warning; with `fps` the operator completes
    on the frame axis.
    """
    root = tmp_path / "data"
    _episode_without_timestamps(root)
    run_report = runner.Runner(
        ops=["EXT-022"], params={"EXT-022": _PARAMS}
    ).run(str(root))
    report = run_report.episodes[0].operators[0]
    assert (report.execution_status, report.verdict, report.reason_code) == (
        "completed",
        "warn",
        "EVIDENCE_INSUFFICIENT",
    )
    run_report = runner.Runner(
        ops=["EXT-022"], params={"EXT-022": {**_PARAMS, "fps": 10}}
    ).run(str(root))
    report = run_report.episodes[0].operators[0]
    assert report.execution_status == "completed"
    assert report.details["time_source"] == common.FRAME_AXIS_SOURCE
