# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Regression tests for instruction intervals, actors and task boundaries."""

from __future__ import annotations

import json

import pytest

from audition.formats.mbdf.view import MbdfView
from audition.operators.fmt_instruction.fmt027 import (
    InstructionFrameIntegerCastCheck,
)
from audition.operators.fmt_instruction.fmt029 import (
    InstructionIntervalOrderingCheck,
)
from audition.operators.fmt_instruction.fmt030 import (
    InstructionContinuousCoverageCheck,
)
from audition.operators.fmt_instruction.fmt031 import (
    InstructionFinalFrameAlignmentCheck,
)
from audition.operators.fmt_instruction.fmt032 import (
    InstructionPreWriteValidationCheck,
)
from audition.protocols import EpisodeRecord
from audition.protocols import EvaluationContext
from audition.quality.chain import _described_report
from audition.status import DataDefectError
from audition.status import EvidenceInsufficientError
from audition.tools.testing import make_mbdf_episode


def segment(start, end, *, actor=None, count=None):
    result = {
        "instruction": "Pick up the object",
        "start_frame": start,
        "end_frame": end,
    }
    if actor is not None:
        result["actor"] = actor
    if count is not None:
        result["frame_count"] = count
    return result


def evaluate(tmp_path, cls, segments, **params):
    ep = make_mbdf_episode(tmp_path / "episode", n_frames=10)
    (ep / "instructions.json").write_text(
        json.dumps({"sub_instructions": segments})
    )
    ctx = EvaluationContext(
        params=params,
        view=MbdfView(str(ep), "episode"),
        episode=EpisodeRecord(
            input_id="episode",
            episode_id="episode",
            uri=str(ep),
            format="mbdf",
            input_digest="sha256:episode",
        ),
    )
    try:
        report = cls(params).evaluate(ctx)
    except EvidenceInsufficientError as exc:
        report = _described_report(exc, "warn", elapsed=0)
    assert report.validate() == []
    return report


@pytest.mark.parametrize(
    "cls",
    [
        InstructionContinuousCoverageCheck,
        InstructionFinalFrameAlignmentCheck,
        InstructionPreWriteValidationCheck,
    ],
)
def test_half_open_intervals_share_count_continuity_and_final_frame_contract(
    tmp_path, cls
):
    report = evaluate(
        tmp_path,
        cls,
        [segment(0, 5, count=5), segment(5, 10, count=5)],
        interval="half_open",
    )
    assert report.verdict == "pass"


@pytest.mark.parametrize(
    "cls",
    [InstructionIntervalOrderingCheck, InstructionPreWriteValidationCheck],
)
def test_half_open_zero_length_interval_is_invalid(tmp_path, cls):
    with pytest.raises(DataDefectError):
        evaluate(tmp_path, cls, [segment(5, 5, count=0)], interval="half_open")


def test_different_actors_can_overlap_within_one_layer(tmp_path):
    report = evaluate(
        tmp_path,
        InstructionContinuousCoverageCheck,
        [segment(0, 9, actor="left"), segment(0, 9, actor="right")],
        subject_field="actor",
    )
    assert report.verdict == "pass"


def test_same_actor_overlap_is_still_a_coverage_defect(tmp_path):
    with pytest.raises(DataDefectError) as exc:
        evaluate(
            tmp_path,
            InstructionContinuousCoverageCheck,
            [segment(0, 5, actor="left"), segment(5, 9, actor="left")],
            subject_field="actor",
        )
    assert exc.value.reason_code == "FMT_INSTRUCTION_COVERAGE_GAP"


def test_missing_declared_actor_is_unverified_not_a_global_continuity_pass(
    tmp_path,
):
    report = evaluate(
        tmp_path,
        InstructionContinuousCoverageCheck,
        [segment(0, 4, actor="left"), segment(5, 9)],
        subject_field="actor",
    )
    assert report.verdict == "warn"


def test_declared_task_end_allows_video_idle_tail(tmp_path):
    report = evaluate(
        tmp_path,
        InstructionFinalFrameAlignmentCheck,
        [segment(0, 4)],
        expected_end_frame=4,
    )
    assert report.verdict == "pass"
    assert report.observed["expected_end_frame"] == 4


def test_default_final_frame_contract_still_requires_video_end(tmp_path):
    with pytest.raises(DataDefectError) as exc:
        evaluate(tmp_path, InstructionFinalFrameAlignmentCheck, [segment(0, 4)])
    assert exc.value.reason_code == "FMT_INSTRUCTION_FINAL_FRAME_MISMATCH"


@pytest.mark.parametrize(
    "cls",
    [InstructionFrameIntegerCastCheck, InstructionPreWriteValidationCheck],
)
def test_post_convert_integer_checks_both_reject_coercible_fields(
    tmp_path, cls
):
    payload = [segment("0", 9.0)]
    assert cls.stage == "post_convert"
    with pytest.raises(DataDefectError) as exc:
        evaluate(tmp_path, cls, payload)
    assert exc.value.reason_code == "FMT_INSTRUCTION_FRAME_NON_INT"
