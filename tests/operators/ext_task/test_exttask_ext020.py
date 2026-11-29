# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of EXT-020, the task text adaptation contract."""

import pathlib
from typing import Any

import pytest

from audition import status
from audition.operators.ext_task import ext020
from audition.operators.ext_task import reasons
from audition.tools import testing
from tests.operators.ext_task import exttask_helpers as helpers


def _instructions(
    *messages: dict[str, Any], subs: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "instructions.json": {
            "task_messages": list(messages),
            "sub_instructions": subs or [],
        }
    }


def test_contract() -> None:
    testing.assert_valid_operator(ext020.TaskTextContractCheck)


def test_pass_meta_only(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, instruction="Put the red block in the basket"
    )
    report = helpers.run(ext020.TaskTextContractCheck, episode)
    assert report.verdict == "pass"
    assert report.observed["source"] == "meta.json"


def test_pass_instructions_with_raw(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path,
        json_files=_instructions(
            {
                "instruction": "Pick up the cup",
                "raw_task": "pick_cup|2024-01-02|success",
                "task_id": "t1",
            }
        ),
    )
    report = helpers.run(
        ext020.TaskTextContractCheck,
        episode,
        {"require_raw_field": True, "required_mapped_fields": ["task_id"]},
    )
    assert report.verdict == "pass"
    assert report.observed["n_raw_field_present"] == 1


def test_multilingual_and_detailed_steps_not_flagged(
    tmp_path: pathlib.Path,
) -> None:
    episode = helpers.build_episode(
        tmp_path,
        json_files=_instructions(
            {
                "instruction": (
                    "First open the drawer, then put the cup inside. "
                    # "Then close the drawer."
                    "\u7136\u540e\u5173\u4e0a\u62bd\u5c49\u3002"
                )
            }
        ),
    )
    assert helpers.run(ext020.TaskTextContractCheck, episode).verdict == "pass"


@pytest.mark.parametrize(
    "text",
    [
        "pick cup [success]",
        "pick cup 2024-05-01",
        "pick cup at 12:30:01",
        "status: done pick cup",
        "pick cup 1717171717123456789",
        "<task>pick cup</task>",
    ],
)
def test_metadata_mixed_review(tmp_path: pathlib.Path, text: str) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files=_instructions({"instruction": text})
    )
    with pytest.raises(status.EvidenceInsufficientError) as exc_info:
        helpers.run(ext020.TaskTextContractCheck, episode)
    assert exc_info.value.reason_code == reasons.EXT_TASK_TEXT_METADATA_MIXED


def test_sub_instruction_mixed(tmp_path: pathlib.Path) -> None:
    json_files = _instructions(
        {"instruction": "pick cup"},
        subs=[
            {
                "start_frame": 0,
                "end_frame": 29,
                # "grasp (failed)": preserve multilingual status detection.
                "instruction": "grasp (\u5931\u8d25)",
            }
        ],
    )
    episode = helpers.build_episode(tmp_path, json_files=json_files)
    with pytest.raises(status.EvidenceInsufficientError) as exc_info:
        helpers.run(ext020.TaskTextContractCheck, episode)
    assert (
        exc_info.value.observed["records"][0]["record"] == "sub_instructions[0]"
    )
    other_episode = helpers.build_episode(tmp_path / "b", json_files=json_files)
    assert (
        helpers.run(
            ext020.TaskTextContractCheck,
            other_episode,
            {"check_sub_instructions": False},
        ).verdict
        == "pass"
    )


def test_raw_field_required_missing_fail(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files=_instructions({"instruction": "pick cup"})
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        helpers.run(
            ext020.TaskTextContractCheck, episode, {"require_raw_field": True}
        )
    assert exc_info.value.reason_code == reasons.EXT_TASK_TEXT_RAW_FIELD_MISSING


def test_raw_field_not_required_pass_with_note(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files=_instructions({"instruction": "pick cup"})
    )
    report = helpers.run(ext020.TaskTextContractCheck, episode)
    assert report.verdict == "pass" and "not saved separately" in report.summary


def test_mapped_field_missing_fail(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path,
        json_files=_instructions({"instruction": "pick cup", "language": ""}),
    )
    with pytest.raises(status.DataDefectError) as exc_info:
        helpers.run(
            ext020.TaskTextContractCheck,
            episode,
            {"required_mapped_fields": ["task_id", "language"]},
        )
    assert (
        exc_info.value.reason_code == reasons.EXT_TASK_TEXT_MAPPED_FIELD_MISSING
    )
    assert exc_info.value.observed["records"][0]["missing"] == [
        "task_id",
        "language",
    ]


def test_custom_patterns(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files=_instructions({"instruction": "pick cup #op42"})
    )
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(
            ext020.TaskTextContractCheck,
            episode,
            {"metadata_patterns": {"operator_tag": r"#op\d+"}},
        )


def test_not_applicable_without_text(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files=_instructions({"task_id": "t1"})
    )
    report = helpers.run(ext020.TaskTextContractCheck, episode)
    assert report.execution_status == "not_applicable"
    assert report.verdict is None


def test_broken_instructions_json_review(tmp_path: pathlib.Path) -> None:
    episode = helpers.build_episode(
        tmp_path, json_files={"instructions.json": "{not json"}
    )
    with pytest.raises(status.EvidenceInsufficientError):
        helpers.run(ext020.TaskTextContractCheck, episode)


def test_custom_task_and_subtask_keys_are_used(tmp_path):
    episode = helpers.build_episode(
        tmp_path,
        json_files={
            "instructions.json": {
                "coarse_ch": [
                    {"instruction": "Place the cup", "raw_task": "place_cup"}
                ],
                "fine_ch": [{"instruction": "Release the cup"}],
                "task_messages": [{"instruction": "ignored [success]"}],
            }
        },
    )
    report = helpers.run(
        ext020.TaskTextContractCheck,
        episode,
        {
            "task_key": "coarse_ch",
            "subtask_key": "fine_ch",
            "require_raw_field": True,
        },
    )
    assert report.verdict == "pass"
    assert report.observed["n_text_records"] == 2
    assert report.observed["n_raw_field_present"] == 1
