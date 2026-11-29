# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests of TASK-001, the validity of the task text."""

import json
import pathlib
from typing import Any

import pytest

from audition import protocols
from audition import status
from audition.operators.task import common
from audition.operators.task import task001
from audition.tools import testing
from tests.operators.task import task_helpers

_EPISODE_ID = "ep_001"


def make_ctx(
    tmp_path: pathlib.Path,
    meta_instruction: str | None = None,
    custom_json: dict[str, Any] | None = None,
) -> protocols.EvaluationContext:
    """Builds an episode and returns its evaluation context.

    Args:
        tmp_path: Directory in which the episode is created.
        meta_instruction: Instruction written to `meta.json`, or None to
            keep the default one.
        custom_json: Extra JSON files as `{name: content}`.
    """
    episode = testing.make_mbdf_episode(tmp_path, episode_id=_EPISODE_ID)
    if meta_instruction is not None:
        meta_path = episode / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["instruction"] = meta_instruction
        task_helpers.write_json(meta_path, meta)
    for name, content in (custom_json or {}).items():
        task_helpers.write_json(episode / name, content)
    return task_helpers.make_context(episode, _EPISODE_ID)


class TestTask001:
    def test_contract(self) -> None:
        testing.assert_valid_operator(task001.TaskTextValidityCheck)

    def test_missing_asset_fails(self, tmp_path: pathlib.Path) -> None:
        ctx = make_ctx(tmp_path)
        operator = task001.TaskTextValidityCheck(
            {"json_file": "non_existent.json", "json_key": "instruction"}
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_instructions_list_of_dicts_pass(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Sub-instruction segments in instructions.json are a list of dicts."""
        custom = {
            "instructions.json": {
                "sub_instructions": [
                    {
                        "instruction": "Pick up the red block",
                        "start_frame": 0,
                        "end_frame": 4,
                    },
                    {
                        "instruction": "Put it in the white box",
                        "start_frame": 5,
                        "end_frame": 9,
                    },
                ]
            }
        }
        ctx = make_ctx(tmp_path, custom_json=custom)
        operator = task001.TaskTextValidityCheck(
            {"json_file": "instructions.json", "json_key": "sub_instructions"}
        )
        report = operator.evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.details["n_messages"] == 2
        assert report.details["source"] == {
            "json_file": "instructions.json",
            "json_key": "sub_instructions",
            "text_field": "instruction",
        }
        assert report.validate() == []

    def test_instructions_list_of_dicts_bad_item_path(
        self, tmp_path: pathlib.Path
    ) -> None:
        custom = {
            "instructions.json": {
                "instruction_raw_fine_ch": [
                    {"instruction": "Connect the wires with both hands"},
                    {"instruction": "No action"},
                ]
            }
        }
        ctx = make_ctx(tmp_path, custom_json=custom)
        operator = task001.TaskTextValidityCheck(
            {
                "json_file": "instructions.json",
                "json_key": "instruction_raw_fine_ch",
                "min_length": 10,
            }
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == common.TASK_TEXT_INVALID
        bad = exc_info.value.observed["bad_examples"]
        assert [example["path"] for example in bad] == [
            "instruction_raw_fine_ch[1].instruction"
        ]
        assert bad[0]["sample"] == "No action"

    def test_text_field_selects_dict_field(
        self, tmp_path: pathlib.Path
    ) -> None:
        custom = {
            "instructions.json": {
                "instruction_fine_ch": [
                    {
                        "instruction": "x",
                        "behavior": "Put the three remote controls in the box",
                    }
                ]
            }
        }
        ctx = make_ctx(tmp_path, custom_json=custom)
        operator = task001.TaskTextValidityCheck(
            {
                "json_file": "instructions.json",
                "json_key": "instruction_fine_ch",
                "text_field": "behavior",
            }
        )
        report = operator.evaluate(ctx)
        assert report.verdict == "pass"
        # With an explicit minimum length, the "x" found under the default
        # text field `instruction` is too short.
        operator = task001.TaskTextValidityCheck(
            {
                "json_file": "instructions.json",
                "json_key": "instruction_fine_ch",
                "min_length": 5,
            }
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert (
            exc_info.value.observed["bad_examples"][0]["path"]
            == "instruction_fine_ch[0].instruction"
        )

    def test_text_field_missing_in_dict_item_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        custom = {
            "instructions.json": {
                "sub_instructions": [{"instruction": "Pick up the red block"}]
            }
        }
        ctx = make_ctx(tmp_path, custom_json=custom)
        operator = task001.TaskTextValidityCheck(
            {
                "json_file": "instructions.json",
                "json_key": "sub_instructions",
                "text_field": "behavior",
            }
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.observed["n_bad"] == 1

    def test_defaults_unchanged_meta_instruction(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The defaults read the single instruction string of meta.json."""
        ctx = make_ctx(
            tmp_path,
            meta_instruction="Pick up the red block and put it in the box",
        )
        report = task001.TaskTextValidityCheck({}).evaluate(ctx)
        assert report.verdict == "pass"
        assert report.details["n_messages"] == 1
        spec = task001.TaskTextValidityCheck.params_spec()["properties"]
        assert spec["text_field"]["default"] == "instruction"
        assert spec["json_file"]["default"] == "meta.json"
        assert spec["json_key"]["default"] == "instruction"

    def test_defaults_unchanged_bad_meta_instruction_path(
        self, tmp_path: pathlib.Path
    ) -> None:
        ctx = make_ctx(tmp_path, meta_instruction="test")
        with pytest.raises(status.DataDefectError) as exc_info:
            task001.TaskTextValidityCheck({}).evaluate(ctx)
        assert exc_info.value.reason_code == common.TASK_TEXT_INVALID
        assert (
            exc_info.value.observed["bad_examples"][0]["path"] == "instruction"
        )


def test_short_chinese_instruction_is_not_rejected_by_english_length_heuristic(
    tmp_path: pathlib.Path,
) -> None:
    # "Open the door": two CJK characters must remain valid.
    ctx = make_ctx(tmp_path / "ep_short", meta_instruction="\u5f00\u95e8")
    report = task001.TaskTextValidityCheck({}).evaluate(ctx)
    assert report.verdict == "pass"


@pytest.mark.parametrize("text", ["{task_name}", "Pick up the \ufffd cup"])
def test_template_or_replacement_character_is_not_valid_task_text(
    tmp_path: pathlib.Path, text: str
) -> None:
    ctx = make_ctx(tmp_path / "ep_bad", meta_instruction=text)
    with pytest.raises(status.DataDefectError):
        task001.TaskTextValidityCheck({}).evaluate(ctx)
