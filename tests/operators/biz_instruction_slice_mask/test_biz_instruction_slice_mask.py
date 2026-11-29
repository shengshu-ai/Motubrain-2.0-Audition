# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for BIZ-INSTRUCTION-SLICE-MASK (instruction masking)."""

import json
import pathlib
from typing import Any

import pytest
import torch

from audition import protocols
from audition import status
from audition.formats.mbdf import view as view_lib
from audition.mathutils import runs
from audition.operators.biz_instruction_slice_mask import check
from audition.tools import testing

N_FRAMES = 50
_PARAMS = {
    "reference_signal": "endpose_left",
    "masked_instructions": ["no action"],
}


def _write_meta(episode_dir: pathlib.Path, meta: dict[str, Any]) -> None:
    """Writes the episode metadata."""
    (episode_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def _make_episode(
    episode_dir: pathlib.Path,
    n_frames: int,
    slices: list[dict[str, Any]],
    *,
    instruction_file: str = "instructions.json",
    caption_key: str = "sub_instructions",
    ref_signal: str = "endpose_left",
) -> pathlib.Path:
    """Writes a minimal episode with one signal and an instruction file."""
    episode_dir.mkdir(parents=True, exist_ok=True)
    state = {ref_signal: torch.zeros((n_frames, 3), dtype=torch.float32)}
    torch.save(state, episode_dir / "state.pt")
    (episode_dir / instruction_file).write_text(
        json.dumps({caption_key: slices}, indent=2), encoding="utf-8"
    )
    _write_meta(
        episode_dir,
        {
            "schema_version": "0.0.1",
            "episode_id": "ep-inst-mask",
            "instruction": "instruction slice mask test",
            "signals": [ref_signal],
            "cameras": [],
            "frame_count": n_frames,
        },
    )
    return episode_dir


def _make_ctx(
    episode_dir: pathlib.Path, params: dict[str, Any] | None = None
) -> protocols.EvaluationContext:
    """Returns an evaluation context that reads the episode."""
    return protocols.EvaluationContext(
        params=params or {},
        view=view_lib.MbdfView(str(episode_dir), "ep-inst-mask"),
        episode=protocols.EpisodeRecord(
            input_id="inp-006",
            episode_id="ep-inst-mask",
            uri=str(episode_dir),
            format="mbdf",
            input_digest="dig-006",
        ),
    )


class TestContract:
    def test_class_metadata(self) -> None:
        operator_class = check.InstructionSliceMaskCheck
        assert operator_class.operator_id == "BIZ-INSTRUCTION-SLICE-MASK"
        assert operator_class.variant_id == "mbdf"
        testing.assert_valid_operator(operator_class)

    def test_pass_no_masked_instruction(self, tmp_path: pathlib.Path) -> None:
        slices = [
            {"instruction": "pick up cup", "start_frame": 0, "end_frame": 24},
            {"instruction": "place cup", "start_frame": 25, "end_frame": 49},
        ]
        episode_dir = _make_episode(tmp_path, N_FRAMES, slices)
        ctx = _make_ctx(episode_dir, dict(_PARAMS))
        report = check.InstructionSliceMaskCheck(_PARAMS).evaluate(ctx)
        assert report.execution_status == "completed"
        assert report.verdict == "pass"
        assert report.disposition == "accept"
        assert report.details["n_invalid"] == 0
        assert len(report.masks) == 1
        assert report.masks[0].usage == "sampling_exclusion"
        assert report.masks[0].participates_in_gate is False
        assert report.masks[0].rle == []
        assert report.validate() == []

    def test_trigger_masked_instruction_produces_sampling_exclusion(
        self, tmp_path: pathlib.Path
    ) -> None:
        slices = [
            {"instruction": "no action", "start_frame": 0, "end_frame": 9},
            {"instruction": "pick up cup", "start_frame": 10, "end_frame": 49},
        ]
        episode_dir = _make_episode(tmp_path, N_FRAMES, slices)
        ctx = _make_ctx(episode_dir, dict(_PARAMS))
        report = check.InstructionSliceMaskCheck(_PARAMS).evaluate(ctx)
        assert report.verdict == "pass"
        assert report.details["n_invalid"] == 10
        assert len(report.details["masked_slices"]) == 1
        assert len(report.masks) == 1
        assert report.masks[0].usage == "sampling_exclusion"
        assert report.masks[0].participates_in_gate is False
        mask = runs.rle_to_bool(report.masks[0].rle, N_FRAMES)
        assert mask[:10].all()
        assert not mask[10:].any()
        assert report.validate() == []

    def test_missing_instruction_file_raises(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = tmp_path
        episode_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"endpose_left": torch.zeros((N_FRAMES, 3))},
            episode_dir / "state.pt",
        )
        _write_meta(
            episode_dir,
            {
                "schema_version": "0.0.1",
                "episode_id": "ep-inst-mask",
                "instruction": "test",
                "signals": ["endpose_left"],
                "cameras": [],
                "frame_count": N_FRAMES,
            },
        )
        ctx = _make_ctx(episode_dir, dict(_PARAMS))
        operator = check.InstructionSliceMaskCheck(_PARAMS)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_invalid_slice_end_frame_raises(
        self, tmp_path: pathlib.Path
    ) -> None:
        slices = [
            {"instruction": "no action", "start_frame": 20, "end_frame": 10},
        ]
        episode_dir = _make_episode(tmp_path, N_FRAMES, slices)
        ctx = _make_ctx(episode_dir, dict(_PARAMS))
        operator = check.InstructionSliceMaskCheck(_PARAMS)
        with pytest.raises(status.DataDefectError) as exc_info:
            operator.evaluate(ctx)
        assert exc_info.value.reason_code == status.DATA_DEFECT
