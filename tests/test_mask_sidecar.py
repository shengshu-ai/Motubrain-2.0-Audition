# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the training sidecars: ``quality_mask.pt`` and ``filter.json``.

Masks must not live in the JSON report only; training code consumes them as
sidecar files.
"""

import json
import pathlib
from typing import Any

import pytest
import torch

from audition import reporting
from audition.quality import mask_sidecar
from tests.fixtures import sidecar_context


def _mask(**overrides: Any) -> reporting.MaskEvidence:
    fields: dict = {
        "mask_id": "m",
        "asset_id": "endpose_left",
        "domain": "state_frame",
        "timeline_id": "state",
        "time_base": "frame",
        "length": 10,
        "usage": "defect",
        "denominator_ref": "endpose_left",
        "rle": [[2, 4]],
        "participates_in_gate": True,
        "affected_targets": ["action"],
    }
    fields.update(overrides)
    return reporting.MaskEvidence(**fields)


def _true_indices(flags: torch.Tensor) -> list[int]:
    return [index for index, value in enumerate(flags.tolist()) if value]


class TestRleToTensor:
    def test_basic(self) -> None:
        flags = mask_sidecar.rle_to_bool_tensor(10, [[2, 4], [7, 7]])
        assert flags.dtype == torch.bool
        assert _true_indices(flags) == [2, 3, 4, 7]

    def test_index_origin(self) -> None:
        # Axis coordinates 2..3 map to tensor indices 1..2.
        flags = mask_sidecar.rle_to_bool_tensor(5, [[2, 3]], index_origin=1)
        assert _true_indices(flags) == [1, 2]

    def test_out_of_range_clipped(self) -> None:
        flags = mask_sidecar.rle_to_bool_tensor(3, [[1, 99]])
        assert all(flags.tolist()[1:])


class TestWriteQualitySidecar:
    def test_merged_masks_written_as_aligned_bool_tensors(
        self, tmp_path: pathlib.Path
    ) -> None:
        merged = reporting.merge_defect_masks(
            [
                _mask(mask_id="jump_a", rle=[[2, 4]]),
                _mask(mask_id="jump_b", rle=[[7, 7]]),
            ]
        )
        out = mask_sidecar.write_quality_sidecar(tmp_path, merged)
        assert out.name == "quality_mask.pt"
        data = torch.load(out, weights_only=True)
        assert data["format"] == "quality-mask-sidecar@1"
        flags = data["masks"]["endpose_left"]
        assert flags.dtype == torch.bool and flags.shape[0] == 10
        assert _true_indices(flags) == [2, 3, 4, 7]
        groups = data["meta"]["contributing_groups"]
        assert {group["denominator_ref"] for group in groups} == {
            "endpose_left"
        }
        assert {
            mask["mask_id"]
            for group in groups
            for mask in group["contributing_masks"]
        } == {"jump_a", "jump_b"}

    def test_non_gate_masks_not_written(self, tmp_path: pathlib.Path) -> None:
        merged = reporting.merge_defect_masks(
            [
                _mask(
                    mask_id="excl",
                    usage="sampling_exclusion",
                    participates_in_gate=False,
                    rle=[[0, 9]],
                ),
            ]
        )
        assert merged == []
        out = mask_sidecar.write_quality_sidecar(tmp_path, merged)
        data = torch.load(out, weights_only=True)
        assert data["masks"] == {}

    def test_mapping_name_alone_cannot_authorize_cross_axis_merge(
        self,
    ) -> None:
        masks = [
            _mask(
                mask_id="state_bad",
                domain="state_frame",
                rle=[[0, 1]],
                maps_to="endpose_left",
            ),
            _mask(
                mask_id="win_bad",
                domain="training_window",
                rle=[[3, 3]],
                maps_to="endpose_left",
            ),
        ]
        with pytest.raises(reporting.MaskMergeError):
            reporting.merge_defect_masks(masks)

    def test_direct_writer_rejects_cross_axis_groups(
        self, tmp_path: pathlib.Path
    ) -> None:
        groups = reporting.merge_defect_masks([_mask(mask_id="state")])
        groups += reporting.merge_defect_masks(
            [_mask(mask_id="video", domain="video_frame", timeline_id="camera")]
        )
        with pytest.raises(reporting.MaskMergeError):
            mask_sidecar.write_quality_sidecar(tmp_path, groups)
        assert not (tmp_path / "quality_mask.pt").exists()


def _op_report(
    verdict: str = "pass",
    masks: tuple[reporting.MaskEvidence, ...]
    | list[reporting.MaskEvidence] = (),
    disposition: str | None = None,
    execution_status: str = "completed",
) -> reporting.OperatorReport:
    """Builds a minimal valid operator report.

    A passing report needs no failures; a fail or warn report carries one
    failure that declares full coverage by the given masks.
    """
    if verdict == "pass" and execution_status == "completed":
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="all passed",
            masks=list(masks),
        )
    if execution_status == "error":
        return reporting.OperatorReport.make(
            execution_status="error",
            reason_code="INFRA_DOWN",
            summary="execution error",
            error={"type": "X", "kind": "infrastructure", "message": "boom"},
        )
    failure = reporting.FailureDescription(
        summary="signal jump above threshold",
        detail="frame-to-frame displacement 0.4 m exceeds 0.1 m",
        reason_code="FMT-001",
        evidence={"fully_covered_by_masks": [mask.mask_id for mask in masks]},
        observed={"max_jump": {"value": 0.4, "unit": "m"}},
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition=disposition or "rework",
        reason_code="FMT-001",
        summary="signal jump above threshold",
        failures=[failure],
        masks=list(masks),
    )


def _ep_report(
    operators: list[reporting.OperatorReport], overall: str = "pass"
) -> reporting.EpisodeReport:
    return reporting.EpisodeReport(
        input_id="ep_000",
        episode_id="ep-000",
        uri="/x",
        input_format="mbdf",
        input_digest="d0",
        conversion=None,
        operators=list(operators),
        summary={"overall_status": overall, "counts": {}},
    )


def _read_filter(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class TestFilterJson:
    """``filter.json`` carries the decision and the defect intervals."""

    def test_accept_when_all_pass(self) -> None:
        decision = mask_sidecar.episode_filter_decision(
            _ep_report([_op_report()])
        )
        assert decision["decision"] == "accept"
        assert decision["defect_masks"] == []
        assert decision["reasons"] == []
        assert decision["format"] == "quality-filter@2"

    def test_mask_when_defect_masks_present(self) -> None:
        episode = _ep_report(
            [_op_report(verdict="fail", masks=[_mask(rle=[[2, 4]])])],
            overall="fail",
        )
        merged = reporting.merge_defect_masks(episode.operators[0].masks)
        decision = mask_sidecar.episode_filter_decision(
            episode, merged_masks=merged, target="action"
        )
        assert decision["decision"] == "mask"
        assert decision["reasons"] == ["FMT-001"]
        assert decision["defect_masks"][0]["denominator_ref"] == "endpose_left"
        assert decision["defect_masks"][0]["rle"] == [[2, 4]]

    def test_reject_on_quarantine_or_error(self) -> None:
        quarantined = mask_sidecar.episode_filter_decision(
            _ep_report([_op_report(verdict="fail", disposition="quarantine")])
        )
        assert quarantined["decision"] == "reject"
        errored = mask_sidecar.episode_filter_decision(
            _ep_report([_op_report(execution_status="error")])
        )
        assert errored["decision"] == "reject"
        assert "INFRA_DOWN" in errored["reasons"]

    def test_reject_when_fail_without_masks(self) -> None:
        # A failure without a frame-level mask cannot be masked per frame, so
        # the episode is rejected rather than guessed at.
        decision = mask_sidecar.episode_filter_decision(
            _ep_report([_op_report(verdict="fail")])
        )
        assert decision["decision"] == "reject"

    def test_export_writes_both_sidecars(self, tmp_path: pathlib.Path) -> None:
        episode = _ep_report(
            [_op_report(verdict="fail", masks=[_mask(rle=[[2, 4]])])],
            overall="fail",
        )
        out = mask_sidecar.export_episode_sidecars(
            episode,
            tmp_path,
            target="action",
            run_report=sidecar_context.verified_run(episode),
        )
        data = torch.load(out["quality_mask"], weights_only=True)
        assert data["format"] == "quality-mask-sidecar@1"
        assert "endpose_left" in data["masks"]
        payload = _read_filter(tmp_path / "filter.json")
        assert payload["decision"] == "mask"
        assert payload["defect_masks"][0]["rle"] == [[2, 4]]

    def test_export_pass_episode_writes_filter_only(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode = _ep_report([_op_report()])
        out = mask_sidecar.export_episode_sidecars(
            episode,
            tmp_path,
            target="action",
            run_report=sidecar_context.verified_run(episode),
        )
        # Without defect masks an empty mask file would be of no use.
        assert out["quality_mask"] is None
        payload = _read_filter(tmp_path / "filter.json")
        assert payload["decision"] == "accept"

    def test_export_rejects_on_merge_error(
        self, tmp_path: pathlib.Path
    ) -> None:
        # Two masks of one asset on different axes, without a mapping.
        masks = [
            _mask(mask_id="s", rle=[[0, 1]]),
            _mask(
                mask_id="v",
                domain="video_frame",
                timeline_id="camera",
                time_base="clock_a@ns",
                rle=[[2, 3]],
            ),
        ]
        episode = _ep_report(
            [_op_report(verdict="fail", masks=masks)], overall="fail"
        )
        out = mask_sidecar.export_episode_sidecars(
            episode, tmp_path, target="action"
        )
        assert out["quality_mask"] is None
        payload = _read_filter(tmp_path / "filter.json")
        assert payload["decision"] == "reject"
        assert payload["mask_merge_error"]


def test_empty_masks_on_distinct_axes_do_not_reject_warn_episode(
    tmp_path: pathlib.Path,
) -> None:
    """No defective frames need a cross-axis mapping or a training mask."""
    state = _mask(mask_id="state", rle=[])
    camera = _mask(
        mask_id="video", domain="video_frame", timeline_id="camera", rle=[]
    )
    episode = _ep_report(
        [_op_report(verdict="warn", masks=[state, camera])], overall="warn"
    )
    result = mask_sidecar.export_episode_sidecars(
        episode,
        tmp_path,
        target="action",
        run_report=sidecar_context.verified_run(episode),
    )
    decision = json.loads(result["filter"].read_text())
    assert decision["decision"] == "accept"
    assert decision["mask_merge_error"] is None
    assert result["quality_mask"] is None


def test_partial_failure_coverage_rejects_whole_report(
    tmp_path: pathlib.Path,
) -> None:
    report = _op_report(verdict="fail", masks=[_mask()])
    report.failures.append(
        reporting.FailureDescription(
            summary="unlocated defect",
            detail="cannot be mapped to frames",
            reason_code="UNALIGNED",
            observed={"signal": "bias"},
        )
    )
    out = mask_sidecar.export_episode_sidecars(
        _ep_report([report], overall="fail"), tmp_path, target="action"
    )
    assert json.loads(out["filter"].read_text())["decision"] == "reject"
    assert out["quality_mask"] is None


def test_plain_mask_reference_is_not_a_full_coverage_declaration(
    tmp_path: pathlib.Path,
) -> None:
    report = _op_report(verdict="fail", masks=[_mask()])
    report.failures[0].evidence = {"mask_ref": "m"}
    out = mask_sidecar.export_episode_sidecars(
        _ep_report([report], overall="fail"), tmp_path, target="action"
    )
    assert json.loads(out["filter"].read_text())["decision"] == "reject"


def test_nonexistent_mapping_rejects_export(tmp_path: pathlib.Path) -> None:
    masks = [
        _mask(mask_id="state", maps_to="NONEXISTENT"),
        _mask(
            mask_id="video",
            domain="video_frame",
            timeline_id="camera",
            maps_to="NONEXISTENT",
        ),
    ]
    out = mask_sidecar.export_episode_sidecars(
        _ep_report([_op_report(verdict="fail", masks=masks)]),
        tmp_path,
        target="action",
    )
    payload = json.loads(out["filter"].read_text())
    assert payload["decision"] == "reject"
    assert payload["mask_merge_error"]
    assert out["quality_mask"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"rle": []},
        {"participates_in_gate": False},
        {"usage": "audit", "participates_in_gate": False},
    ],
)
def test_coverage_requires_nonempty_gate_defect_masks(
    change: dict[str, Any],
) -> None:
    report = _op_report(verdict="fail", masks=[_mask(**change)])
    assert (
        mask_sidecar.episode_filter_decision(
            _ep_report([report]), target="action"
        )["decision"]
        == "reject"
    )


def test_coverage_cannot_reference_another_operator_mask() -> None:
    failed = _op_report(verdict="fail")
    failed.failures[0].evidence = {"fully_covered_by_masks": ["m"]}
    unrelated = _op_report(masks=[_mask()])
    assert (
        mask_sidecar.episode_filter_decision(
            _ep_report([failed, unrelated]), target="action"
        )["decision"]
        == "reject"
    )


def test_supplied_partial_merge_cannot_discard_defective_frames() -> None:
    report = _op_report(verdict="fail", masks=[_mask()])
    partial = reporting.merge_defect_masks(report.masks)
    partial[0]["rle"] = [[2, 2]]
    result = mask_sidecar.episode_filter_decision(
        _ep_report([report]), merged_masks=partial, target="action"
    )
    assert result["decision"] == "reject"
    assert result["mask_merge_error"]


def test_gate_masks_without_requested_purpose_cannot_authorize_consumption(
    tmp_path: pathlib.Path,
) -> None:
    episode = _ep_report([_op_report(masks=[_mask()])])
    assert (
        mask_sidecar.episode_filter_decision(episode)["decision"]
        == "incomplete"
    )
    exported = mask_sidecar.export_episode_sidecars(episode, tmp_path)
    assert exported["quality_mask"] is None
    assert not (tmp_path / "quality_mask.pt").exists()


@pytest.mark.parametrize(
    "axis_change",
    [
        {"time_base": "other"},
        {"length": 20},
        {"index_origin": 1},
        {"denominator_ref": "other"},
        {"timeline_id": "other"},
    ],
)
def test_mapping_id_does_not_override_axis_mismatch(
    axis_change: dict[str, Any],
) -> None:
    with pytest.raises(reporting.MaskMergeError):
        reporting.merge_defect_masks(
            [
                _mask(mask_id="a", maps_to="mapping"),
                _mask(mask_id="b", maps_to="mapping", **axis_change),
            ]
        )
