# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_aggregate.py
import json

import pytest

from audition.reporting import EpisodeReport
from audition.reporting import MaskEvidence
from audition.reporting import MaskMergeError
from audition.reporting import OperatorReport
from audition.reporting import RunReport
from audition.reporting import build_counts
from audition.reporting import compute_overall_status
from audition.reporting import merge_defect_masks
from audition.reporting import unverified_report


def res(status, verdict=None, *, required=True, selection="selected"):
    return OperatorReport(
        execution_status=status,
        verdict=verdict,
        required=required,
        selection=selection,
        summary="s",
        reason_code=None if verdict == "pass" else "R",
    )


class TestOverallStatus:
    def test_any_required_fail_wins(self):
        rs = [res("completed", "pass"), res("completed", "fail"), res("error")]
        assert compute_overall_status(rs) == "fail"

    def test_error_or_skipped_without_fail_is_incomplete(self):
        assert (
            compute_overall_status([res("completed", "pass"), res("error")])
            == "incomplete"
        )
        assert (
            compute_overall_status([res("completed", "pass"), res("skipped")])
            == "incomplete"
        )

    def test_range_incomplete_is_incomplete(self):
        assert (
            compute_overall_status(
                [res("completed", "pass")], range_complete=False
            )
            == "incomplete"
        )
        assert (
            compute_overall_status([res("completed", "pass")], run_aborted=True)
            == "incomplete"
        )

    def test_review_after_pass(self):
        assert (
            compute_overall_status(
                [res("completed", "pass"), res("completed", "warn")]
            )
            == "warn"
        )

    def test_all_pass_and_empty(self):
        assert compute_overall_status([res("completed", "pass")]) == "pass"
        assert compute_overall_status([]) == "not_evaluated"

    def test_optional_and_not_applicable_and_not_selected_excluded(self):
        rs = [
            res("error", required=False),
            res("not_applicable"),
            res("skipped", selection="not_selected"),
        ]
        assert compute_overall_status(rs) == "not_evaluated"


class TestCounts:
    def test_invariants(self):
        rs = [
            res("completed", "pass"),
            res("completed", "fail"),
            res("completed", "warn"),
            res("error"),
            res("skipped"),
            res("skipped", selection="not_selected"),
            res("not_applicable"),
        ]
        partial = res("completed", "fail")
        partial.verification_status = "partial"
        rs += [partial, unverified_report("required evidence missing")]
        c = build_counts(rs)
        assert (
            c["planned"]
            == len(rs)
            == sum(
                c[key]
                for key in (
                    "completed",
                    "partial",
                    "unverified",
                    "error",
                    "configuration_error",
                    "skipped",
                    "not_applicable",
                )
            )
        )
        assert (
            c["executed"]
            == c["pass"] + c["fail"] + c["warn"] + c["measurement"]
        )
        assert c["executed"] == c["completed"] + c["partial"] + c["unverified"]
        assert c["completed"] == 3
        assert c["partial"] == c["unverified"] == 1
        assert c["not_selected"] == 1  # a sub-count of skipped, not added twice


class TestMaskMerge:
    def _mask(
        self, mask_id, timeline, rle, usage="defect", gate=True, maps_to=None
    ):
        return MaskEvidence(
            mask_id=mask_id,
            asset_id=f"a-{mask_id}",
            domain="state_frame",
            timeline_id=timeline,
            time_base="clk@ns",
            length=100,
            usage=usage,
            denominator_ref="full",
            rle=rle,
            participates_in_gate=gate,
            maps_to=maps_to,
        )

    def test_same_axis_merges_with_contributions(self):
        out = merge_defect_masks(
            [
                self._mask("m1", "state", [[0, 9]]),
                self._mask("m2", "state", [[5, 14]]),
            ]
        )
        assert len(out) == 1
        assert out[0]["rle"] == [[0, 14]]
        assert {c["mask_id"] for c in out[0]["contributing_masks"]} == {
            "m1",
            "m2",
        }

    def test_cross_axis_without_mapping_raises(self):
        with pytest.raises(MaskMergeError):
            merge_defect_masks(
                [
                    self._mask("m1", "state", [[0, 9]]),
                    self._mask("m2", "camera.cam_high", [[0, 9]]),
                ]
            )

    def test_sampling_exclusion_not_merged_into_defect(self):
        out = merge_defect_masks(
            [
                self._mask("m1", "state", [[0, 9]]),
                self._mask(
                    "m2", "state", [[20, 29]], usage="sampling_exclusion"
                ),
            ]
        )
        assert all(
            c["mask_id"] == "m1" for g in out for c in g["contributing_masks"]
        )


class TestRunReportJson:
    def test_write_json_strict(self, tmp_path):
        ep = EpisodeReport(
            input_id="i1",
            episode_id="e1",
            uri="/x",
            input_format="mbdf",
            input_digest="d",
            conversion=None,
            operators=[res("completed", "pass")],
            summary={"overall_status": "pass"},
        )
        rr = RunReport(
            run_id="r1",
            dataset_id="ds",
            started_at="t0",
            finished_at="t1",
            run_status="completed",
            report_complete=True,
            input_manifest=[],
            run_errors=[],
            environment={},
            plan_resolved={},
            chain_resolved={},
            config={},
            preflight=[],
            episodes=[ep],
            dataset_checks=[],
            summary={"overall_status": "pass"},
        )
        data = rr.to_json_dict()
        json.dumps(data, allow_nan=False)
        p = tmp_path / "r.json"
        with open(p, "w", encoding="utf-8") as fp:
            rr.write_json(fp)
        assert json.loads(p.read_text(encoding="utf-8"))["run_id"] == "r1"
