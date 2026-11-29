# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Purpose-specific gates and sidecars must preserve incomplete evidence."""

from __future__ import annotations

import json

from audition.quality.mask_sidecar import episode_filter_decision
from audition.quality.mask_sidecar import export_episode_sidecars
from audition.reporting import EpisodeReport
from audition.reporting import FailureDescription
from audition.reporting import MaskEvidence
from audition.reporting import OperatorReport
from audition.reporting import full_axis_denominator
from audition.reporting import measurement_report
from audition.reporting import unverified_report
from audition.reporting import verification_status

MS = 1_000_000


class ClockView:
    def __init__(self, *, video_clock="sensor"):
        self.axes = {
            "state": {
                "timestamp_ns": [i * 4 * MS for i in range(25)],
                "clock_id": "sensor",
                "unit": "ns",
            },
            "video": {
                "timestamp_ns": [0, 33 * MS, 66 * MS],
                "clock_id": video_clock,
                "unit": "ns",
            },
        }

    def load_timestamps(self, axis):
        return self.axes[axis]


def _mask(name, *, targets=("action",), rle=None):
    return MaskEvidence(
        mask_id=name,
        asset_id="pose",
        timeline_id="state",
        domain="state_frame",
        time_base="frame_index",
        length=25,
        usage="defect",
        denominator_ref=full_axis_denominator("state"),
        rle=[] if rle is None else rle,
        participates_in_gate=True,
        affected_targets=list(targets),
    )


def _report(name, *, targets=(), masks=(), verdict="pass"):
    failures = (
        []
        if verdict == "pass"
        else [
            FailureDescription(
                summary="confirmed target defect",
                detail="requirement of the declared target violated",
                reason_code="CONFIRMED_DEFECT",
                observed={"bad_samples": 1},
                evidence={"fully_covered_by_masks": [m.mask_id for m in masks]},
            )
        ]
    )
    report = OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="accept" if verdict == "pass" else "rework",
        summary="target check completed",
        reason_code=None if verdict == "pass" else "CONFIRMED_DEFECT",
        failures=failures,
        verification_status="complete",
        masks=list(masks),
    )
    report.instance_id = name
    report.affected_targets = list(targets)
    assert report.validate() == []
    return report


def _params(target="action", *, threshold=0.1, axis="state"):
    return {
        "max_invalid_ratio": threshold,
        "targets": {
            target: {
                "timeline_id": axis,
                "domain": "state_frame" if axis == "state" else "video_frame",
                "max_invalid_ratio": threshold,
            }
        },
        "axis_support": {
            "state": {"sample_duration_ns": 4 * MS},
            "video": {"sample_duration_ns": [33 * MS, 33 * MS, 34 * MS]},
        },
        "clock_maps": {},
        "mask_targets": {},
    }


def _unverified(report):
    assert report.verdict == "warn"
    assert verification_status(report) in ("unverified", "partial")
    assert report.evidence["verification_performed"] is False


def _episode(reports):
    return EpisodeReport(
        input_id="input",
        episode_id="episode",
        uri="/unused",
        input_format="mbdf",
        input_digest="test",
        conversion=None,
        operators=list(reports),
        summary={"overall_status": "fail"},
    )


def test_report_affected_targets_survive_serialization():
    report = _report("action", targets=["action"])
    rebuilt = OperatorReport.from_json_dict(report.to_json_dict())
    assert rebuilt.affected_targets == ["action"]


def test_sidecar_filters_report_and_mask_scope_for_requested_purpose():
    action = _report(
        "action",
        targets=["action"],
        verdict="fail",
        masks=[_mask("action-bad", rle=[[1, 1]])],
    )
    observation = _report("observation", targets=["observation"])
    ep = _episode([action, observation])
    result = episode_filter_decision(ep, target="observation")
    assert result["decision"] == "accept"
    assert result["defect_masks"] == []
    assert "CONFIRMED_DEFECT" not in result["reasons"]
    result = episode_filter_decision(ep, target="action")
    assert result["decision"] == "mask"
    assert result["defect_masks"][0]["rle"] == [[1, 1]]


def test_sidecar_does_not_ignore_a_common_failure_with_unknown_purpose():
    unknown = _report("shared", verdict="fail")
    observation = _report("observation", targets=["observation"])
    result = episode_filter_decision(
        _episode([unknown, observation]), target="observation"
    )
    assert result["decision"] == "reject"


def test_sidecar_unverified_warning_is_incomplete_and_emits_no_masks(tmp_path):
    missing = unverified_report(
        "required timeline missing; verification incomplete"
    )
    # An unrelated, fully covered defect must not let masking bypass the missing
    # prerequisite. Exercise the actual disk export as well as the payload.
    defect = _report(
        "defect", verdict="fail", masks=[_mask("bad", rle=[[1, 1]])]
    )
    ep = _episode([missing, defect])
    decision = episode_filter_decision(ep)
    assert decision["decision"] == "incomplete"
    assert decision["defect_masks"] == []
    output = export_episode_sidecars(ep, tmp_path)
    assert output["quality_mask"] is None
    assert not (tmp_path / "quality_mask.pt").exists()
    assert json.loads(output["filter"].read_text())["decision"] == "incomplete"


def test_target_selection_does_not_hide_common_unverified_warning():
    common = unverified_report("shared clock evidence missing")
    observation = _report("observation", targets=["observation"])
    result = episode_filter_decision(
        _episode([common, observation]), target="observation"
    )
    assert result["decision"] == "incomplete"
    assert result["defect_masks"] == []


def test_measurement_without_final_purpose_gate_cannot_be_accepted_or_exported(
    tmp_path,
):
    measured = measurement_report(
        "statistics and masks done; target gating not yet run",
        masks=[_mask("observed-candidate", rle=[[1, 1]])],
    )
    measured.affected_targets = ["action"]
    ep = _episode([measured])
    result = episode_filter_decision(ep, target="action")
    assert result["decision"] == "incomplete"
    assert result["defect_masks"] == []
    exported = export_episode_sidecars(ep, tmp_path)
    assert exported["quality_mask"] is None
    assert not (tmp_path / "quality_mask.pt").exists()


def _corrupt_container(*, targets):
    report = _report("broken-container", targets=targets, verdict="fail")
    report.reason_code = "CONTAINER_CORRUPTED"
    report.failures[0].reason_code = "CONTAINER_CORRUPTED"
    report.disposition = "quarantine"
    return report
