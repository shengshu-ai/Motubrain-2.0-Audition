# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Evidence-limited warnings stay unverified; fail and error keep meaning."""

from audition.quality.mask_sidecar import episode_filter_decision
from audition.reporting import EpisodeReport
from audition.reporting import FailureDescription
from audition.reporting import OperatorReport
from audition.reporting import build_counts
from audition.reporting import compute_overall_status
from audition.reporting import unverified_report
from audition.status import VERDICTS


def warning():
    return unverified_report("missing baseline", observed={"baseline": None})


def test_missing_evidence_warning_is_counted_without_claiming_verification():
    report = warning()
    assert VERDICTS == ("pass", "fail", "warn")
    assert report.validate() == []
    counts = build_counts([report])
    assert counts["warn"] == 1 and counts["completed"] == 0
    assert counts["executed"] == counts["unverified"] == 1
    assert "review" not in counts
    assert compute_overall_status([report]) == "incomplete"


def test_warning_does_not_hide_failure_or_execution_error():
    bad = warning()
    bad.verdict = "fail"
    bad.disposition = "rework"
    assert compute_overall_status([warning(), bad]) == "fail"
    error = OperatorReport.make(
        execution_status="error",
        reason_code="BROKEN",
        summary="decoder failed",
        error={"type": "RuntimeError"},
    )
    assert compute_overall_status([warning(), error]) == "incomplete"


def test_unverified_warning_blocks_acceptance_even_when_failure_is_optional():
    optional = warning()
    optional.verdict = "fail"
    optional.disposition = "rework"
    optional.required = False
    ep = EpisodeReport(
        input_id="ep",
        episode_id="ep",
        uri="/episode",
        input_format="mbdf",
        input_digest="x",
        conversion=None,
        operators=[warning(), optional],
        summary={"overall_status": "incomplete"},
    )
    decision = episode_filter_decision(ep)
    assert decision["decision"] == "incomplete"
    assert decision["defect_masks"] == []
    assert "EVIDENCE_INSUFFICIENT" in decision["reasons"]


def test_unchecked_required_operator_is_not_accepted():
    skipped = OperatorReport.make(
        execution_status="skipped",
        reason_code="NOT_SELECTED_FOR_SAMPLING",
        summary="not sampled",
    )
    skipped.selection = "not_selected"
    ep = EpisodeReport(
        input_id="ep",
        episode_id="ep",
        uri="/episode",
        input_format="mbdf",
        input_digest="x",
        conversion=None,
        operators=[warning(), skipped],
        summary={"overall_status": "not_evaluated"},
    )
    assert episode_filter_decision(ep)["decision"] == "incomplete"


def test_completed_candidate_warning_remains_distinct_from_missing_evidence():
    candidate = OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="warn",
        verification_status="complete",
        reason_code="CANDIDATE",
        summary="candidate review completed",
        failures=[
            FailureDescription(
                summary="candidate finding",
                detail="candidates for review found in the full check range",
                reason_code="CANDIDATE",
                observed={"candidates": 1},
            )
        ],
    )
    counts = build_counts([candidate])
    assert counts["completed"] == counts["warn"] == 1
    assert counts["unverified"] == 0
    assert compute_overall_status([candidate]) == "warn"
