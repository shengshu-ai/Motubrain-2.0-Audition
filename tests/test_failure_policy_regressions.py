# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

from audition.quality.chain import _described_report
from audition.quality.chain import apply_failure_policy
from audition.quality.plan import PlannedOperator
from audition.reporting import FailureDescription
from audition.reporting import OperatorReport
from audition.status import MISSING_REQUIRED_ASSET
from audition.status import DataDefectError


def test_required_failure_cannot_be_downgraded_to_advisory():
    report = OperatorReport.make(
        execution_status="completed",
        verdict="fail",
        disposition="rework",
        reason_code="CONFIRMED",
        summary="confirmed defect",
        failures=[
            FailureDescription(
                summary="defect",
                detail="confirmed",
                reason_code="CONFIRMED",
                observed={"count": 1},
                suggestion="repair",
            )
        ],
    )
    plan = PlannedOperator("check", "FLT-001", required=True, on_fail="warn")
    assert apply_failure_policy(report, plan).verdict == "fail"


def test_permission_error_hidden_inside_missing_exception_is_execution_error():
    exc = DataDefectError("cannot read", reason_code=MISSING_REQUIRED_ASSET)
    exc.__cause__ = PermissionError("permission denied")
    report = _described_report(exc, "fail", elapsed=0)
    assert report.execution_status == "error"
    assert report.verdict is None


def test_obsolete_quality_mask_is_removed_when_decision_becomes_incomplete(
    tmp_path,
):
    from audition.quality.mask_sidecar import export_episode_sidecars
    from audition.reporting import EpisodeReport
    from audition.reporting import unverified_report

    old = tmp_path / "quality_mask.pt"
    old.write_bytes(b"obsolete")
    ep = EpisodeReport(
        input_id="ep",
        episode_id="ep",
        uri="/ep",
        input_format="mbdf",
        input_digest="digest",
        conversion=None,
        operators=[unverified_report("missing")],
        summary={"overall_status": "incomplete"},
    )
    result = export_episode_sidecars(ep, tmp_path)
    assert result["quality_mask"] is None
    assert not old.exists()


def test_dataset_skipped_inputs_cannot_count_as_verified_completion():
    from audition.quality.chain import DatasetFinalizeHandler
    from audition.reporting import verification_status

    report = OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary="partial data assessed",
    )
    coverage = {
        "expected": 2,
        "completed": 1,
        "error": 0,
        "skipped": 1,
        "incomplete_inputs": [{"input_id": "missing"}],
    }
    result = DatasetFinalizeHandler._apply_coverage("dataset", report, coverage)
    assert result.verdict == "warn"
    assert verification_status(result) == "partial"


def test_worker_runner_clone_preserves_resolved_suite_without_reinitializing():
    from audition.quality.runner import Runner
    from audition.quality.runner import _runner_for_worker

    def callback(event):
        del event

    original = Runner(suite="all", workers=2, on_event=callback)
    worker = _runner_for_worker(original)
    assert worker is not original
    assert worker.on_event is None
    assert worker.plan is original.plan
    assert worker.suite == "all"
    assert original.on_event is callback


def test_epoch_nanoseconds_preserve_adjacent_submicrosecond_samples():
    from audition.quality.temporal_masks import axis_intervals

    class View:
        def load_timestamps(self, axis):
            return {
                "timestamp_ns": [
                    1_700_000_000_000_000_000,
                    1_700_000_000_000_000_100,
                ],
                "sample_duration_ns": 50,
                "clock_id": "sensor",
            }

    intervals, _ = axis_intervals(View(), "state")
    assert int(intervals[1, 0] - intervals[0, 0]) == 100
    assert int(intervals[0, 1] - intervals[0, 0]) == 50


def _sidecar_episode():
    from audition.reporting import EpisodeReport

    result = OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary="verified",
        verification_status="complete",
    )
    result.instance_id = "check"
    result.affected_targets = ["action"]
    return EpisodeReport(
        input_id="ep",
        episode_id="ep",
        uri="/ep",
        input_format="mbdf",
        input_digest="abc",
        conversion=None,
        operators=[result],
        summary={"overall_status": "pass"},
    )


def test_sidecar_without_run_context_is_incomplete(tmp_path):
    import json

    from audition.quality.mask_sidecar import export_episode_sidecars

    output = export_episode_sidecars(
        _sidecar_episode(), tmp_path, target="action"
    )
    assert json.loads(output["filter"].read_text())["decision"] == "incomplete"


def test_sidecar_rejects_failed_dataset_context(tmp_path):
    import json

    from audition.quality.mask_sidecar import export_episode_sidecars
    from audition.reporting import RunReport

    ep = _sidecar_episode()
    failure = OperatorReport.make(
        execution_status="completed",
        verdict="fail",
        disposition="rework",
        reason_code="DATASET_DEFECT",
        summary="dataset invalid",
        failures=[
            FailureDescription(
                summary="invalid",
                detail="dataset failure",
                reason_code="DATASET_DEFECT",
                observed={"count": 1},
                suggestion="repair",
            )
        ],
    )
    report = RunReport(
        run_id="run",
        execution_fingerprint="fp",
        config={"mode": "filter"},
        episodes=[ep],
        dataset_checks=[failure],
    )
    output = export_episode_sidecars(
        ep, tmp_path, target="action", run_report=report
    )
    assert json.loads(output["filter"].read_text())["decision"] == "reject"


def test_sidecar_acceptance_is_bound_to_complete_run_and_target(tmp_path):
    import json

    from audition.quality.mask_sidecar import export_episode_sidecars
    from audition.reporting import RunReport

    ep = _sidecar_episode()
    report = RunReport(
        run_id="run",
        execution_fingerprint="fp",
        config={"mode": "filter"},
        episodes=[ep],
    )
    output = export_episode_sidecars(
        ep, tmp_path, target="action", run_report=report
    )
    result = json.loads(output["filter"].read_text())
    assert result["decision"] == "accept"
    assert result["execution_fingerprint"] == "fp"
    assert result["input_digest"] == "abc"


def test_sidecar_blocks_incomplete_run_and_foreign_episode(tmp_path):
    from copy import deepcopy
    import json

    from audition.quality.mask_sidecar import export_episode_sidecars
    from audition.reporting import RunReport

    ep = _sidecar_episode()
    changed = deepcopy(ep)
    changed.input_digest = "other"
    report = RunReport(
        run_id="run",
        report_complete=False,
        execution_fingerprint="fp",
        config={"mode": "filter"},
        episodes=[ep],
    )
    result = export_episode_sidecars(
        changed, tmp_path, target="action", run_report=report
    )
    data = json.loads(result["filter"].read_text())
    assert data["decision"] == "incomplete"
    assert {"run_incomplete", "episode_report_not_bound_to_run"} <= set(
        data["context_issues"]
    )
