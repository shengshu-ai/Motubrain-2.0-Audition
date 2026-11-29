# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Per-purpose quality gates over explicit time support.

A plan can declare several training purposes ("targets") for one episode,
each with its own timeline and thresholds. `target_gate_report` projects the
defect masks of earlier results onto the timeline of every target, measures
the flagged duration there and compares it with the thresholds of the target.
Masks are projected by overlap in real time (see
`audition.quality.temporal_masks`), never by index ratio.

The function is the building block of an aggregate operator that gates
purposes. No such operator ships with this package; a plugin can provide one.
"""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.quality import temporal_masks

_VERIFIED_STATES = ("complete", "not_applicable")


@dataclasses.dataclass
class _TargetGate:
    """Settings of one target and the evidence collected for it.

    Attributes:
        target: Name of the training purpose.
        config: Target configuration from the plan parameters.
        axis: Target ``timeline_id`` and ``domain``.
        support: Declared time support per timeline, with the target's own
            declarations overriding the plan-wide ones.
        clocks: Declared clock mappings, merged the same way.
        masks: Masks projected onto the target timeline.
        issues: Reasons why the target is not fully verified.
        sources: Instance ids that contributed a mask, one entry per mask.
    """

    target: str
    config: Mapping[str, Any]
    axis: dict[str, str]
    support: dict[str, Any]
    clocks: dict[str, Any]
    masks: list[reporting.MaskEvidence] = dataclasses.field(
        default_factory=list
    )
    issues: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    sources: list[str] = dataclasses.field(default_factory=list)


def target_gate_report(
    ctx: protocols.EvaluationContext,
    params: Mapping[str, Any],
    items: Sequence[tuple[str, reporting.OperatorReport]],
) -> reporting.OperatorReport:
    """Gates every declared target on the duration of its defects.

    Recognised parameters:
        targets: Mapping of target name to its configuration. A target
            declares ``timeline_id`` and may declare ``domain``,
            ``overlap_ratio``, ``max_invalid_ratio``,
            ``max_consecutive_invalid_s``, ``axis_support`` and
            ``clock_maps``.
        axis_support: Plan-wide time support per timeline.
        clock_maps: Plan-wide clock mappings per source timeline.
        mask_targets: Mapping of instance id to the targets its masks affect,
            for masks and reports that do not declare targets themselves.
        max_invalid_ratio: Default ratio threshold for every target.

    A target fails when its flagged duration is positive and reaches the
    ratio threshold or the consecutive-duration threshold. It warns when it
    does not fail but its evidence is incomplete, and passes otherwise.

    Args:
        ctx: Evaluation context whose view provides the timelines.
        params: Plan parameters as described above.
        items: ``(instance_id, report)`` pairs of the results to consume.

    Returns:
        A failing report when any target fails, an unverified warning when
        any target has incomplete evidence, otherwise a passing report. The
        per-target outcome is in ``observed["targets"]`` and the merged
        masks are in ``details["merged_masks"]``.
    """
    targets = params["targets"]
    observations = {}
    merged = []
    problems = []
    failures = []
    consumed = set()
    for target, config in targets.items():
        gate = _new_gate(target, config, params)
        for instance_id, report in items:
            if not reporting.report_applies(report, target):
                continue
            relevant = _collect_masks(ctx, params, gate, instance_id, report)
            state = reporting.verification_status(report)
            if state not in _VERIFIED_STATES:
                gate.issues.append(
                    {"instance_id": instance_id, "reason": state}
                )
            if relevant and report.result_kind == "measurement":
                consumed.add(instance_id)
        metrics, parts = _measure(ctx, gate)
        merged.extend(parts)
        if not gate.sources:
            gate.issues.append({"reason": "no_verified_mask_sources"})
        threshold = config.get(
            "max_invalid_ratio", params.get("max_invalid_ratio")
        )
        max_run = config.get("max_consecutive_invalid_s")
        if threshold is None and max_run is None:
            gate.issues.append({"reason": "gate_threshold_undeclared"})
        failed = _exceeds_thresholds(metrics, threshold, max_run)
        verdict = "fail" if failed else "warn" if gate.issues else "pass"
        observations[target] = {
            **metrics,
            "verdict": verdict,
            "verification_status": _verification_state(gate.issues, gate.masks),
            "timeline_id": gate.axis["timeline_id"],
            "domain": gate.axis["domain"],
            "issues": gate.issues,
        }
        problems.extend({"target": target, **issue} for issue in gate.issues)
        if failed:
            failures.append(
                reporting.FailureDescription(
                    summary=(
                        f"defect duration of target {target} reached the "
                        "declared threshold"
                    ),
                    detail=(
                        "defect union computed after projection onto "
                        "real-time support; sampling exclusions are not "
                        "mixed in"
                    ),
                    reason_code="SYS_GATE_THRESHOLD_EXCEEDED",
                    observed=metrics,
                    thresholds={
                        "max_invalid_ratio": threshold,
                        "max_consecutive_invalid_s": max_run,
                    },
                    evidence={"target": target},
                    suggestion=(
                        "fix the defects for this target or use only the "
                        "verified valid windows"
                    ),
                )
            )
    kwargs = {
        "observed": {"targets": observations},
        "details": {"merged_masks": merged, "issues": problems},
        "affected_targets": list(targets),
        "verification_status": _verification_state(problems, merged),
        "evidence": {
            "consumed_measurements": sorted(consumed),
            "coverage_complete": not bool(problems),
            "verification_performed": not bool(problems),
        },
    }
    if failures:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="fail",
            disposition="rework",
            reason_code=failures[0].reason_code,
            summary=failures[0].summary,
            failures=failures,
            **kwargs,
        )
    if problems:
        return reporting.unverified_report(
            "target defects counted, but evidence for some targets or "
            "time support is insufficient; aggregation not completed",
            **kwargs,
        )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=(
            "defect and consecutive defect durations of all declared targets "
            "are within thresholds"
        ),
        **kwargs,
    )


def _new_gate(
    target: str, config: Mapping[str, Any], params: Mapping[str, Any]
) -> _TargetGate:
    """Resolves the settings of one target from the plan parameters."""
    support = {
        **(params.get("axis_support") or {}),
        **(config.get("axis_support") or {}),
    }
    clocks = {
        **(params.get("clock_maps") or {}),
        **(config.get("clock_maps") or {}),
    }
    axis = {
        "timeline_id": config["timeline_id"],
        "domain": config.get("domain", "state_frame"),
    }
    return _TargetGate(
        target=target, config=config, axis=axis, support=support, clocks=clocks
    )


def _collect_masks(
    ctx: protocols.EvaluationContext,
    params: Mapping[str, Any],
    gate: _TargetGate,
    instance_id: str,
    report: reporting.OperatorReport,
) -> bool:
    """Projects the gating defect masks of one report onto the target.

    A mask counts for the target when the mask itself, the plan's
    ``mask_targets`` entry of the instance, or the report names the target.
    A mask without any declared target is recorded as an issue.

    Returns:
        Whether at least one mask of the report affects the target.
    """
    relevant = False
    for mask in report.masks:
        if mask.usage != "defect" or not mask.participates_in_gate:
            continue
        scope = (
            mask.affected_targets
            or (params.get("mask_targets") or {}).get(instance_id)
            or report.affected_targets
        )
        if not scope:
            gate.issues.append(
                {
                    "instance_id": instance_id,
                    "mask_id": mask.mask_id,
                    "reason": "mask_target_undeclared",
                }
            )
            continue
        if gate.target not in scope:
            continue
        relevant = True
        gate.sources.append(instance_id)
        _project(ctx, gate, instance_id, mask)
    return relevant


def _project(
    ctx: protocols.EvaluationContext,
    gate: _TargetGate,
    instance_id: str,
    mask: reporting.MaskEvidence,
) -> None:
    """Projects one mask onto the target timeline and records the outcome.

    A projection that fails for lack of evidence, or whose source timeline
    does not cover every target sample, is recorded as an issue.
    """
    try:
        projected = temporal_masks.project_mask(
            ctx.view,
            dataclasses.replace(mask, affected_targets=[gate.target]),
            gate.axis,
            axis_support=gate.support,
            clock_maps=gate.clocks,
            overlap_ratio=float(gate.config.get("overlap_ratio", 0.0)),
        )
        gate.masks.append(projected)
        if (projected.projection_coverage or {}).get("uncovered_target_frames"):
            gate.issues.append(
                {
                    "instance_id": instance_id,
                    "mask_id": mask.mask_id,
                    "reason": "source_coverage_incomplete",
                    **projected.projection_coverage,
                }
            )
    except (
        status.EvidenceInsufficientError,
        reporting.MaskMergeError,
    ) as exc:
        gate.issues.append(
            {
                "instance_id": instance_id,
                "mask_id": mask.mask_id,
                "reason": str(exc),
            }
        )


def _measure(
    ctx: protocols.EvaluationContext, gate: _TargetGate
) -> tuple[dict[str, float | None], list[dict[str, Any]]]:
    """Merges the projected masks and measures the flagged duration.

    Returns:
        The duration metrics of the target and the merged mask groups, each
        labelled with the target. Both are empty when the target timeline or
        the masks cannot be evaluated; the reason is recorded as an issue.
    """
    try:
        intervals, _ = temporal_masks.axis_intervals(
            ctx.view,
            gate.axis["timeline_id"],
            axis_support=gate.support,
            domain=gate.axis["domain"],
        )
        parts = reporting.merge_defect_masks(gate.masks)
        rle = parts[0]["rle"] if parts else []
        metrics = temporal_masks.duration_metrics(intervals, rle)
    except (
        status.EvidenceInsufficientError,
        reporting.MaskMergeError,
    ) as exc:
        gate.issues.append({"reason": str(exc)})
        return {}, []
    # Unobserved gaps cannot establish a continuous valid interval or a
    # complete invalid-duration denominator.
    if len(intervals) > 1 and (intervals[1:, 0] > intervals[:-1, 1]).any():
        gate.issues.append({"reason": "target_time_support_has_gaps"})
    for part in parts:
        part["target"] = gate.target
    return metrics, parts


def _exceeds_thresholds(
    metrics: Mapping[str, float | None],
    threshold: float | None,
    max_run: float | None,
) -> bool:
    """Returns whether a positive flagged duration reaches a threshold."""
    return metrics.get("invalid_duration_s", 0) > 0 and (
        threshold is not None
        and metrics["invalid_ratio"] >= threshold
        or max_run is not None
        and metrics["longest_invalid_duration_s"] >= max_run
    )


def _verification_state(issues: Sequence[Any], evidence: Sequence[Any]) -> str:
    """Returns the verification status given open issues and evidence."""
    if not issues:
        return "complete"
    return "partial" if evidence else "unverified"
