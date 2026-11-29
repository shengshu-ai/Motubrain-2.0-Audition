# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Sidecar files that carry quality results to training.

The RLE masks in a report serve auditing and human readers. Training code
(loss masking, window sampling) needs boolean tensors aligned with the rows
of ``state.pt`` and cannot parse a JSON report every epoch. This module
writes the merged defect masks to ``quality_mask.pt``: a single
``deps.torch.load`` returns ``{denominator_ref: bool[N]}`` together with the
provenance of the contributing masks. The caller chooses the output
directory. Writing to the task output or a published copy is recommended, so
that the original input stays untouched.

``filter.json`` (format ``quality-filter@2``) carries the structured decision
(``accept``, ``mask``, ``reject`` or ``incomplete``) and the defect intervals,
so that training code can decide what to do before it loads a mask.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import pathlib
from typing import Any

from audition import deps
from audition import reporting

SIDE_CAR_FORMAT = "quality-mask-sidecar@1"
FILTER_FORMAT = "quality-filter@2"

# Operator id of an aggregate operator that gates each training purpose and
# publishes the masks it projected onto the purpose's timeline. No such
# operator ships with this package; its reports are honoured when a plugin
# provides one.
_TARGET_GATE_OPERATOR_ID = "SYS-002"

_VERIFIED_STATES = ("complete", "not_applicable")


def rle_to_bool_tensor(
    length: int, rle: list[list[int]], index_origin: int = 0
) -> deps.torch.Tensor:
    """Expands closed RLE runs into a boolean tensor.

    Args:
        length: Length of the tensor.
        rle: Closed ``[first, last]`` runs in axis coordinates.
        index_origin: Axis coordinate of tensor index 0.

    Returns:
        A boolean tensor that is True inside the runs. Runs are clipped to
        the tensor.
    """
    flags = deps.torch.zeros(length, dtype=deps.torch.bool)
    for first, last in rle:
        lo = max(first - index_origin, 0)
        hi = min(last - index_origin, length - 1)
        if lo > hi:
            continue
        flags[lo : hi + 1] = True
    return flags


def write_quality_sidecar(
    target_dir: str | pathlib.Path,
    merged_masks: list[dict],
    *,
    filename: str = "quality_mask.pt",
) -> pathlib.Path:
    """Writes merged defect masks as a mask sidecar.

    Args:
        target_dir: Output directory; created when missing.
        merged_masks: Output of `reporting.merge_defect_masks`, which only
            contains defect masks that take part in the gate.
        filename: Name of the sidecar file.

    Returns:
        Path of the written file.

    Raises:
        reporting.MaskMergeError: If the groups do not share one axis. The
            constraint also holds for callers that merged groups separately.
    """
    # Reject separately merged groups that bypassed the common-axis check.
    reporting.merge_defect_masks(
        [
            _group_as_mask(
                group, f"merged:{index}", group.get("affected_targets", [])
            )
            for index, group in enumerate(merged_masks)
        ]
    )
    masks: dict[str, deps.torch.Tensor] = {}
    groups: list[dict] = []
    for group in merged_masks:
        ref = group["denominator_ref"]
        flags = rle_to_bool_tensor(
            group["length"], group["rle"], group.get("index_origin", 0)
        )
        masks[ref] = masks[ref] | flags if ref in masks else flags
        groups.append(
            {
                "denominator_ref": ref,
                "domain": group["domain"],
                "affected_targets": group.get("affected_targets", []),
                "timeline_id": group["timeline_id"],
                "defect_frames": int(flags.sum().item()),
                "contributing_masks": list(group.get("contributing_masks", [])),
            }
        )
    out_dir = pathlib.Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    deps.torch.save(
        {
            "format": SIDE_CAR_FORMAT,
            "masks": masks,
            "meta": {"contributing_groups": groups},
        },
        path,
    )
    return path


def _group_as_mask(
    group: Mapping[str, Any], mask_id: str, affected_targets: list[str]
) -> reporting.MaskEvidence:
    """Rebuilds a merged mask group as a gating defect mask."""
    return reporting.MaskEvidence(
        mask_id=mask_id,
        asset_id=group["denominator_ref"],
        domain=group["domain"],
        timeline_id=group["timeline_id"],
        time_base=group["time_base"],
        length=group["length"],
        index_origin=group.get("index_origin", 0),
        interval=group.get("interval", "closed"),
        usage="defect",
        participates_in_gate=True,
        denominator_ref=group["denominator_ref"],
        rle=group["rle"],
        affected_targets=affected_targets,
    )


def _maskable(report: reporting.OperatorReport) -> bool:
    """Returns whether masking alone can repair a failed result.

    Every failure must explicitly name, under ``fully_covered_by_masks`` in
    its evidence, non-empty gating masks of the same report that cover it
    completely. An ordinary mask reference does not prove full coverage.
    """
    if (
        report.execution_status != "completed"
        or report.verdict != "fail"
        or not report.failures
        or report.validate()
    ):
        return False
    if len({mask.mask_id for mask in report.masks}) != len(report.masks):
        return False
    gated = {
        mask.mask_id
        for mask in report.masks
        if mask.usage == "defect" and mask.participates_in_gate and mask.rle
    }
    for failure in report.failures:
        refs = (
            failure.evidence.get("fully_covered_by_masks")
            if isinstance(failure.evidence, dict)
            else None
        )
        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(ref, str) or ref not in gated for ref in refs)
        ):
            return False
    return True


def _gate_reports(
    ep_report: reporting.EpisodeReport, target: str | None
) -> list[reporting.OperatorReport]:
    """Returns the required results that apply to a target, as seen by it."""
    return [
        reporting.report_for_target(report, target)
        for report in ep_report.operators
        if report.required and reporting.report_applies(report, target)
    ]


def _export_masks(
    results: Sequence[reporting.OperatorReport], target: str | None
) -> list[dict]:
    """Returns the merged defect masks to export for a target.

    Args:
        results: Results that take part in the decision.
        target: Training purpose, or None for no specific purpose.

    Returns:
        The masks projected by a verified purpose gate when one exists for
        the target, otherwise the merged gating masks of the results.

    Raises:
        reporting.MaskMergeError: If the masks cannot be merged on one axis,
            or a purpose gate does not cover every non-empty mask.
    """
    gating = [
        mask
        for report in results
        for mask in report.masks
        if mask.rle
        and mask.usage == "defect"
        and mask.participates_in_gate
        and (
            target is None
            or not mask.affected_targets
            or target in mask.affected_targets
        )
    ]
    if target is not None:
        projected = _purpose_gate_masks(results, target, gating)
        if projected is not None:
            return projected
    return reporting.merge_defect_masks(gating)


def _purpose_gate_masks(
    results: Sequence[reporting.OperatorReport],
    target: str,
    gating: Sequence[reporting.MaskEvidence],
) -> list[dict] | None:
    """Returns the masks a verified purpose gate projected for a target.

    Returns:
        The non-empty projected mask groups of the first verified purpose
        gate that has groups for the target, or None when there is none.

    Raises:
        reporting.MaskMergeError: If a verified purpose gate does not cover
            every gating mask, or its groups do not share one axis.
    """
    source_ids = {(mask.mask_id, mask.asset_id) for mask in gating}
    gates = [
        report
        for report in results
        if report.operator_id == _TARGET_GATE_OPERATOR_ID
        and reporting.verification_status(report) == "complete"
        and ((report.observed or {}).get("targets") or {})
        .get(target, {})
        .get("verification_status")
        == "complete"
    ]
    for gate in gates:
        parts = [
            part
            for part in (gate.details or {}).get("merged_masks", [])
            if part.get("target") == target
        ]
        covered_ids = {
            (item["mask_id"], item["asset_id"])
            for part in parts
            for item in part.get("contributing_masks", [])
        }
        if not source_ids <= covered_ids:
            raise reporting.MaskMergeError(
                "purpose rollup does not cover every non-empty defect "
                "source in this report"
            )
        if parts:
            # Validate the projected axis contract as strictly as raw masks.
            reporting.merge_defect_masks(
                [
                    _group_as_mask(part, f"projected:{index}", [target])
                    for index, part in enumerate(parts)
                ]
            )
            return [part for part in parts if part["rle"]]
    return None


def episode_filter_decision(
    ep_report: reporting.EpisodeReport,
    *,
    merged_masks: list[dict] | None = None,
    mask_merge_error: reporting.MaskMergeError | None = None,
    target: str | None = None,
) -> dict:
    """Derives the training decision for one episode (``filter.json``).

    The decision is conservative and considers required results only;
    non-required results stay in the report but never block:

    * ``reject``: a result is an error or is quarantined, or the masks
      cannot be merged; or a result failed or was skipped and masking cannot
      repair it. A partial mask only resolves the defects it covers and does
      not excuse other failures.
    * ``incomplete``: verification of a result is not complete, a gating
      mask has no declared purpose, or a measurement was not consumed by a
      verified result.
    * ``mask``: every unresolved result is fully covered by mergeable defect
      masks, so training can apply loss masking from ``quality_mask.pt``.
    * ``accept``: every result passes, warns or is not applicable.

    Args:
        ep_report: Report of one episode.
        merged_masks: Merged masks the caller intends to export. They must
            equal the masks derived from the report; a mismatch is treated
            as a merge error.
        mask_merge_error: Merge error the caller already ran into.
        target: Training purpose the decision is made for.

    Returns:
        The ``filter.json`` payload. ``defect_masks`` is filled only for the
        ``mask`` decision.
    """
    results = list(ep_report.operators)
    gate_results = _gate_reports(ep_report, target)
    # Bind the exported masks to this report. Partial or stale masks supplied
    # by the caller cannot stand in for the masks that the report's failure
    # coverage declarations name.
    try:
        expected = _export_masks(gate_results, target)
        if merged_masks is not None and merged_masks != expected:
            raise reporting.MaskMergeError(
                "provided merged masks do not match the required reports "
                "for this episode"
            )
        merged_masks = expected
    except reporting.MaskMergeError as exc:
        mask_merge_error = exc
        merged_masks = []
    reasons = sorted(
        {
            report.reason_code
            for report in gate_results
            if report.reason_code
            and (
                report.verdict in ("fail", "warn")
                or report.execution_status == "error"
            )
        }
    )
    decision = _decide(
        gate_results,
        target,
        has_masks=bool(merged_masks),
        merge_failed=mask_merge_error is not None,
    )
    first = results[0] if results else None
    return {
        "format": FILTER_FORMAT,
        "run_id": (getattr(first, "run_id", "") or "") if first else "",
        "episode_id": ep_report.episode_id,
        "input_id": ep_report.input_id,
        "overall_status": ep_report.summary.get("overall_status"),
        "decision": decision,
        "target": target,
        "reasons": reasons,
        "defect_masks": [
            {
                "denominator_ref": group["denominator_ref"],
                "domain": group["domain"],
                "timeline_id": group["timeline_id"],
                "rle": list(group["rle"]),
            }
            for group in (merged_masks or [])
            if decision == "mask"
        ],
        "mask_merge_error": str(mask_merge_error) if mask_merge_error else None,
        "checked_at": (getattr(first, "checked_at", "") or "") if first else "",
    }


def _decide(
    gate_results: Sequence[reporting.OperatorReport],
    target: str | None,
    *,
    has_masks: bool,
    merge_failed: bool,
) -> str:
    """Returns the decision for the required results of one episode."""
    if merge_failed or any(
        report.execution_status == "error" or report.disposition == "quarantine"
        for report in gate_results
    ):
        return "reject"
    if _verification_incomplete(gate_results, target):
        return "incomplete"
    # Measurements carry no verdict of their own; whether they were consumed
    # is part of the completeness check above.
    unresolved = [
        report
        for report in gate_results
        if not _resolved(report) and report.result_kind != "measurement"
    ]
    if has_masks and all(_maskable(report) for report in unresolved):
        return "mask"
    return "reject" if unresolved else "accept"


def _resolved(report: reporting.OperatorReport) -> bool:
    """Returns whether a result needs no repair before the data is used."""
    return report.execution_status == "not_applicable" or (
        report.execution_status == "completed"
        and report.verdict in ("pass", "warn")
    )


def _verification_incomplete(
    gate_results: Sequence[reporting.OperatorReport], target: str | None
) -> bool:
    """Returns whether the results do not establish a verified decision."""
    unknown_scope = any(
        target is None or not mask.affected_targets
        for report in gate_results
        for mask in report.masks
        if mask.usage == "defect" and mask.participates_in_gate
    )
    if unknown_scope or any(
        reporting.verification_status(report) not in _VERIFIED_STATES
        for report in gate_results
    ):
        return True
    consumed = {
        instance_id
        for report in gate_results
        if reporting.verification_status(report) == "complete"
        for instance_id in (report.evidence or {}).get(
            "consumed_measurements", []
        )
    }
    return any(
        not report.instance_id or report.instance_id not in consumed
        for report in gate_results
        if report.result_kind == "measurement"
    )


def _bind_run_context(
    payload: dict,
    ep_report: reporting.EpisodeReport,
    target: str | None,
    run_report: reporting.RunReport | None,
) -> dict:
    """Binds an episode decision to the run that produced it.

    One episode cannot establish run or dataset acceptance by itself. The
    decision is downgraded to ``incomplete`` when the run context is missing
    or unverified, and to ``reject`` when a required run-level or
    dataset-level check failed.

    Args:
        payload: Payload from `episode_filter_decision`; updated in place.
        ep_report: Report of the episode.
        target: Training purpose of the decision.
        run_report: Report of the run that contains the episode, if known.

    Returns:
        The updated payload.
    """
    problems, dataset_failure = _context_problems(ep_report, target, run_report)
    if run_report is not None:
        payload["execution_fingerprint"] = run_report.execution_fingerprint
        payload["plan_id"] = run_report.plan_resolved.get("plan_id")
        payload["plan_version"] = run_report.plan_resolved.get("version")
    payload["input_digest"] = ep_report.input_digest
    payload["context_issues"] = sorted(set(problems))
    if dataset_failure:
        payload["decision"] = "reject"
        payload["reasons"] = sorted(
            set(payload["reasons"] + ["DATASET_OR_PREFLIGHT_FAILURE"])
        )
    elif problems and payload["decision"] != "reject":
        payload["decision"] = "incomplete"
    if payload["decision"] != "mask":
        payload["defect_masks"] = []
    return payload


def _context_problems(
    ep_report: reporting.EpisodeReport,
    target: str | None,
    run_report: reporting.RunReport | None,
) -> tuple[list[str], bool]:
    """Collects what keeps an episode decision from being verified.

    Returns:
        The problem codes, and whether a required run-level or dataset-level
        check that applies to the target failed.
    """
    problems = []
    dataset_failure = False
    if not target:
        problems.append("training_target_undeclared")
    if not any(
        report.required
        and reporting.report_applies(report, target)
        and report.selection == "selected"
        for report in ep_report.operators
    ):
        problems.append("no_required_checks_for_target")
    if run_report is None:
        problems.append("run_context_missing")
        return problems, dataset_failure
    if (
        not run_report.report_complete
        or run_report.run_status != "completed"
        or run_report.run_errors
    ):
        problems.append("run_incomplete")
    if run_report.config.get("mode") not in ("full", "filter"):
        problems.append("filter_stage_not_verified")
    if not run_report.execution_fingerprint or not ep_report.input_digest:
        problems.append("fingerprint_or_input_digest_missing")
    matching = [
        episode
        for episode in run_report.episodes
        if episode.input_id == ep_report.input_id
    ]
    if (
        len(matching) != 1
        or matching[0].to_json_dict() != ep_report.to_json_dict()
    ):
        problems.append("episode_report_not_bound_to_run")
    for report in [*run_report.preflight, *run_report.dataset_checks]:
        if not report.required or not reporting.report_applies(report, target):
            continue
        if report.verdict == "fail":
            dataset_failure = True
        elif reporting.verification_status(report) not in _VERIFIED_STATES:
            problems.append("run_or_dataset_check_incomplete")
    return problems, dataset_failure


def _write_filter_payload(
    target_dir: str | pathlib.Path, payload: dict, filename: str
) -> pathlib.Path:
    """Writes a decision payload as strict UTF-8 JSON."""
    out_dir = pathlib.Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def export_episode_sidecars(
    ep_report: reporting.EpisodeReport,
    target_dir: str | pathlib.Path,
    *,
    mask_filename: str = "quality_mask.pt",
    filter_filename: str = "filter.json",
    target: str | None = None,
    run_report: reporting.RunReport | None = None,
) -> dict:
    """Writes the training sidecars of one inspected episode.

    ``filter.json`` is always written and keeps the decision and any merge
    error. ``quality_mask.pt`` is written only for the ``mask`` decision; a
    mask file left by an earlier export is removed otherwise.

    Args:
        ep_report: Report of the episode.
        target_dir: Output directory.
        mask_filename: Name of the mask sidecar.
        filter_filename: Name of the decision file.
        target: Training purpose the sidecars are exported for.
        run_report: Report of the run that contains the episode. Without it
            the decision cannot be better than ``incomplete``.

    Returns:
        ``{"quality_mask": path or None, "filter": path}``.
    """
    merged: list = []
    merge_error: reporting.MaskMergeError | None = None
    try:
        # Empty masks flag no frames and need no cross-axis mapping.
        # Non-required results take no part in the decision.
        merged = _export_masks(_gate_reports(ep_report, target), target)
    except reporting.MaskMergeError as exc:
        merge_error = exc
    payload = episode_filter_decision(
        ep_report,
        merged_masks=merged,
        mask_merge_error=merge_error,
        target=target,
    )
    payload = _bind_run_context(payload, ep_report, target, run_report)
    quality_mask = None
    if payload["decision"] == "mask":
        quality_mask = write_quality_sidecar(
            target_dir, merged, filename=mask_filename
        )
    else:
        # A mask from an earlier export must not survive a later reject,
        # incomplete or accept decision.
        (pathlib.Path(target_dir) / mask_filename).unlink(missing_ok=True)
    filter_path = _write_filter_payload(target_dir, payload, filter_filename)
    return {"quality_mask": quality_mask, "filter": filter_path}
