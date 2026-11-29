# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-030: exhaustive finiteness scan of numeric signals.

Scans every numeric signal that the data view exposes for NaN, +Inf and
-Inf. The scan covers every tensor node of the state container, including
tensors nested in dicts, lists and tuples; the values are flattened and
tested in full, and no tensor may be skipped. Integer and boolean tensors
cannot hold non-finite values and are not counted as checked elements.

Validity masks are non-floating-point tensors stored next to a signal in the
same container:

* ``<signal>__valid__``: convention of the MBDF view (bool or uint8, 1 means
  valid).
* ``<signal>_mask``: convention of the inspection plan (True means valid).

When both exist they are combined with a logical AND. A mask with the shape
of the signal applies element by element. A mask of shape ``[T]`` whose
length equals the leading dimension of the signal is broadcast per frame. A
mask of any other shape cannot be aligned: the whole tensor is scanned and
the mismatch is recorded under ``mask_warnings``, because checking too much
is safer than checking too little.

Tensors whose leading dimension equals the episode frame count ``T`` mark
the frames that hold non-finite values in a gating defect mask on the state
frame axis. Tensors that are not aligned with that axis, such as calibration
constants, are still counted and judged, but their defects cannot be
attributed to frames; they are listed under ``unaligned_signals``.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import TYPE_CHECKING, Any

from audition import dataview
from audition import deps
from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs

NUMERICAL_VALUE_NAN_DETECTED = "NUMERICAL_VALUE_NAN_DETECTED"
NUMERICAL_VALUE_INF_DETECTED = "NUMERICAL_VALUE_INF_DETECTED"

_MASK_ID = "EXT-030:state"
_ABSENT_METADATA = ("missing", "unbound", "unsupported")
_MAX_LISTED_FRAMES = 20
_MAX_LISTED_SIGNALS = 20

if TYPE_CHECKING:
    _NamedTensors = list[tuple[str, deps.torch.Tensor]]
else:
    _NamedTensors = list


@dataclasses.dataclass
class _ScanResult:
    """Outcome of scanning the selected tensors.

    Attributes:
        per_signal: One record per scanned tensor with its counts.
        unaligned: Paths of defective tensors that have no frame axis.
        mask_warnings: Validity masks that were ignored because their shape
            does not fit the signal.
        totals: Element counts summed over all tensors, under the keys
            ``checked``, ``nan``, ``pos_inf`` and ``neg_inf``.
        frame_bad: Boolean tensor over the episode frames; True where any
            frame-aligned tensor holds a non-finite value.
    """

    per_signal: list[dict[str, Any]]
    unaligned: list[str]
    mask_warnings: list[dict[str, Any]]
    totals: collections.Counter[str]
    frame_bad: deps.torch.Tensor


class FullSignalFinitenessCheck(protocols.Operator):
    """Checks that all floating-point and complex signal values are finite.

    Every selected numeric signal is scanned in full for NaN, +Inf and
    -Inf; positions that a validity mask marks as invalid are skipped.
    Non-finite values in frame-aligned signals are reported per frame as a
    gating defect mask.

    The verdict is decided as follows:

    * Fail when non-finite values exist and their share of the checked
      elements exceeds ``max_nan_inf_ratio``. The reason code is
      ``NUMERICAL_VALUE_NAN_DETECTED`` when any NaN was found, otherwise
      ``NUMERICAL_VALUE_INF_DETECTED``.
    * Warn (unverified) when the scan does not cover every required signal,
      because a selection or an exclusion left part of it out.
    * Pass otherwise; non-finite frames below the ratio limit are still
      recorded in the mask.

    The operator applies to every format and has no not-applicable outcome.
    A selected signal that does not exist is a data defect.

    Plan parameters (see `params_spec`):
        signals: Signals to scan, as top-level keys or ``a/b`` paths; None
            scans all of them.
        required_signals: Numeric paths that must be scanned. Exclusions
            cannot waive their coverage.
        exclude_signals: Signals to leave out, as top-level keys or path
            prefixes.
        max_nan_inf_ratio: Upper limit of the share of non-finite elements
            among the checked elements.
    """

    operator_id = "EXT-030"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("*",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                # Nullable array: the supported schema subset has no type
                # unions, so "type" is left undeclared.
                "signals": {
                    "items": {"type": "string"},
                    "default": None,
                    "description": (
                        "Signals to scan (top-level keys or a/b paths); None "
                        "= all"
                    ),
                },
                "required_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": (
                        "Mandatory numeric paths; "
                        "exclusions cannot waive coverage"
                    ),
                },
                "exclude_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": (
                        "Excluded signals (top-level keys or path prefixes)"
                    ),
                },
                "max_nan_inf_ratio": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.0,
                    "description": (
                        "Maximum share of non-finite elements among checked "
                        "elements"
                    ),
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the operator reads every signal of the episode."""
        return protocols.AssetRequirements(
            objects=(dataview.DataRef("signal", "*"),),
            note="Enumerate all numeric objects through the data contract",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Scans the selected signals and reports non-finite values.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A fail, warn or pass report as described in the class docstring.
            The report carries the per-signal counts, the coverage of the
            required signals and, when the episode has a frame axis, the
            defect mask.

        Raises:
            status.DataDefectError: If a declared numeric object cannot be
                read as numbers, or a selected signal does not exist (reason
                code ``MISSING_REQUIRED_ASSET``).
            dataview.DataAccessError: If the signals or the episode metadata
                cannot be read for a reason other than absence.
        """
        params = self.params
        selected = params.get("signals") or None
        exclude = list(params.get("exclude_signals") or [])
        max_ratio = float(params.get("max_nan_inf_ratio", 0.0) or 0.0)
        view = ctx.view

        tensors, masks = _load_numeric(view)
        metadata = _read_episode_metadata(view)
        coverage_evidence = _coverage_evidence(
            tensors, selected, exclude, _required_signals(params, metadata)
        )
        uncovered = coverage_evidence["numeric_coverage"]["uncovered"]
        tensors = _select_tensors(tensors, selected, exclude)

        frame_count, frame_axis = _frame_axis(metadata)
        scan = _scan_tensors(tensors, masks, frame_count)
        totals = scan.totals
        bad_count = totals["nan"] + totals["pos_inf"] + totals["neg_inf"]
        ratio = bad_count / totals["checked"] if totals["checked"] else 0.0
        bad_frames = int(scan.frame_bad.sum())
        observed = {
            "signals_scanned": len(tensors),
            "checked_elements": totals["checked"],
            "nan_count": totals["nan"],
            "pos_inf_count": totals["pos_inf"],
            "neg_inf_count": totals["neg_inf"],
            "nan_inf_ratio": ratio,
            "bad_frames": bad_frames,
            "frame_count": frame_count,
        }
        mask = _frame_mask(scan.frame_bad, frame_count, frame_axis)
        report_fields = {
            "observed": observed,
            "thresholds": {
                "nan_inf_ratio": {"operator": "<=", "value": max_ratio}
            },
            "masks": [mask] if frame_count else [],
            "details": {
                "per_signal": scan.per_signal,
                "unaligned_signals": scan.unaligned,
                "mask_warnings": scan.mask_warnings,
                "excluded": exclude,
                "selected": selected,
            },
            "evidence": coverage_evidence,
        }

        if bad_count and ratio > max_ratio:
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="fail",
                disposition="rework",
                reason_code=(
                    NUMERICAL_VALUE_NAN_DETECTED
                    if totals["nan"]
                    else NUMERICAL_VALUE_INF_DETECTED
                ),
                summary=(
                    "numeric data contains non-finite values: NaN "
                    f"{totals['nan']}, +Inf {totals['pos_inf']}, -Inf "
                    f"{totals['neg_inf']}; {ratio:.4%} of checked elements "
                    f"across {bad_frames} frames"
                ),
                failures=_failures(scan, ratio, max_ratio, observed),
                **report_fields,
            )
        if uncovered:
            return reporting.unverified_report(
                "not all required numeric objects are covered", **report_fields
            )
        if bad_count:
            summary = (
                f"non-finite ratio {ratio:.4%} within threshold "
                f"{max_ratio:.4%} (defective frames added to the mask)"
            )
        else:
            summary = (
                f"all {totals['checked']} valid elements of {len(tensors)} "
                "float signals are finite"
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=summary,
            **report_fields,
        )


def _is_scannable(tensor: deps.torch.Tensor) -> bool:
    """Returns whether the tensor dtype can hold non-finite values."""
    return tensor.is_floating_point() or tensor.is_complex()


def _matches(path: str, names: list[str]) -> bool:
    """Returns whether the path equals a name or lies below one."""
    return any(path == name or path.startswith(name + "/") for name in names)


def _load_numeric(
    view: protocols.EpisodeView,
) -> tuple[_NamedTensors, dict[str, _NamedTensors]]:
    """Reads every floating-point or complex signal and its validity masks.

    Args:
        view: Episode view that lists and reads the signals.

    Returns:
        A tuple of the signals as (path, tensor) pairs and a mapping from a
        signal path to its validity masks as (mask name, tensor) pairs. A
        path joins the signal name and its nested keys with "/". Validity
        tensors with a floating-point dtype are not treated as masks.

    Raises:
        status.DataDefectError: If a declared numeric object cannot be
            converted to a tensor.
    """
    tensors: _NamedTensors = []
    masks: dict[str, _NamedTensors] = {}
    used_paths = set()
    for ref in view.list_data("signal"):
        descriptor = view.describe_data(ref)
        if descriptor.dtype and not any(
            kind in descriptor.dtype for kind in ("float", "complex")
        ):
            # Integer and boolean values cannot be NaN or infinite.
            continue
        data = view.read_data(ref)
        path = "/".join(str(part) for part in (ref.name, *ref.path))
        if path in used_paths:
            path = repr((ref.name, ref.path))
        used_paths.add(path)
        try:
            value = deps.torch.as_tensor(data.value)
        except (TypeError, ValueError) as exc:
            raise status.DataDefectError(
                "declared numeric object cannot be read as numbers",
                observed={"signal": path},
            ) from exc
        tensors.append((path, value))
        for mask_ref in data.descriptor.validity:
            mask = deps.torch.as_tensor(view.read_data(mask_ref).value)
            if not _is_scannable(mask):
                masks.setdefault(path, []).append((mask_ref.name, mask))
    return tensors, masks


def _read_episode_metadata(view: protocols.EpisodeView) -> dict[str, Any]:
    """Returns the episode metadata, or an empty dict when it is absent.

    Raises:
        dataview.DataAccessError: If the metadata cannot be read for a
            reason other than being missing, unbound or unsupported.
    """
    try:
        metadata = view.read_data(dataview.DataRef("metadata", "episode")).value
    except dataview.DataAccessError as exc:
        if exc.availability not in _ABSENT_METADATA:
            raise
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _frame_axis(metadata: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    """Returns the episode frame count and the description of its axis.

    Frame-aligned masks are produced only when the metadata states both a
    positive frame count and the frame axis of the data. Streams that are
    not mapped to that axis still contribute to the verdict, but their
    defects are never offered for masking.

    Returns:
        A tuple of the frame count and the axis description, or ``(0,
        None)`` when either is absent.
    """
    frame_count = metadata.get("frame_count")
    axis = metadata.get("data_frame_axis")
    if type(frame_count) is int and frame_count > 0 and axis:
        return frame_count, axis
    return 0, None


def _required_signals(
    params: dict[str, Any], metadata: dict[str, Any]
) -> list[str]:
    """Returns the required paths from the plan and the episode metadata.

    The plan parameter ``required_signals`` comes first, followed by the
    ``required_numeric_signals`` of the metadata quality context; duplicates
    are dropped.
    """
    from_metadata = (metadata.get("quality_context") or {}).get(
        "required_numeric_signals"
    )
    return list(
        dict.fromkeys(
            [*(params.get("required_signals") or []), *(from_metadata or [])]
        )
    )


def _coverage_evidence(
    tensors: _NamedTensors,
    selected: list[str] | None,
    exclude: list[str],
    required: list[str],
) -> dict[str, Any]:
    """Describes how far the scan covers the required signals.

    A required name is uncovered when no scanned path matches it, or when
    some path below it is left out by the selection or an exclusion.

    Args:
        tensors: All numeric signals of the episode.
        selected: Signals named by the plan, or None for all.
        exclude: Signals excluded by the plan.
        required: Required signal names.

    Returns:
        The evidence dict with the ``numeric_coverage`` record. When a
        required name is uncovered, the evidence also states that the
        verification was not performed and that acceptance is incomplete.
    """
    inventory = [path for path, _ in tensors]
    checked_paths = [
        path
        for path in inventory
        if (not selected or _matches(path, selected))
        and not _matches(path, exclude)
    ]
    uncovered = [
        name
        for name in required
        if not any(_matches(path, [name]) for path in checked_paths)
        or any(
            _matches(path, [name]) and path not in checked_paths
            for path in inventory
        )
    ]
    evidence: dict[str, Any] = {
        "numeric_coverage": {
            "required": required,
            "inventory": inventory,
            "checked_paths": checked_paths,
            "uncovered": uncovered,
        }
    }
    if uncovered:
        evidence.update(
            verification_performed=False, acceptance_status="incomplete"
        )
    return evidence


def _select_tensors(
    tensors: _NamedTensors, selected: list[str] | None, exclude: list[str]
) -> _NamedTensors:
    """Returns the tensors to scan after selection and exclusion.

    Args:
        tensors: All numeric signals of the episode.
        selected: Signals named by the plan, or None for all.
        exclude: Signals excluded by the plan.

    Returns:
        The selected tensors that are not excluded and whose dtype can hold
        non-finite values.

    Raises:
        status.DataDefectError: If a selected signal does not exist. The
            reason code is ``MISSING_REQUIRED_ASSET``.
    """
    if selected:
        present = {path for path, _ in tensors}
        missing = [
            name
            for name in selected
            if not any(_matches(path, [name]) for path in present)
        ]
        if missing:
            raise status.DataDefectError(
                f"numeric view lacks the requested signals {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_signals": missing},
                suggestion="Check the signals param or the converter output",
            )
        tensors = [
            (path, tensor)
            for path, tensor in tensors
            if _matches(path, selected)
        ]
    return [
        (path, tensor)
        for path, tensor in tensors
        if not _matches(path, exclude) and _is_scannable(tensor)
    ]


def _valid_elements(
    path: str,
    values: deps.torch.Tensor,
    masks: _NamedTensors,
    mask_warnings: list[dict[str, Any]],
) -> tuple[deps.torch.Tensor, list[str]]:
    """Combines the validity masks of a signal into one boolean tensor.

    A mask with the shape of the signal applies element by element; a
    one-dimensional mask as long as the leading dimension applies per
    frame. A mask of any other shape is ignored and recorded as a warning,
    so that the affected values are scanned rather than skipped.

    Args:
        path: Path of the signal.
        values: Values of the signal.
        masks: Validity masks of the signal as (name, tensor) pairs.
        mask_warnings: List that receives a record per ignored mask.

    Returns:
        A tuple of the boolean tensor, True where the value is valid, and
        the names of the masks that were applied.
    """
    valid = deps.torch.ones_like(values, dtype=deps.torch.bool)
    applied = []
    for mask_name, mask in masks:
        mask_valid = mask.detach() != 0
        if mask_valid.shape == values.shape:
            valid &= mask_valid
        elif (
            mask_valid.dim() == 1
            and values.dim() >= 1
            and mask_valid.shape[0] == values.shape[0]
        ):
            per_frame = mask_valid.reshape(-1, *([1] * (values.dim() - 1)))
            valid &= per_frame.expand_as(values)
        else:
            mask_warnings.append(
                {
                    "signal": path,
                    "mask": mask_name,
                    "mask_shape": list(mask_valid.shape),
                    "signal_shape": list(values.shape),
                    "action": "ignored_full_scan",
                }
            )
            continue
        applied.append(mask_name)
    return valid, applied


def _non_finite(
    values: deps.torch.Tensor,
) -> tuple[deps.torch.Tensor, deps.torch.Tensor, deps.torch.Tensor]:
    """Locates the NaN, +Inf and -Inf elements of a tensor.

    A complex element is classified by its real and imaginary parts with the
    precedence NaN, +Inf, -Inf, so that each element is counted once.

    Returns:
        Three boolean tensors with the shape of `values`: NaN, +Inf and
        -Inf positions.
    """
    if values.is_complex():
        parts = deps.torch.view_as_real(values)
        nan = deps.torch.isnan(parts).any(-1)
        pos_inf = deps.torch.isposinf(parts).any(-1) & ~nan
        neg_inf = deps.torch.isneginf(parts).any(-1) & ~nan & ~pos_inf
        return nan, pos_inf, neg_inf
    return (
        deps.torch.isnan(values),
        deps.torch.isposinf(values),
        deps.torch.isneginf(values),
    )


def _scan_tensors(
    tensors: _NamedTensors, masks: dict[str, _NamedTensors], frame_count: int
) -> _ScanResult:
    """Counts the non-finite values of every tensor at its valid positions.

    Args:
        tensors: Tensors to scan as (path, tensor) pairs.
        masks: Validity masks per signal path.
        frame_count: Episode frame count; 0 when the episode has no frame
            axis, in which case no tensor is frame-aligned.

    Returns:
        The per-signal records, the totals and the per-frame defect flags.
    """
    scan = _ScanResult(
        per_signal=[],
        unaligned=[],
        mask_warnings=[],
        totals=collections.Counter(),
        frame_bad=deps.torch.zeros(frame_count, dtype=deps.torch.bool),
    )
    for path, tensor in tensors:
        values = tensor.detach()
        valid, applied_masks = _valid_elements(
            path, values, masks.get(path, []), scan.mask_warnings
        )
        nan, pos_inf, neg_inf = _non_finite(values)
        nan, pos_inf, neg_inf = nan & valid, pos_inf & valid, neg_inf & valid
        bad = nan | pos_inf | neg_inf
        counts = {
            "checked": int(valid.sum()),
            "nan": int(nan.sum()),
            "pos_inf": int(pos_inf.sum()),
            "neg_inf": int(neg_inf.sum()),
        }
        scan.totals.update(counts)
        first_bad_frames: list[int] = []
        if values.dim() >= 1 and frame_count and values.shape[0] == frame_count:
            frame_has_bad = bad.reshape(frame_count, -1).any(1)
            scan.frame_bad |= frame_has_bad
            first_bad_frames = (
                deps.torch.nonzero(frame_has_bad)
                .flatten()[:_MAX_LISTED_FRAMES]
                .tolist()
            )
        elif int(bad.sum()):
            scan.unaligned.append(path)
        scan.per_signal.append(
            {
                "path": path,
                "dtype": str(values.dtype).replace("torch.", ""),
                "shape": list(values.shape),
                "masks": applied_masks,
                "checked_elements": counts["checked"],
                "nan_count": counts["nan"],
                "pos_inf_count": counts["pos_inf"],
                "neg_inf_count": counts["neg_inf"],
                "first_bad_frames": first_bad_frames,
            }
        )
    return scan


def _frame_mask(
    frame_bad: deps.torch.Tensor,
    frame_count: int,
    frame_axis: dict[str, Any] | None,
) -> reporting.MaskEvidence:
    """Builds the gating defect mask over the episode frame axis.

    Args:
        frame_bad: Per-frame defect flags.
        frame_count: Episode frame count.
        frame_axis: Axis description from the episode metadata; missing keys
            fall back to the state frame axis.

    Returns:
        The mask evidence with the defective frames as closed intervals.
    """
    axis = frame_axis or {}
    return reporting.MaskEvidence(
        mask_id=_MASK_ID,
        asset_id=axis.get("asset_id", "signal:collection"),
        domain=axis.get("domain", "state_frame"),
        timeline_id=axis.get("timeline_id", "state"),
        time_base="frame_index",
        length=frame_count,
        usage="defect",
        denominator_ref=reporting.full_axis_denominator("state"),
        rle=runs.bool_to_rle(frame_bad.numpy()),
        participates_in_gate=True,
    )


def _failures(
    scan: _ScanResult,
    ratio: float,
    max_ratio: float,
    observed: dict[str, Any],
) -> list[reporting.FailureDescription]:
    """Returns the NaN failure and the Inf failure, whichever apply."""
    totals = scan.totals
    failures = []
    if totals["nan"]:
        failures.append(
            _failure(
                NUMERICAL_VALUE_NAN_DETECTED,
                "NaN",
                totals["nan"],
                [record for record in scan.per_signal if record["nan_count"]],
                ratio,
                max_ratio,
                observed,
                scan.unaligned,
            )
        )
    if totals["pos_inf"] or totals["neg_inf"]:
        failures.append(
            _failure(
                NUMERICAL_VALUE_INF_DETECTED,
                "Inf",
                totals["pos_inf"] + totals["neg_inf"],
                [
                    record
                    for record in scan.per_signal
                    if record["pos_inf_count"] or record["neg_inf_count"]
                ],
                ratio,
                max_ratio,
                observed,
                scan.unaligned,
            )
        )
    return failures


def _failure(
    reason_code: str,
    kind: str,
    count: int,
    records: list[dict[str, Any]],
    ratio: float,
    max_ratio: float,
    observed: dict[str, Any],
    unaligned: list[str],
) -> reporting.FailureDescription:
    """Describes the failure for one kind of non-finite value.

    Args:
        reason_code: Reason code of the failure.
        kind: Label of the value kind, "NaN" or "Inf".
        count: Number of values of that kind.
        records: Per-signal records of the signals holding such values.
        ratio: Share of all non-finite values among the checked elements.
        max_ratio: Allowed share.
        observed: Report-level observed values.
        unaligned: Paths of defective tensors without a frame axis.

    Returns:
        The failure description. Its evidence names the frame mask as fully
        covering the defect only when none of the affected signals is
        unaligned.
    """
    names = [record["path"] for record in records]
    return reporting.FailureDescription(
        summary=f"{count} {kind} values detected in signals {names[:5]}",
        detail=(
            f"{count} {kind} values found at valid positions (mask true); all "
            f"non-finite values make up {ratio:.4%} of checked elements, above "
            f"the limit {max_ratio:.4%}. See evidence for the first defective "
            "frames of each signal"
        ),
        reason_code=reason_code,
        observed={
            "count": count,
            "nan_inf_ratio": ratio,
            "total": {
                key: observed[key]
                for key in ("nan_count", "pos_inf_count", "neg_inf_count")
            },
        },
        thresholds={"nan_inf_ratio": {"operator": "<=", "value": max_ratio}},
        evidence={
            "signals": [
                {
                    "path": record["path"],
                    "first_bad_frames": record["first_bad_frames"],
                }
                for record in records[:_MAX_LISTED_SIGNALS]
            ],
            "mask_ref": _MASK_ID,
            "fully_covered_by_masks": (
                [] if set(names) & set(unaligned) else [_MASK_ID]
            ),
        },
        impact={
            "bad_frames": observed["bad_frames"],
            "frame_count": observed["frame_count"],
        },
        suggestion=(
            "Trace the channel that produces NaN/Inf in the "
            "conversion/capture pipeline (division by zero, uninitialized "
            "data, overflow); legitimately invalid segments should come with "
            "a paired <signal>_mask / __valid__"
        ),
    )
