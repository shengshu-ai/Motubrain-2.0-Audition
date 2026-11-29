# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Report data model, validation and strict JSON serialisation.

Defines the reports for one operator instance, one conversion, one episode
and one run, the typed mask evidence attached to operator reports, and the
functions that merge masks and roll results up into counts and an overall
status.

The module does not import torch. The output of every `to_json_dict` method
can be passed to ``json.dumps(..., allow_nan=False)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import dataclasses
import json
import math
import numbers
from typing import Any, TextIO, TypeAlias, TypeVar

from audition import status
from audition.formats import names

REPORT_SCHEMA_VERSION = "3.0"

VERIFICATION_STATUSES = (
    "complete",
    "partial",
    "unverified",
    "skipped",
    "error",
    "configuration_error",
    "not_applicable",
)

MASK_USAGES = ("defect", "sampling_exclusion", "audit")
_MASK_DOMAINS = (
    "video_frame",
    "state_frame",
    "action_transition",
    "training_window",
)

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)

_ReportT = TypeVar("_ReportT")
_Rebuilder = Callable[[dict[str, Any]], Any]


def sanitize_json(obj: Any) -> Any:
    """Replaces non-finite floats so that the result is strict JSON.

    Bare NaN and infinity are not valid JSON. Each of them is replaced with
    ``{"value": None, "value_kind": kind}``, where the kind is ``nan``,
    ``inf`` or ``-inf``.

    Every real number that is not an integer is converted to a Python float.
    NumPy scalars such as ``np.float32`` are not subclasses of `float` and
    cannot be serialised by `json`, so they have to be converted here.

    Args:
        obj: Value to sanitise. Dicts, lists and tuples are processed
            recursively.

    Returns:
        The sanitised value. Tuples become lists; values of other types are
        returned unchanged.
    """
    if isinstance(obj, numbers.Real) and not isinstance(obj, numbers.Integral):
        obj = float(obj)
        if math.isnan(obj):
            return {"value": None, "value_kind": "nan"}
        if obj == float("inf"):
            return {"value": None, "value_kind": "inf"}
        if obj == float("-inf"):
            return {"value": None, "value_kind": "-inf"}
        return obj
    if isinstance(obj, dict):
        return {key: sanitize_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(item) for item in obj]
    return obj


def _rebuild(
    cls: type[_ReportT],
    data: dict[str, Any] | None,
    *,
    nested: Mapping[str, _Rebuilder] | None = None,
    single: Mapping[str, _Rebuilder] | None = None,
) -> _ReportT:
    """Rebuilds a dataclass instance from a `to_json_dict` dictionary.

    Keys that are not field names are ignored, so that reports written by
    another version of the schema still load.

    Args:
        cls: Dataclass to instantiate.
        data: Dictionary produced by `to_json_dict`.
        nested: Maps the name of a list field to the function that rebuilds
            each of its elements, for example
            ``{"failures": FailureDescription.from_json_dict}``.
        single: Maps the name of a field that holds one nested object to the
            function that rebuilds it, for example
            ``{"conversion": ConversionReport.from_json_dict}``. A value of
            None stays None.

    Returns:
        The rebuilt instance.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls} is not a report dataclass")
    names = {field.name for field in dataclasses.fields(cls)}
    kwargs = {key: value for key, value in (data or {}).items() if key in names}
    for key, rebuild in (nested or {}).items():
        if kwargs.get(key) is not None:
            kwargs[key] = [rebuild(item) for item in kwargs[key]]
    for key, rebuild in (single or {}).items():
        if kwargs.get(key) is not None:
            kwargs[key] = rebuild(kwargs[key])
    return cls(**kwargs)


@dataclasses.dataclass
class FailureDescription:
    """Human-readable description of one failing or review-pending finding.

    Attributes:
        summary: One sentence that names the object, the phenomenon and the
            conclusion.
        detail: Expanded account: details of the phenomenon, the basis of the
            judgement, the quantified impact and the suggested handling.
        reason_code: Required stable machine-readable code, taken from the
            same table as the report-level reason codes.
        observed: Measured values, for example
            ``{"fx": {"value": -3.2, "unit": "px"}}``.
        thresholds: Thresholds the values were compared with, for example
            ``{"fx": {"operator": ">", "value": 0, "unit": "px"}}``.
        evidence: Where the finding was observed: channels, time intervals,
            frame indices or mask references.
        impact: Quantified impact, with keys such as ``affected_frames``,
            ``ratio`` and ``duration_s``.
        quantification_note: Reason why the finding cannot be quantified.
            Required when both `observed` and `impact` are None.
        suggestion: Recommended handling or review action.
    """

    summary: str
    detail: str
    reason_code: str
    observed: dict[str, Any] | None = None
    thresholds: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    impact: dict[str, Any] | None = None
    quantification_note: str | None = None
    suggestion: str = ""

    def to_json_dict(self) -> dict[str, JsonValue]:
        """Returns the description as a strict JSON dictionary."""
        return sanitize_json(dataclasses.asdict(self))

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> FailureDescription:
        """Rebuilds a description from its JSON dictionary."""
        return _rebuild(cls, data)


@dataclasses.dataclass
class MaskEvidence:
    """Typed mask that marks positions on one axis of one asset.

    A mask is bound to an asset, a time axis and a usage, and states whether
    it takes part in the verdict.

    Attributes:
        mask_id: Identifier of the mask.
        asset_id: Identifier of the asset the mask refers to, for example
            ``camera.cam_high``.
        domain: Kind of axis the indices are on: ``video_frame``,
            ``state_frame``, ``action_transition``, ``training_window`` or a
            name starting with ``native_message:``.
        timeline_id: Identifier of the timeline the indices are on.
        time_base: Clock and unit of the timeline, for example
            ``clock_a@ns``.
        length: Number of positions on the axis.
        usage: Purpose of the mask; one of `MASK_USAGES`. ``defect`` marks
            defective positions, ``sampling_exclusion`` marks positions to
            leave out of sampling and ``audit`` is informational.
        denominator_ref: Name of the set of positions that ratios of this
            mask are computed over. See `full_axis_denominator`.
        index_origin: Index of the first position on the axis.
        interval: Interval convention of `rle`. Merging requires
            ``closed``.
        rle: Marked positions as sorted, non-overlapping ``[start, end]``
            intervals with both ends included.
        participates_in_gate: Whether the mask takes part in the verdict.
            Only ``defect`` masks may.
        maps_to: Identifier of the mapping that relates this axis to another
            one, or None. It is a provenance reference only.
        affected_targets: Names of the purposes the mask affects. An empty
            list means that the scope is unknown; it does not mean that the
            mask affects every purpose.
        projection_coverage: How well the source axis covered this axis when
            the mask was projected from another timeline, or None for a mask
            that was not projected.
    """

    mask_id: str
    asset_id: str
    domain: str
    timeline_id: str
    time_base: str
    length: int
    usage: str
    denominator_ref: str
    index_origin: int = 0
    interval: str = "closed"
    rle: list[list[int]] = dataclasses.field(default_factory=list)
    participates_in_gate: bool = False
    maps_to: str | None = None
    affected_targets: list[str] = dataclasses.field(default_factory=list)
    projection_coverage: dict[str, Any] | None = None

    def validate(self) -> list[str]:
        """Checks the mask against the rules of the report schema.

        Returns:
            One message per violated rule; empty when the mask is valid.
        """
        errors: list[str] = []
        if not self.mask_id:
            errors.append("mask_id is empty")
        if not self.asset_id:
            errors.append(f"[{self.mask_id}] asset_id is empty")
        if self.domain not in _MASK_DOMAINS and not self.domain.startswith(
            "native_message:"
        ):
            errors.append(f"[{self.mask_id}] invalid domain: {self.domain}")
        if self.usage not in MASK_USAGES:
            errors.append(f"[{self.mask_id}] invalid usage: {self.usage}")
        if self.usage != "defect" and self.participates_in_gate:
            errors.append(
                f"[{self.mask_id}] only defect masks may participate in gating"
            )
        if self.length < 0:
            errors.append(f"[{self.mask_id}] length is negative")
        if not isinstance(self.affected_targets, list) or any(
            not isinstance(target, str) or not target
            for target in self.affected_targets
        ):
            errors.append(
                f"[{self.mask_id}] affected_targets must be a non-empty "
                "list of purpose names"
            )
        previous_end = None
        for pair in self.rle:
            if len(pair) != 2:
                errors.append(
                    f"[{self.mask_id}] rle must be closed [start, end] "
                    "intervals"
                )
                continue
            start, end = pair
            if start > end:
                errors.append(
                    f"[{self.mask_id}] interval start > end: [{start},{end}]"
                )
            if (
                start < self.index_origin
                or end >= self.index_origin + self.length
            ):
                axis_end = self.index_origin + self.length - 1
                errors.append(
                    f"[{self.mask_id}] interval out of range: [{start},{end}] "
                    f"(axis [{self.index_origin},{axis_end}])"
                )
            if previous_end is not None and start <= previous_end:
                errors.append(
                    f"[{self.mask_id}] intervals overlap or are "
                    f"unsorted: [{start},{end}]"
                )
            previous_end = end
        return errors

    def to_json_dict(self) -> dict[str, JsonValue]:
        """Returns the mask as a strict JSON dictionary."""
        return sanitize_json(dataclasses.asdict(self))

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> MaskEvidence:
        """Rebuilds a mask from its JSON dictionary."""
        return _rebuild(cls, data)


@dataclasses.dataclass
class OperatorReport:
    """Final result of one check instance.

    The identity and plan fields are stamped by the framework. An operator
    fills in only the judgement and the content, through `make`.

    Attributes:
        report_schema_version: Version of the report schema.
        run_id: Identifier of the run that produced the result.
        instance_id: Identifier of the plan instance.
        operator_id: Identifier of the operator.
        operator_version: Version of the operator implementation.
        scope: Scope of the check: ``episode``, ``run`` or ``dataset``.
        subject_id: Identifier of what was checked: the input for the episode
            scope, the run for the run scope and the dataset for the dataset
            scope.
        qc_stage: Quality-check stage: ``format`` for checks on the source
            format, ``filter`` for checks on MBDF, or None when the result
            has not been assigned to a stage.
        required: Whether the plan marks the instance as required. Only
            required results take part in the overall status.
        selection: ``selected``, or ``not_selected`` when sampling left the
            subject out of this check.
        plan_id: Identifier of the inspection plan.
        plan_version: Version of the inspection plan.
        purpose: Purpose the plan declares for the data.
        episode_id: Business identifier of the episode.
        input_digest: Digest of the input the check ran on.
        execution_fingerprint: Fingerprint of the execution, used to decide
            whether a result can be reused by a later run.
        reused_from_run_id: Run the result was taken from when a run was
            resumed, or None for a result computed in this run.
        resolved_params: Parameters the instance ran with.
        port_binding: Port binding of the instance in JSON form, or None when
            the instance binds no ports.
        checked_at: Time at which the check was performed.
        recorded_at: Time at which the result was recorded.
        execution_status: Whether the check ran; one of
            `status.EXECUTION_STATUSES`.
        verification_status: Explicit verification state; one of
            `VERIFICATION_STATUSES`, or None to derive it from the other
            fields. See the module-level `verification_status` function.
        affected_targets: Names of the purposes the result applies to. An
            empty list means that the scope is shared or unknown.
        result_kind: ``assessment`` for a result with a verdict, or
            ``measurement`` for values that carry no verdict of their own.
        verdict: ``pass``, ``fail`` or ``warn`` for a completed assessment;
            None otherwise.
        disposition: Recommended handling of the data; one of
            `status.DISPOSITIONS`.
        reason_code: Stable machine-readable code. Required unless the
            verdict is ``pass`` or the result is a measurement.
        summary: Required one-sentence conclusion.
        failures: Descriptions of the findings. At least one is required
            when the verdict is ``fail`` or ``warn``.
        observed: Measured values, or None.
        thresholds: Thresholds the measured values were compared with, or
            None.
        masks: Masks that locate the findings on the data axes.
        evidence: Supporting evidence, or None. The keys
            ``verification_performed``, ``coverage_complete``,
            ``acceptance_status`` and ``consumed_measurements`` also drive
            the verification status and the overall status.
        details: Additional diagnostic content, or None.
        elapsed_ms: Execution time in milliseconds.
        error: ``{"type", "kind", "message"}`` describing the failure.
            Required when the execution status is ``error`` and forbidden
            otherwise.
        warnings: Notices that do not change the verdict, each an object
            with at least ``code`` and ``message``; for example a passing
            result for data that lacks a declaration worth attention.
    """

    report_schema_version: str = REPORT_SCHEMA_VERSION
    run_id: str | None = None
    instance_id: str | None = None
    operator_id: str | None = None
    operator_version: str | None = None
    scope: str = "episode"
    subject_id: str | None = None
    qc_stage: str | None = None
    required: bool = True
    selection: str = "selected"
    plan_id: str | None = None
    plan_version: str | None = None
    purpose: str | None = None
    episode_id: str | None = None
    input_digest: str | None = None
    execution_fingerprint: str | None = None
    reused_from_run_id: str | None = None
    resolved_params: dict[str, Any] = dataclasses.field(default_factory=dict)
    port_binding: dict[str, Any] | None = None
    checked_at: str | None = None
    recorded_at: str | None = None
    execution_status: str = "completed"
    verification_status: str | None = None
    affected_targets: list[str] = dataclasses.field(default_factory=list)
    result_kind: str = "assessment"
    verdict: str | None = None
    disposition: str = "pending"
    reason_code: str | None = None
    summary: str = ""
    failures: list[FailureDescription] = dataclasses.field(default_factory=list)
    observed: dict[str, Any] | None = None
    thresholds: dict[str, Any] | None = None
    masks: list[MaskEvidence] = dataclasses.field(default_factory=list)
    evidence: dict[str, Any] | None = None
    details: dict[str, Any] | None = None
    elapsed_ms: float = 0.0
    error: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        # Runtime convenience for described errors. Each serialized failure
        # already carries its own impact.
        self.impact: dict[str, Any] | None = None

    @classmethod
    def make(
        cls,
        *,
        execution_status: str,
        verdict: str | None = None,
        disposition: str = "pending",
        reason_code: str | None = None,
        summary: str = "",
        failures: Iterable[FailureDescription] = (),
        observed: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        masks: Iterable[MaskEvidence] = (),
        evidence: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        elapsed_ms: float = 0.0,
        warnings: Iterable[dict[str, Any]] = (),
        verification_status: str | None = None,
        result_kind: str = "assessment",
        affected_targets: Iterable[str] = (),
    ) -> OperatorReport:
        """Builds a report from the judgement and content of an operator.

        This is the entry point for operators. The identity and plan fields
        are left at their defaults for the framework to stamp.

        Args:
            execution_status: Whether the check ran.
            verdict: Verdict of a completed assessment.
            disposition: Recommended handling of the data.
            reason_code: Stable machine-readable code.
            summary: One-sentence conclusion.
            failures: Descriptions of the findings.
            observed: Measured values.
            thresholds: Thresholds the measured values were compared with.
            masks: Masks that locate the findings.
            evidence: Supporting evidence.
            details: Additional diagnostic content.
            error: Description of an execution failure.
            elapsed_ms: Execution time in milliseconds.
            warnings: Notices that do not change the verdict.
            verification_status: Explicit verification state.
            result_kind: ``assessment`` or ``measurement``.
            affected_targets: Names of the purposes the result applies to.

        Returns:
            The new report. It is not validated here; call `validate`.
        """
        return cls(
            execution_status=execution_status,
            verdict=verdict,
            disposition=disposition,
            reason_code=reason_code,
            summary=summary,
            failures=list(failures),
            observed=observed,
            thresholds=thresholds,
            masks=list(masks),
            evidence=evidence,
            details=details,
            elapsed_ms=elapsed_ms,
            error=error,
            warnings=list(warnings),
            verification_status=verification_status,
            result_kind=result_kind,
            affected_targets=list(affected_targets),
        )

    def validate(self) -> list[str]:
        """Checks the report against the rules of the report schema.

        Returns:
            One message per violated rule; empty when the report is valid.
            An unknown execution status is reported alone, because the other
            rules depend on it.
        """
        errors: list[str] = []
        if self.execution_status not in status.EXECUTION_STATUSES:
            errors.append(f"invalid execution_status: {self.execution_status}")
            return errors
        if self.execution_status == "completed":
            if self.verdict not in status.VERDICTS and not (
                self.result_kind == "measurement" and self.verdict is None
            ):
                errors.append(
                    "completed requires a valid verdict (pass/fail/warn)"
                )
        elif self.verdict is not None:
            errors.append(f"{self.execution_status} must not carry a verdict")
        if (
            self.verification_status is not None
            and self.verification_status not in VERIFICATION_STATUSES
        ):
            errors.append("invalid verification_status")
        if not isinstance(self.affected_targets, list) or any(
            not isinstance(target, str) or not target
            for target in self.affected_targets
        ):
            errors.append("affected_targets must be a list of purpose names")
        if self.result_kind not in ("assessment", "measurement"):
            errors.append("invalid result_kind")
        if self.verdict in ("fail", "warn") and not self.failures:
            errors.append("fail/warn requires at least one failure")
        if (
            self.verdict != "pass"
            and self.result_kind != "measurement"
            and not self.reason_code
        ):
            errors.append("non-pass results require reason_code")
        if not self.summary.strip():
            errors.append("summary must be a non-empty English string")
        if self.execution_status == "error":
            if not (
                isinstance(self.error, dict)
                and {"type", "kind", "message"} <= set(self.error)
            ):
                errors.append("error status requires error{type,kind,message}")
        elif self.error is not None:
            errors.append("non-error status must not carry error")
        for failure in self.failures:
            errors.extend(_failure_errors(failure))
        for mask in self.masks:
            errors.extend(mask.validate())
        for warning in self.warnings:
            if not _is_valid_warning(warning):
                errors.append(
                    "warning must be an object with code and message: "
                    f"{warning!r}"
                )
        return errors

    def to_json_dict(self, compact_masks: bool = True) -> dict[str, JsonValue]:
        """Returns the report as a strict JSON dictionary.

        The `verification_status` entry holds the derived status, not the
        raw field.

        Args:
            compact_masks: Reserved for a compact mask encoding. It has no
                effect; masks are always written with their full
                run-length encoding.

        Returns:
            The JSON dictionary.
        """
        data = dataclasses.asdict(self)
        data["verification_status"] = verification_status(self)
        return sanitize_json(data)

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> OperatorReport:
        """Rebuilds a report from its JSON dictionary.

        A completed report that carries no verification status is not
        assumed to be fully verified. Unless its evidence states that
        verification was performed and coverage was complete, it is loaded
        as ``partial`` when the verdict is ``fail`` and as ``unverified``
        otherwise.

        Args:
            data: Dictionary produced by `to_json_dict`.

        Returns:
            The rebuilt report, including its failures and masks.
        """
        data = dict(data)
        if (
            not data.get("verification_status")
            and data.get("execution_status") == "completed"
        ):
            evidence = data.get("evidence") or {}
            if not (
                evidence.get("verification_performed") is True
                and evidence.get("coverage_complete") is True
            ):
                data["verification_status"] = (
                    "partial" if data.get("verdict") == "fail" else "unverified"
                )
        return _rebuild(
            cls,
            data,
            nested={
                "failures": FailureDescription.from_json_dict,
                "masks": MaskEvidence.from_json_dict,
            },
        )


def _failure_errors(failure: FailureDescription) -> list[str]:
    """Returns the schema violations of one failure description."""
    errors: list[str] = []
    if (
        not failure.summary.strip()
        or not failure.reason_code
        or not failure.detail.strip()
    ):
        errors.append(f"incomplete failure description: {failure.summary!r}")
    if (
        failure.observed is None
        and failure.impact is None
        and not failure.quantification_note
    ):
        errors.append(
            "failure without quantified data requires "
            f"quantification_note: {failure.summary!r}"
        )
    return errors


def _is_valid_warning(warning: Any) -> bool:
    """Returns whether a warning has a non-blank code and message."""
    return bool(
        isinstance(warning, dict)
        and str(warning.get("code") or "").strip()
        and str(warning.get("message") or "").strip()
    )


@dataclasses.dataclass
class ConversionReport:
    """Result of converting one episode to MBDF.

    Attributes:
        episode_id: Identifier of the converted episode.
        converter: Identity of the converter, with the keys
            ``converter_id``, ``distribution``, ``version``,
            ``source_format``, ``target_format`` and ``selected_by``.
        params: The complete resolved conversion parameters.
        execution_status: ``completed`` or ``error``.
        error: Description of the failure when the conversion did not
            complete, or None. Its ``kind`` is ``data_defect`` or
            ``infrastructure``.
        mbdf_schema_version: Version of the MBDF schema the output follows.
        artifacts: Output files as ``{"path", "size", "sha256"}`` entries;
            the same content as the output manifest.
        mapping: Frame and time mappings between the source and the output.
        validation_findings: Findings the converter recorded while
            validating the data.
        evidence_manifest: Manifest of the evidence kept for auditing the
            conversion, or None.
        warnings: Notices that did not stop the conversion.
        elapsed_ms: Conversion time in milliseconds.
    """

    episode_id: str
    converter: dict[str, Any]
    params: dict[str, Any]
    execution_status: str
    error: dict[str, Any] | None = None
    mbdf_schema_version: str | None = None
    artifacts: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    mapping: dict[str, Any] = dataclasses.field(default_factory=dict)
    validation_findings: list[dict[str, Any]] = dataclasses.field(
        default_factory=list
    )
    evidence_manifest: dict[str, Any] | None = None
    warnings: list[str] = dataclasses.field(default_factory=list)
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        self.converter = dict(self.converter)
        converter_id = self.converter.get("converter_id")
        if isinstance(converter_id, str):
            self.converter["converter_id"] = names.canonical_converter(
                converter_id
            )
        for key in ("source_format", "target_format"):
            value = self.converter.get(key)
            if isinstance(value, str):
                self.converter[key] = names.canonical_format(value)

    def to_json_dict(self) -> dict[str, JsonValue]:
        """Returns the report as a strict JSON dictionary."""
        return sanitize_json(dataclasses.asdict(self))

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> ConversionReport:
        """Rebuilds a report from its JSON dictionary."""
        return _rebuild(cls, data)


class MaskMergeError(status.AuditionError):
    """Defect masks cannot be merged.

    Raised when the masks lie on different axes or a defect mask is invalid.
    """


def _merge_rle(rles: list[list[list[int]]]) -> list[list[int]]:
    """Returns the union of closed intervals that lie on one axis.

    The intervals are sorted, then adjacent and overlapping ones are merged.
    """
    intervals = sorted((start, end) for rle in rles for start, end in rle)
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def full_axis_denominator(timeline_id: str) -> str:
    """Returns the denominator name of a mask that covers a whole axis.

    Every full-axis mask on one timeline uses ``<timeline_id>:frames``.
    Defect masks that different operators produce on the same axis then have
    identical denominators and can be merged. A denominator that covers only
    a valid subset of the axis must be given a different, explicit name.

    Args:
        timeline_id: Identifier of the timeline.

    Returns:
        The denominator name.
    """
    return f"{timeline_id}:frames"


def merge_defect_masks(masks: list[MaskEvidence]) -> list[dict[str, Any]]:
    """Merges the defect masks that take part in the verdict.

    Only masks whose usage is ``defect`` and that have `participates_in_gate`
    set are merged. ``sampling_exclusion`` and ``audit`` masks are skipped,
    so they never enter a defect ratio. Masks are merged only when all seven
    axis attributes are identical: domain, timeline, time base, index origin,
    length, interval convention and denominator.

    The function neither loads nor applies mappings. `maps_to` is a
    provenance reference only; masks on different axes must be mapped onto
    one axis by the caller first.

    Args:
        masks: Masks of any usage.

    Returns:
        A list with one merged mask, or an empty list when no mask
        qualifies. The merged mask is a dictionary with the axis attributes,
        `affected_targets`, the merged `rle` and, under
        ``contributing_masks``, the `mask_id` and `asset_id` of every mask
        that was merged.

    Raises:
        MaskMergeError: If a qualifying mask is invalid or does not use
            closed intervals, if the qualifying masks lie on more than one
            axis, or if they do not all affect the same targets.
    """
    groups: dict[tuple, list[MaskEvidence]] = {}
    for mask in masks:
        if mask.usage != "defect" or not mask.participates_in_gate:
            continue
        errors = mask.validate()
        if errors:
            raise MaskMergeError("invalid defect mask: " + "; ".join(errors))
        if mask.interval != "closed":
            raise MaskMergeError(
                f"mask {mask.mask_id} must use closed intervals"
            )
        key = (
            mask.domain,
            mask.timeline_id,
            mask.time_base,
            mask.index_origin,
            mask.length,
            mask.interval,
            mask.denominator_ref,
        )
        groups.setdefault(key, []).append(mask)
    if not groups:
        return []
    if len(groups) > 1:
        raise MaskMergeError(
            "cross-axis masks must be mapped and share axis metadata; "
            "this API does not resolve maps_to, "
            "a mapping id alone does not authorize a merge"
        )
    merged = []
    for key, group in groups.items():
        scopes = {tuple(sorted(mask.affected_targets)) for mask in group}
        if len(scopes) > 1:
            raise MaskMergeError(
                "masks for different purposes must be filtered by target "
                "before merging"
            )
        merged.append(
            {
                "affected_targets": list(next(iter(scopes))),
                "domain": key[0],
                "timeline_id": key[1],
                "time_base": key[2],
                "index_origin": key[3],
                "length": key[4],
                "interval": key[5],
                "denominator_ref": key[6],
                "rle": _merge_rle([mask.rle for mask in group]),
                "contributing_masks": [
                    {"mask_id": mask.mask_id, "asset_id": mask.asset_id}
                    for mask in group
                ],
            }
        )
    return merged


def verification_status(report: OperatorReport) -> str:
    """Derives the verification status of a report.

    Completing the execution establishes neither coverage nor acceptance, so
    the status also depends on the evidence.

    Args:
        report: Report to classify.

    Returns:
        One of `VERIFICATION_STATUSES`, decided in this order:
        ``configuration_error`` for an error of kind ``configuration``; the
        execution status for any other report that did not complete; an
        explicit status other than ``complete`` given by the report or its
        evidence; ``partial`` when the evidence says coverage is incomplete;
        ``partial`` for a failing verdict, or ``unverified`` otherwise, when
        the evidence says verification was not performed or acceptance is
        incomplete; ``complete`` in every other case.
    """
    if report.execution_status != "completed":
        if (
            report.execution_status == "error"
            and (report.error or {}).get("kind") == "configuration"
        ):
            return "configuration_error"
        return report.execution_status
    evidence = report.evidence or {}
    explicit = report.verification_status or evidence.get("verification_status")
    if explicit in VERIFICATION_STATUSES and explicit != "complete":
        return explicit
    if evidence.get("coverage_complete") is False:
        return "partial"
    if (
        evidence.get("verification_performed") is False
        or evidence.get("acceptance_status") == "incomplete"
    ):
        return "partial" if report.verdict == "fail" else "unverified"
    return "complete"


def measurement_report(summary: str, **kwargs: Any) -> OperatorReport:
    """Builds the report of a successful measurement.

    A measurement carries values and no verdict. It is neither a quality
    pass nor a completed gate.

    Args:
        summary: One-sentence statement of what was measured.
        **kwargs: Further arguments for `OperatorReport.make`, such as
            `observed`.

    Returns:
        A completed report of kind ``measurement`` with a pending
        disposition.
    """
    return OperatorReport.make(
        execution_status="completed",
        result_kind="measurement",
        verification_status="complete",
        disposition="pending",
        summary=summary,
        **kwargs,
    )


def build_counts(results: list[OperatorReport]) -> dict[str, Any]:
    """Counts results by verification status, execution and verdict.

    Verification completion is counted separately from finished executions
    and from verdicts.

    Args:
        results: Reports to count.

    Returns:
        A dictionary of counters. ``planned`` is the number of results and
        ``executed`` the number that completed. ``completed``, ``partial``,
        ``unverified``, ``error``, ``configuration_error``, ``skipped`` and
        ``not_applicable`` count results by verification status, where
        ``completed`` stands for the status ``complete``. ``pass``,
        ``fail``, ``warn`` and ``measurement`` count the completed results
        by verdict. ``not_selected`` and ``warned`` count results left out
        by sampling and results that carry warnings.
        ``required_applicable`` counts the required, selected results that
        are applicable, ``required_completed`` those of them that are
        completely verified, and ``completion_rate`` is their ratio, or
        None when no required result is applicable.
    """
    counts = {
        "planned": len(results),
        "executed": 0,
        "completed": 0,
        "partial": 0,
        "unverified": 0,
        "pass": 0,
        "fail": 0,
        "warn": 0,
        "measurement": 0,
        "error": 0,
        "configuration_error": 0,
        "skipped": 0,
        "not_applicable": 0,
        "not_selected": 0,
        "warned": 0,
        "required_applicable": 0,
        "required_completed": 0,
    }
    for report in results:
        state = verification_status(report)
        counts["completed" if state == "complete" else state] += 1
        if report.execution_status == "completed":
            counts["executed"] += 1
            if report.verdict in status.VERDICTS:
                counts[report.verdict] += 1
            else:
                counts["measurement"] += 1
        if (
            report.required
            and report.selection == "selected"
            and state != "not_applicable"
        ):
            counts["required_applicable"] += 1
            counts["required_completed"] += state == "complete"
        if report.selection == "not_selected":
            counts["not_selected"] += 1
        if report.warnings:
            counts["warned"] += 1
    completion_rate = (
        counts["required_completed"] / counts["required_applicable"]
        if counts["required_applicable"]
        else None
    )
    return {**counts, "completion_rate": completion_rate}


def counts_by_stage(results: list[OperatorReport]) -> dict[str, Any]:
    """Counts results separately for each quality-check stage.

    Args:
        results: Reports to count.

    Returns:
        A mapping from the stage (``format`` or ``filter``) to the output of
        `build_counts` for the results of that stage, sorted by stage.
        Results that have not been assigned to a stage are counted under
        ``unstaged``.
    """
    groups: dict[str, list[OperatorReport]] = {}
    for report in results:
        groups.setdefault(report.qc_stage or "unstaged", []).append(report)
    return {
        stage: build_counts(group) for stage, group in sorted(groups.items())
    }


def report_applies(report: OperatorReport, target: str | None) -> bool:
    """Returns whether a report applies to a target.

    A report that declares no affected targets has a shared or unknown
    scope. That is never proof that the report is irrelevant to a target,
    so such a report applies to every target.

    Args:
        report: Report to test.
        target: Name of the purpose, or None for no particular purpose.

    Returns:
        True when no target is given, when the report declares no targets,
        or when the target is among the declared ones.
    """
    return (
        target is None
        or not report.affected_targets
        or target in report.affected_targets
    )


def report_for_target(
    report: OperatorReport, target: str | None
) -> OperatorReport:
    """Returns the view of a multi-target report for one target.

    Only reports whose `operator_id` is ``SYS-001``, ``SYS-002`` or
    ``SYS-003`` are projected. These ids are reserved for system-level
    checks that publish one outcome per target under
    ``observed["targets"]``; no operator with these ids is included in this
    package. Every other report is returned unchanged, as is a report that
    has no outcome for the target.

    Args:
        report: Report to project.
        target: Name of the purpose, or None for no particular purpose.

    Returns:
        The report itself, or a copy whose verdict, disposition,
        verification status, affected targets and evidence flags are taken
        from the outcome of the target. A missing verdict counts as
        ``warn`` and a missing verification status as ``unverified``.
    """
    if target is None or report.operator_id not in (
        "SYS-001",
        "SYS-002",
        "SYS-003",
    ):
        return report
    outcome = ((report.observed or {}).get("targets") or {}).get(target)
    if outcome is None:
        return report
    state = outcome.get("verification_status", "unverified")
    verdict = outcome.get("verdict", "warn")
    disposition = outcome.get("disposition") or {
        "pass": "accept",
        "fail": "rework",
        "warn": "warn",
    }.get(verdict, "pending")
    return dataclasses.replace(
        report,
        verdict=verdict,
        disposition=disposition,
        verification_status=state,
        affected_targets=[target],
        evidence={
            **(report.evidence or {}),
            "coverage_complete": state == "complete",
            "verification_performed": state == "complete",
            "acceptance_status": "complete"
            if state == "complete"
            else "incomplete",
        },
    )


def target_summaries(results: list[OperatorReport]) -> dict[str, Any]:
    """Summarises the results separately for every affected target.

    Args:
        results: Reports to summarise.

    Returns:
        A mapping from each target that any report declares, in sorted
        order, to its ``overall_status`` and ``counts``.
    """
    targets = sorted(
        {target for report in results for target in report.affected_targets}
    )
    return {
        target: {
            "overall_status": compute_overall_status(results, target=target),
            "counts": build_counts(
                [
                    report_for_target(report, target)
                    for report in results
                    if report_applies(report, target)
                ]
            ),
        }
        for target in targets
    }


def compute_overall_status(
    results: list[OperatorReport],
    *,
    range_complete: bool = True,
    run_aborted: bool = False,
    target: str | None = None,
) -> str:
    """Computes the overall status of a set of results.

    Only results that are required, selected and applicable take part. The
    status is decided with a fixed priority, as listed under Returns.

    Args:
        results: Reports to combine.
        range_complete: Whether the input range is fully known and covered.
        run_aborted: Whether the run was aborted.
        target: Name of the purpose to evaluate, or None to evaluate the
            results as they are.

    Returns:
        The first status whose condition holds: ``fail`` when any result
        fails; ``incomplete`` when the range is incomplete, the run was
        aborted or any result is not completely verified; ``incomplete``
        when a measurement is not listed under ``consumed_measurements`` in
        the evidence of a completely verified result; ``warn`` when any
        result warns; ``pass`` when any result passes; ``not_evaluated``
        otherwise.
    """
    applicable = [
        report_for_target(report, target)
        for report in results
        if report.required
        and report.selection == "selected"
        and report_applies(report, target)
        and report.execution_status != "not_applicable"
    ]
    if any(report.verdict == "fail" for report in applicable):
        return "fail"
    if (
        (not range_complete)
        or run_aborted
        or any(
            verification_status(report) != "complete" for report in applicable
        )
    ):
        return "incomplete"
    measured = [
        report for report in applicable if report.result_kind == "measurement"
    ]
    consumed = {
        instance_id
        for report in applicable
        if verification_status(report) == "complete"
        for instance_id in (report.evidence or {}).get(
            "consumed_measurements", []
        )
    }
    if any(
        not report.instance_id or report.instance_id not in consumed
        for report in measured
    ):
        return "incomplete"
    if any(report.verdict == "warn" for report in applicable):
        return "warn"
    if any(report.verdict == "pass" for report in applicable):
        return "pass"
    return "not_evaluated"


@dataclasses.dataclass
class EpisodeReport:
    """Results of one input episode.

    Attributes:
        input_id: Identifier of the input the results belong to.
        episode_id: Business identifier of the episode.
        uri: Location of the input.
        input_format: Format of the input.
        input_digest: Digest of the input.
        conversion: Report of the conversion to MBDF, or None when no
            conversion took place.
        operators: Results of the episode-scope check instances.
        summary: Roll-up of the operator results for this episode.
        mbdf_uri: MBDF directory that the conversion of this run produced
            (format and full modes), kept so that the filter stage can be
            run on it separately later (mode="filter"). None when the
            conversion failed or was blocked, and when the input was
            already MBDF.
    """

    input_id: str
    episode_id: str
    uri: str
    input_format: str
    input_digest: str
    conversion: ConversionReport | None
    operators: list[OperatorReport]
    summary: dict[str, Any]
    mbdf_uri: str | None = None

    def __post_init__(self) -> None:
        self.input_format = names.canonical_format(self.input_format)

    def to_json_dict(self) -> dict[str, JsonValue]:
        """Returns the report as a strict JSON dictionary."""
        return sanitize_json(
            {
                "input_id": self.input_id,
                "episode_id": self.episode_id,
                "uri": self.uri,
                "input_format": self.input_format,
                "input_digest": self.input_digest,
                "mbdf_uri": self.mbdf_uri,
                "conversion": self.conversion.to_json_dict()
                if self.conversion
                else None,
                "operators": [
                    report.to_json_dict() for report in self.operators
                ],
                "summary": self.summary,
            }
        )

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> EpisodeReport:
        """Rebuilds a report, with its nested reports, from JSON."""
        return _rebuild(
            cls,
            data,
            single={"conversion": ConversionReport.from_json_dict},
            nested={"operators": OperatorReport.from_json_dict},
        )


@dataclasses.dataclass
class RunReport:
    """Complete result of one inspection run.

    Attributes:
        report_schema_version: Version of the report schema.
        run_id: Identifier of the run.
        dataset_id: Identifier of the inspected dataset.
        started_at: Time at which the run started.
        finished_at: Time at which the run finished.
        run_status: ``completed`` or ``aborted``. It describes how the run
            went, not the quality of the data.
        report_complete: Whether the input range is known and every
            expected result has been recorded.
        execution_fingerprint: Fingerprint of the execution, used to decide
            whether results can be reused when a run is resumed.
        input_manifest: One entry per input of the run.
        run_errors: Errors that concern the run as a whole instead of one
            check instance.
        environment: Description of the software environment.
        plan_resolved: The inspection plan after resolution.
        chain_resolved: The execution chain after resolution.
        config: Configuration of the run.
        preflight: Results of the run-scope checks.
        episodes: Reports of the inspected episodes.
        dataset_checks: Results of the dataset-scope checks.
        summary: Roll-up of all results, including the overall status and
            the counts.
    """

    report_schema_version: str = REPORT_SCHEMA_VERSION
    run_id: str = ""
    dataset_id: str = ""
    started_at: str = ""
    finished_at: str = ""
    run_status: str = "completed"
    report_complete: bool = True
    execution_fingerprint: str | None = None
    input_manifest: list[dict[str, Any]] = dataclasses.field(
        default_factory=list
    )
    run_errors: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    environment: dict[str, Any] = dataclasses.field(default_factory=dict)
    plan_resolved: dict[str, Any] = dataclasses.field(default_factory=dict)
    chain_resolved: dict[str, Any] = dataclasses.field(default_factory=dict)
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    preflight: list[OperatorReport] = dataclasses.field(default_factory=list)
    episodes: list[EpisodeReport] = dataclasses.field(default_factory=list)
    dataset_checks: list[OperatorReport] = dataclasses.field(
        default_factory=list
    )
    summary: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_json_dict(self, compact_masks: bool = True) -> dict[str, JsonValue]:
        """Returns the report as a strict JSON dictionary.

        Args:
            compact_masks: Passed to `OperatorReport.to_json_dict` for the
                run-scope and dataset-scope results, where it is reserved
                and has no effect.

        Returns:
            The JSON dictionary.
        """
        return sanitize_json(
            {
                "report_schema_version": self.report_schema_version,
                "run_id": self.run_id,
                "dataset_id": self.dataset_id,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "run_status": self.run_status,
                "report_complete": self.report_complete,
                "execution_fingerprint": self.execution_fingerprint,
                "input_manifest": self.input_manifest,
                "run_errors": self.run_errors,
                "environment": self.environment,
                "plan_resolved": self.plan_resolved,
                "chain_resolved": self.chain_resolved,
                "config": self.config,
                "preflight": [
                    report.to_json_dict(compact_masks)
                    for report in self.preflight
                ],
                "episodes": [
                    episode.to_json_dict() for episode in self.episodes
                ],
                "dataset_checks": [
                    report.to_json_dict(compact_masks)
                    for report in self.dataset_checks
                ],
                "summary": self.summary,
            }
        )

    def write_json(self, fp: TextIO) -> None:
        """Writes the report to a file as strict, compact JSON.

        The content is the same as that of `to_json_dict`. An interruption
        or a disk error propagates as an exception, in which case the file
        must not be treated as complete.

        Args:
            fp: Text file opened for writing.
        """
        json.dump(
            self.to_json_dict(),
            fp,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> RunReport:
        """Rebuilds a run report from its persisted JSON dictionary.

        This lets a report read back from disk serve as the `resume_from`
        argument of a later run. The nested operator, episode and
        conversion reports are rebuilt level by level. Unknown keys are
        ignored, so that reports written by another version of the schema
        still load.

        Args:
            data: Dictionary produced by `to_json_dict`.

        Returns:
            The rebuilt report.
        """
        return _rebuild(
            cls,
            data,
            nested={
                "preflight": OperatorReport.from_json_dict,
                "episodes": EpisodeReport.from_json_dict,
                "dataset_checks": OperatorReport.from_json_dict,
            },
        )


def unverified_report(
    summary: str,
    *,
    reason_code: str = "EVIDENCE_INSUFFICIENT",
    observed: dict[str, Any] | None = None,
    **kwargs: Any,
) -> OperatorReport:
    """Builds a warning report for a check that could not be verified.

    The measurements are kept, while a verdict that the evidence cannot
    support is explicitly withheld: the evidence is marked as not verified
    and not accepted.

    Args:
        summary: One-sentence statement of why the check is unverified. It
            is also used as the failure description.
        reason_code: Stable machine-readable code.
        observed: Measured values, or None.
        **kwargs: Further arguments for `OperatorReport.make`. An
            `evidence` dictionary is extended with the two markers.

    Returns:
        A completed report with the verdict ``warn`` and one failure
        description.
    """
    evidence = {
        **(kwargs.pop("evidence", None) or {}),
        "verification_performed": False,
        "acceptance_status": "incomplete",
    }
    return OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="warn",
        reason_code=reason_code,
        summary=summary,
        observed=observed,
        evidence=evidence,
        failures=[
            FailureDescription(
                summary=summary,
                detail=summary,
                reason_code=reason_code,
                observed=observed,
                evidence=evidence,
                quantification_note=None
                if observed
                else "evidence required for a verdict is missing",
                suggestion=(
                    "re-check after supplying evidence; this result does not "
                    "prove conformance"
                ),
            )
        ],
        **kwargs,
    )
