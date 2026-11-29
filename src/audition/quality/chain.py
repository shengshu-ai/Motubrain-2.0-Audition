# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Chain of Responsibility that executes an inspection plan.

Every unit of work in a run is a `Handler`. A handler does its own work,
stores the outcome, and then passes the context on to its
`next_handler`. Handlers are independent: a failed or warning check never
cuts off the handlers behind it. `Handler.handle` contains ordinary
exceptions and propagates process interrupts immediately. The runner records
one result per planned instance in a completed run.

Handlers:

*   `OperatorHandler` runs one operator instance and records one
    `reporting.OperatorReport` in the `ResultRegistry`.
*   `ConversionHandler` converts the source episode and attaches the outcome
    to the context.
*   `HookHandler` runs a framework callback at a fixed position.
*   `DatasetMapHandler` runs the per-episode map step of dataset-scope
    operators.
*   `DatasetFinalizeHandler` produces the dataset-level reports once every
    episode has been mapped.

`ChainBuilder` assembles one chain per scope.

Episode chain, handled once per episode::

    pre_convert operators
      -> ConversionHandler
      -> post_convert operators
      -> HookHandler            (only when a hook is given)
      -> aggregate operators
      -> DatasetMapHandler

Run chain, handled once before the episodes: the run-scope operators.

Dataset chain, handled once after all episodes: one
`DatasetFinalizeHandler`.

Inside a stage, operators are ordered so that every instance runs after the
instances named in its ``after`` and ``requires_pass`` lists; instances
without such constraints keep their plan order.

A handler may skip its own work and record why. `OperatorHandler` does so
through a fixed sequence of gates. A failing ``pre_convert`` operator sets
`ChainContext.circuit_broken`, after which `ConversionHandler` skips the
conversion and the operators that need the converted view record a skipped
result. Aggregate operators still run so that the episode gets a summary.
"""

from collections.abc import Callable, Sequence
import contextlib
import copy
import dataclasses
import itertools
import json
import logging
import time
from typing import Any, cast

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.formats import convert
from audition.quality import input_gate
from audition.quality import missing_policy
from audition.quality import plan
from audition.quality import registry as registry_lib

_LOGGER = logging.getLogger(__name__)

MAP_STATUSES = ("completed", "skipped", "error", "not_applicable")


def data_kind_mismatch(
    info: registry_lib.OperatorInfo | None, plan_meta: dict
) -> str | None:
    """Explains why an operator does not apply to the profile's data kind.

    Args:
        info: Registry metadata of the operator.
        plan_meta: Plan metadata; ``data_kind`` is the kind declared by the
            profile.

    Returns:
        A user-facing reason when the operator declares the data kinds it
        supports and the profile's kind is not among them. None when either
        side declares nothing or the kind is supported.
    """
    kind = plan_meta.get("data_kind")
    kinds = tuple(getattr(info, "data_kinds", ()) or ())
    if not kind or not kinds or kind in kinds:
        return None
    return f"only applies to {'/'.join(kinds)} data; current data_kind={kind}"


class FrameworkError(status.AuditionError):
    """An internal framework invariant was violated.

    Raised, for example, when a result is recorded twice. It is not a
    statement about the data.
    """


class ChainValidationError(status.AuditionError):
    """A dependency is unknown or crosses scopes."""


@dataclasses.dataclass
class ResolvedInstance:
    """A planned operator instance bound to its implementation.

    Attributes:
        planned: Plan entry of the instance.
        info: Registry metadata of the selected operator. None when the
            operator could not be resolved; the framework then records an
            error result in its place.
        operator: Constructed operator. None when it could not be resolved.
    """

    planned: plan.PlannedOperator
    info: registry_lib.OperatorInfo | None
    operator: protocols.Operator | None

    @property
    def dataset_operator(self) -> protocols.DatasetOperator:
        """Returns the dataset implementation validated by the registry."""
        if self.operator is None:
            raise FrameworkError("dataset operator is unresolved")
        return cast(protocols.DatasetOperator, self.operator)


@dataclasses.dataclass
class ChainContext:
    """State that travels along a chain.

    Attributes:
        plan_meta: Plan metadata such as ``mode``, ``purpose`` and
            ``data_kind``.
        episode: Record of the episode being handled; None in the run and
            dataset chains.
        subject_id: Subject the results belong to: the input id in the
            episode chain, the run id in the run chain and the dataset id in
            the dataset chain.
        conversion: Outcome of the conversion, set by `ConversionHandler`.
        conversion_params: Resolved converter parameters.
        run: Run information, available to run-scope operators.
        selected_ids: Subject ids selected for inspection. None applies the
            sampling declared by each operator instance instead.
        all_input_ids: Ids of all enumerated inputs, which form the sampling
            population.
        sampled: Whether this episode was selected, per sampled instance id.
            The runner samples over the full input set and hands the result
            to every episode.
        circuit_broken: Whether a ``pre_convert`` operator failed for this
            episode (fail-fast circuit breaker).
    """

    plan_meta: dict
    episode: protocols.EpisodeRecord | None = None
    subject_id: str = ""
    conversion: convert.ConvertOutcome | None = None
    conversion_params: dict = dataclasses.field(default_factory=dict)
    run: protocols.RunInfo | None = None
    selected_ids: set[str] | None = None
    all_input_ids: list[str] = dataclasses.field(default_factory=list)
    sampled: dict[str, bool] = dataclasses.field(default_factory=dict)
    circuit_broken: bool = False


Stamper = Callable[
    [reporting.OperatorReport, ChainContext], reporting.OperatorReport
]


@dataclasses.dataclass
class ResultRegistry:
    """Results keyed by ``(scope, subject_id, instance_id)``.

    Handlers record their result here and read the results of earlier
    handlers from it.
    """

    _results: dict[tuple, reporting.OperatorReport] = dataclasses.field(
        default_factory=dict
    )

    def record(
        self,
        scope: str,
        subject_id: str,
        instance_id: str | None,
        report: reporting.OperatorReport,
    ) -> None:
        """Stores the result of one instance for one subject.

        Raises:
            FrameworkError: If a result is already recorded under the key.
        """
        if not instance_id:
            raise FrameworkError("a result must have an instance ID")
        key = (scope, subject_id, instance_id)
        if key in self._results:
            raise FrameworkError(
                f"duplicate result registration: {key} (exactly one per "
                "instance)"
            )
        self._results[key] = report

    def get(
        self, scope: str, subject_id: str, instance_id: str
    ) -> reporting.OperatorReport | None:
        """Returns the recorded result, or None when there is none."""
        return self._results.get((scope, subject_id, instance_id))

    def episode_results(
        self, subject_id: str
    ) -> list[reporting.OperatorReport]:
        """Returns the episode-scope results of one episode, in record order."""
        return [
            report
            for (scope, subject, _), report in self._results.items()
            if scope == "episode" and subject == subject_id
        ]

    def scope_results(self, scope: str) -> list[reporting.OperatorReport]:
        """Returns all results of one scope, in record order."""
        return [
            report
            for (recorded_scope, _, _), report in self._results.items()
            if recorded_scope == scope
        ]


class Handler:
    """Base class of the chain nodes.

    Subclasses implement `process_guarded`. `handle` runs it and then passes
    the context on after success or an ordinary exception. Process
    interrupts propagate immediately.
    """

    def __init__(self, next_handler: "Handler | None" = None):
        self._next = next_handler

    def handle(self, ctx: ChainContext) -> None:
        """Processes the context and passes it on to the next handler.

        An exception raised by this handler is logged to
        ``audition.quality.chain`` and otherwise ignored, so that a defect in
        one node cannot cut off the rest of the chain.
        """
        try:
            self.process_guarded(ctx)
        except Exception:
            _LOGGER.exception(
                "%s failed; continuing with the next handler",
                type(self).__name__,
            )
        if self._next is not None:
            self._next.handle(ctx)

    def process_guarded(self, ctx: ChainContext) -> None:
        """Does the work of this handler; the base implementation is empty."""


def _scope(instance: ResolvedInstance) -> str:
    """Returns the scope of an instance; unresolved ones count as episode."""
    return instance.info.scope if instance.info else "episode"


def _is_readonly_write(exc: Exception) -> bool:
    """Recognizes NumPy write errors without matching unrelated messages."""
    return isinstance(exc, ValueError) and str(exc) in {
        "assignment destination is read-only",
        "output array is read-only",
        "output array is read-only.",
    }


def _exception_error(exc: BaseException) -> dict[str, str]:
    """Describes an exception as the ``error`` field of a report."""
    return {
        "type": type(exc).__name__,
        "kind": "infrastructure",
        "message": str(exc),
    }


def _error_report(
    reason_code: str,
    summary: str,
    *,
    error: dict | None = None,
    details: dict | None = None,
) -> reporting.OperatorReport:
    """Builds an error report; the error defaults to a framework error."""
    return reporting.OperatorReport(
        execution_status="error",
        reason_code=reason_code,
        summary=summary,
        error=error
        or {
            "type": "FrameworkError",
            "kind": "infrastructure",
            "message": summary,
        },
        details=details,
    )


def _validated(
    report: reporting.OperatorReport, instance_id: str
) -> reporting.OperatorReport:
    """Replaces a report that violates the report contract by an error.

    This rejects reports that look like a result but checked nothing.
    """
    violations = report.validate()
    if not violations:
        return report
    return _error_report(
        status.INVALID_OPERATOR_REPORT,
        f"{instance_id} returned a non-compliant report: "
        f"{'; '.join(violations[:5])}",
        details={
            "rejected_report": report.to_json_dict(),
            "violations": violations,
        },
    )


def _stamp_identity(
    report: reporting.OperatorReport, instance: ResolvedInstance
) -> None:
    """Fills in the identity fields of a report.

    Operators only provide the verdict and its content; instance id,
    operator id and version, parameters, port binding, scope and quality
    stage are stamped by the framework.
    """
    planned = instance.planned
    info = instance.info
    report.instance_id = planned.instance_id
    report.operator_id = planned.operator_id
    report.required = planned.required
    if planned.affected_targets:
        report.affected_targets = list(planned.affected_targets)
        for mask in report.masks:
            if not mask.affected_targets:
                mask.affected_targets = list(planned.affected_targets)
    report.resolved_params = dict(planned.params)
    if planned.ports is not None and (
        planned.ports.inputs or planned.ports.outputs
    ):
        report.port_binding = planned.ports.to_json_dict()
    if info is not None:
        report.operator_version = info.version
        report.scope = info.scope
        # Quality stage: a pre_convert check of the source format belongs to
        # "format"; every check on MBDF (post_convert, aggregate, dataset)
        # belongs to "filter". Run-scope results are stamped by the runner,
        # which knows the input of the run.
        if info.scope != "run":
            report.qc_stage = (
                "format" if info.stage == "pre_convert" else "filter"
            )


def _described_report(
    exc: status.DescribedError, verdict: str, *, elapsed: float
) -> reporting.OperatorReport:
    """Converts a described error raised by an operator into a report.

    Args:
        exc: Error carrying the failure description.
        verdict: ``fail`` for a data defect, ``warn`` for insufficient
            evidence.
        elapsed: Run time of the operator in milliseconds.

    Returns:
        A completed report with one failure description. A denied read is
        reported as an error instead, and a failure that only states missing
        evidence is downgraded to a warning.
    """
    # Some operators wrap a failed read as a missing asset. A denied read is
    # an execution failure, never evidence that the data are corrupt.
    if isinstance(exc.__cause__, PermissionError):
        cause = exc.__cause__
        return _error_report(
            type(cause).__name__, str(exc), error=_exception_error(cause)
        )
    missing_policy.classify_missing_exception(exc)
    if isinstance(exc, status.EvidenceInsufficientError):
        exc.evidence = {
            **(exc.evidence or {}),
            "verification_performed": False,
            "acceptance_status": "incomplete",
        }
    failure = reporting.FailureDescription(
        summary=exc.message,
        detail=exc.message,
        reason_code=exc.reason_code,
        observed=exc.observed,
        thresholds=exc.thresholds,
        evidence=exc.evidence,
        impact=exc.impact,
        quantification_note=None
        if (exc.observed or exc.impact)
        else "operator exception without quantified data",
        suggestion=exc.suggestion,
    )
    report = reporting.OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="rework" if verdict == "fail" else "warn",
        reason_code=exc.reason_code,
        summary=exc.message,
        failures=[failure],
        observed=exc.observed,
        thresholds=exc.thresholds,
        elapsed_ms=elapsed,
        evidence=exc.evidence,
    )
    report.impact = exc.impact
    return missing_policy.missing_evidence_warning(report)


def _described_verdict(exc: status.DescribedError) -> str:
    """Returns the verdict a described error stands for."""
    if isinstance(exc, status.EvidenceInsufficientError):
        return "warn"
    return "fail"


def apply_failure_policy(
    report: reporting.OperatorReport, planned: plan.PlannedOperator
) -> reporting.OperatorReport:
    """Applies the explicit ``on_fail: warn`` policy of an instance.

    The policy only affects valid, completed results of non-required
    instances. The failure stays auditable: the original verdict and
    disposition are kept in ``details``. Defect masks of an advisory result
    cannot remove training frames, even when the verdict is ``pass``.
    Technical errors and results of framework aggregate operators (ids
    starting with ``SYS-``) keep their blocking semantics.

    Args:
        report: Result of the instance.
        planned: Plan entry of the instance.

    Returns:
        The report itself when the policy does not apply, otherwise a copy
        whose defect masks no longer take part in the gate and whose
        ``fail`` verdict is replaced by ``warn``.
    """
    if (
        planned.on_fail != "warn"
        or planned.required
        or planned.operator_id.startswith("SYS-")
        or report.execution_status != "completed"
        or report.validate()
    ):
        return report
    report = copy.copy(report)
    report.masks = [
        dataclasses.replace(mask, participates_in_gate=False)
        if mask.usage == "defect"
        else mask
        for mask in report.masks
    ]
    if report.verdict == "fail":
        report.details = {
            **(report.details or {}),
            "on_fail": "warn",
            "original_verdict": report.verdict,
            "original_disposition": report.disposition,
        }
        report.verdict = "warn"
        report.disposition = "warn"
    return report


def _inapplicable_report(
    planned: plan.PlannedOperator,
) -> reporting.OperatorReport:
    """Builds the result of an instance that a profile declared inapplicable."""
    reason = planned.inapplicable
    return reporting.OperatorReport(
        execution_status="not_applicable",
        reason_code=status.NOT_APPLICABLE,
        summary=f"{planned.instance_id} not applicable: {reason}",
        evidence={"declared_by": "profile", "reason": reason},
    )


def _evaluation_context(
    ctx: ChainContext,
    planned: plan.PlannedOperator,
    prior_reports: dict[str, reporting.OperatorReport],
    *,
    run: protocols.RunInfo | None,
) -> protocols.EvaluationContext:
    """Builds the context that is handed to an operator."""
    return protocols.EvaluationContext(
        params=planned.params,
        view=getattr(ctx.episode, "_view", None),
        source_view=getattr(ctx.episode, "_source_view", None),
        conversion=ctx.conversion.report
        if ctx.conversion is not None
        else None,
        conversion_params=ctx.conversion_params,
        outputs=planned.outputs or protocols.OutputSelection(),
        prior_reports=prior_reports,
        episode=ctx.episode,
        run=run,
    )


class OperatorHandler(Handler):
    """Runs one operator instance and records exactly one result.

    Before the operator runs, the handler evaluates a fixed sequence of
    gates. The first gate that applies decides the result and the operator
    is not run:

    1.  Schema: the MBDF schema of the episode could not be negotiated
        (skipped).
    2.  Skeleton: the MBDF episode lacks its metadata, its assets or the
        state container the operator needs (unverified warning or skipped).
    3.  Sampling: the episode was not selected for this instance (skipped).
    4.  Profile: a profile declared that the check does not apply to the
        dataset (not applicable).
    5.  Circuit breaker: a ``pre_convert`` operator failed and this operator
        needs the converted view (skipped).
    6.  Source stage: a ``pre_convert`` operator in ``filter`` mode, or one
        that does not support the input format (not applicable).
    7.  View format: no variant for the format of the view (skipped), or a
        filter-stage check in ``format`` mode (not applicable).
    8.  Conversion: the conversion failed and this operator needs the
        converted view (skipped).
    9.  Data kind: the operator does not support the profile's data kind
        (not applicable).
    10. Applicability: the plan limits the instance to other purposes or
        formats (not applicable).
    11. Dependencies: an instance named in ``requires_pass`` did not pass
        (skipped).

    If no gate applies, the declared inputs are checked and the operator is
    evaluated. Described errors raised by the operator become a ``fail`` or
    ``warn`` result, any other exception becomes an error result, and a
    returned report that violates the report contract is replaced by an
    error.

    The result then passes the missing-evidence and ``on_fail`` policies. A
    failing ``pre_convert`` result is quarantined and trips the circuit
    breaker. Finally the report is stamped and recorded.

    Attributes:
        chain_ctx: Context the chain was built with. Plan metadata is read
            from it.
        instance: Operator instance to run.
        stamper: Callback that adds the run-level fields to a report.
        registry: Registry the result is recorded in.
    """

    def __init__(
        self,
        chain_ctx: ChainContext,
        instance: ResolvedInstance,
        stamper: Stamper,
        registry: ResultRegistry,
        next_handler: Handler | None = None,
    ):
        super().__init__(next_handler)
        self.chain_ctx = chain_ctx
        self.instance = instance
        self.stamper = stamper
        self.registry = registry
        self._requirements: protocols.AssetRequirements | None = None

    def _requirements_for(
        self, operator: protocols.Operator
    ) -> protocols.AssetRequirements:
        """Gets the declaration once when a gate or evaluation needs it."""
        if self._requirements is None:
            self._requirements = operator.requirements()
        return self._requirements

    def process_guarded(self, ctx: ChainContext) -> None:
        """Runs the instance and records its result in the registry."""
        planned = self.instance.planned
        try:
            report = self._run(ctx)
        except Exception as exc:  # noqa: BLE001
            # A defect outside `evaluate`, for example in `requirements`,
            # must still produce a result instead of being lost in `handle`.
            report = _error_report(
                status.INVALID_OPERATOR_IMPLEMENTATION,
                f"{planned.instance_id} pre-step failed: "
                f"{type(exc).__name__}: {exc}",
                error=_exception_error(exc),
            )
        report = apply_failure_policy(
            missing_policy.missing_evidence_warning(report), planned
        )
        self._trip_circuit_breaker(report, ctx)
        self._stamp_identity(report)
        report = self.stamper(report, ctx)
        self.registry.record(
            _scope(self.instance), ctx.subject_id, planned.instance_id, report
        )

    def _trip_circuit_breaker(
        self, report: reporting.OperatorReport, ctx: ChainContext
    ) -> None:
        """Quarantines the episode when a ``pre_convert`` check failed.

        A data defect found in the source container is fatal for the
        episode. The flag set here makes the following handlers skip the
        expensive conversion and the ``post_convert`` operators; aggregate
        operators still run.
        """
        info = self.instance.info
        if (
            report.verdict == "fail"
            and info is not None
            and info.stage == "pre_convert"
        ):
            report.disposition = "quarantine"
            ctx.circuit_broken = True

    def _stamp_identity(self, report: reporting.OperatorReport) -> None:
        """Stamps identity fields and corrects the stage of audits."""
        _stamp_identity(report, self.instance)
        # A conversion audit executed in format mode belongs to the format
        # stage: it depends on the conversion report of this run, which is
        # not available when the filter stage is run on its own later.
        if (
            self.chain_ctx.plan_meta.get("mode") == "format"
            and report.qc_stage == "filter"
            and self._conversion_audit()
        ):
            report.qc_stage = "format"

    def _conversion_audit(self) -> bool:
        """Returns whether the operator audits this run's conversion.

        Such operators declare that they need the conversion report.
        """
        operator = self.instance.operator
        if operator is None:
            return False
        try:
            return bool(
                getattr(
                    self._requirements_for(operator), "conversion_report", False
                )
            )
        except Exception:  # noqa: BLE001
            # A failing `requirements` is reported by the execution path.
            return False

    def _needs_converted_view(self) -> bool:
        """Returns whether the operator reads the converted (MBDF) view."""
        info, operator = self.instance.info, self.instance.operator
        if info is None:
            return True
        if info.stage == "post_convert":
            return not info.aggregates
        return (
            info.stage == "aggregate"
            and operator is not None
            and self._requirements_for(operator).view_required
        )

    def _run(self, ctx: ChainContext) -> reporting.OperatorReport:
        """Returns the result of the first gate that applies, or runs.

        The order of the gates is part of the behaviour: it decides which
        reason is reported when several apply.
        """
        gates = (
            self._gate_schema,
            self._gate_skeleton,
            self._gate_sampling,
            self._gate_inapplicable,
            self._gate_circuit_breaker,
            self._gate_source_stage,
            self._gate_view_format,
            self._gate_conversion,
            self._gate_data_kind,
            self._gate_applicability,
            self._gate_dependencies,
        )
        for gate in gates:
            report = gate(ctx)
            if report is not None:
                return report
        return self._execute(ctx)

    def _gate_schema(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Skips every operator of an episode whose schema is unsupported."""
        if (
            ctx.episode is not None
            and getattr(ctx.episode, "_schema_ok", True) is False
        ):
            instance_id = self.instance.planned.instance_id
            return reporting.OperatorReport(
                execution_status="skipped",
                reason_code=status.UNSUPPORTED_SCHEMA,
                summary=(
                    f"MBDF schema negotiation failed, skipping {instance_id}"
                ),
            )
        return None

    def _gate_skeleton(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Blocks operators that need parts of a broken MBDF skeleton.

        Missing or corrupt ``meta.json``, or an episode without any asset,
        blocks every operator that reads the converted view. A missing
        ``state.pt`` alone blocks only operators that declare signals. The
        skeleton defect itself is recorded once by the runner; aggregate
        operators that need no view still run.
        """
        skeleton = (
            getattr(ctx.episode, "_skeleton", None)
            if ctx.episode is not None
            else None
        )
        if not skeleton or not self._needs_converted_view():
            return None
        blocked = skeleton["meta"] is not None or not skeleton["has_assets"]
        if (
            not blocked
            and not skeleton["state_pt"]
            and self.instance.operator is not None
        ):
            blocked = bool(
                getattr(
                    self._requirements_for(self.instance.operator),
                    "signals",
                    (),
                )
                or ()
            )
        if not blocked:
            return None
        if skeleton["meta"] in (None, "missing"):
            ref = (
                dataview.DataRef("metadata", "episode")
                if skeleton["meta"]
                else dataview.DataRef("signal", "*")
            )
            return input_gate.access_report(
                [
                    dataview.DataDescriptor(
                        ref, "missing", reason="MBDF skeleton absent"
                    )
                ]
            )
        return reporting.OperatorReport(
            execution_status="skipped",
            reason_code=status.DEPENDENCY_UNSATISFIED,
            summary=(
                "required MBDF skeleton missing, skipping "
                f"{self.instance.planned.instance_id}"
            ),
            evidence={"skeleton": dict(skeleton)},
        )

    def _gate_sampling(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Skips an episode that sampling did not select.

        The result still counts as planned but takes no part in the
        verdict.
        """
        if self._selected(ctx):
            return None
        return reporting.OperatorReport(
            execution_status="skipped",
            selection="not_selected",
            reason_code=status.NOT_SELECTED_FOR_SAMPLING,
            summary=f"sampling did not select {ctx.subject_id}",
        )

    def _gate_inapplicable(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Reports a check that a profile declared inapplicable.

        No later gate is evaluated for such an instance and the operator is
        not run.
        """
        planned = self.instance.planned
        if planned.inapplicable:
            return _inapplicable_report(planned)
        return None

    def _gate_circuit_breaker(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Blocks operators on the converted view once the breaker tripped.

        Aggregate operators are exempt: they collect the failure and the
        blocked results and mark the episode as quarantined.
        """
        if ctx.circuit_broken and self._needs_converted_view():
            return reporting.OperatorReport(
                execution_status="skipped",
                reason_code=status.PRE_CONVERT_DEFECT_BLOCKED,
                summary=(
                    "pre-convert source checks found fatal defects; "
                    "circuit-breaking "
                    f"{self.instance.planned.instance_id}"
                ),
            )
        return None

    def _gate_source_stage(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Decides whether a ``pre_convert`` source check applies.

        Source checks do not run in ``filter`` mode, and a check written for
        one source format does not apply to another input format.
        """
        info = self.instance.info
        if info is None or info.stage != "pre_convert":
            return None
        instance_id = self.instance.planned.instance_id
        if self.chain_ctx.plan_meta.get("mode", "full") == "filter":
            return reporting.OperatorReport(
                execution_status="not_applicable",
                reason_code=status.FILTER_MODE_SOURCE_CHECK,
                summary=(
                    "filter mode skips source-format checks; skipping "
                    f"{instance_id}"
                ),
            )
        fmt = self._effective_format(ctx)
        if not fmt or fmt in info.supported_formats:
            return None
        stage_note = (
            "filter-stage input is MBDF"
            if fmt == "mbdf"
            else f"current input format {fmt} has no such source-format check"
        )
        return reporting.OperatorReport(
            execution_status="not_applicable",
            reason_code=status.FORMAT_STAGE_ONLY,
            summary=(
                f"{instance_id} is a format-stage source-format check "
                f"(supports {'/'.join(info.supported_formats)}),"
                f"{stage_note}, not applicable"
            ),
            evidence={
                "qc_stage": "format",
                "supported_formats": list(info.supported_formats),
                "input_format": fmt,
            },
        )

    def _gate_view_format(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Decides whether a check on the converted view applies.

        An operator without a variant for the format of the view is skipped.
        In ``format`` mode only source checks, the conversion and conversion
        audits run; the remaining filter-stage checks are left for a
        separate ``filter`` run on the converted data, which can be repeated.
        """
        info = self.instance.info
        if info is None or info.stage == "pre_convert":
            return None
        instance_id = self.instance.planned.instance_id
        if (
            self._needs_converted_view()
            and "*" not in info.supported_formats
            and (self._effective_format(ctx) or "mbdf")
            not in info.supported_formats
        ):
            return reporting.OperatorReport(
                execution_status="skipped",
                reason_code=status.NO_APPLICABLE_VARIANT,
                summary=(
                    f"{instance_id} does not support the "
                    f"{self._effective_format(ctx) or 'mbdf'} data view "
                    f"(supported: {', '.join(info.supported_formats)}); "
                    "run it on converted data"
                ),
            )
        if (
            self.chain_ctx.plan_meta.get("mode", "full") == "format"
            and self._needs_converted_view()
            and info.scope == "episode"
            and not self._conversion_audit()
        ):
            return reporting.OperatorReport(
                execution_status="not_applicable",
                reason_code=status.FILTER_STAGE_DEFERRED,
                summary=(
                    "format mode does not run filter-stage check "
                    f"{instance_id}; "
                    "deferred to a separate run on conversion output "
                    "(mode=filter)"
                ),
                evidence={"qc_stage": "filter", "mode": "format"},
            )
        return None

    def _gate_conversion(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Skips operators that need the output of a failed conversion.

        Aggregate operators do not depend on the converted data and still
        run, so that a quarantined episode gets a summary as well.
        """
        if (
            ctx.episode is not None
            and getattr(ctx.episode, "format", None) != "mbdf"
            and ctx.conversion is not None
            and ctx.conversion.report.execution_status != "completed"
            and self._needs_converted_view()
        ):
            return reporting.OperatorReport(
                execution_status="skipped",
                reason_code=status.CONVERSION_FAILED,
                summary=(
                    "conversion failed, skipping "
                    f"{self.instance.planned.instance_id}"
                ),
            )
        return None

    def _gate_data_kind(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Marks operators for another data kind as not applicable."""
        info = self.instance.info
        plan_meta = self.chain_ctx.plan_meta
        kind_reason = data_kind_mismatch(info, plan_meta)
        if info is None or not kind_reason:
            return None
        return reporting.OperatorReport(
            execution_status="not_applicable",
            reason_code=status.NOT_APPLICABLE,
            summary=f"{self.instance.planned.instance_id} {kind_reason}",
            evidence={
                "data_kind": plan_meta.get("data_kind"),
                "operator_data_kinds": list(info.data_kinds),
            },
        )

    def _gate_applicability(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Applies the purpose and format limits declared in the plan."""
        planned = self.instance.planned
        if planned.applicability is None:
            return None
        purpose = self.chain_ctx.plan_meta.get("purpose", "unspecified")
        fmt = self._effective_format(ctx)
        if planned.applicability.applies(purpose=purpose, fmt=fmt or ""):
            return None
        return reporting.OperatorReport(
            execution_status="not_applicable",
            reason_code=status.NOT_APPLICABLE,
            summary=(
                f"{planned.instance_id} not applicable for "
                f"purpose={purpose} format={fmt}"
            ),
        )

    def _gate_dependencies(
        self, ctx: ChainContext
    ) -> reporting.OperatorReport | None:
        """Skips the instance when a ``requires_pass`` dependency failed.

        A dependency counts as passed only when it completed with a ``pass``
        verdict and complete verification. The evidence names the blocking
        instance and its outcome, so that the root cause of a cascade of
        skipped results can be located by a machine.
        """
        planned = self.instance.planned
        scope = _scope(self.instance)
        for dependency in planned.requires_pass:
            prior = self.registry.get(scope, ctx.subject_id, dependency)
            if (
                prior is None
                or prior.execution_status != "completed"
                or prior.verdict != "pass"
                or reporting.verification_status(prior) != "complete"
            ):
                return reporting.OperatorReport(
                    execution_status="skipped",
                    reason_code=status.DEPENDENCY_NOT_PASSED,
                    summary=(
                        f"dependency {dependency} did not pass; skipping "
                        f"{planned.instance_id}"
                    ),
                    evidence={
                        "blocked_by": dependency,
                        "prior_status": prior.execution_status
                        if prior
                        else None,
                        "prior_verdict": prior.verdict if prior else None,
                    },
                )
        return None

    def _execute(self, ctx: ChainContext) -> reporting.OperatorReport:
        """Checks the declared inputs, evaluates the operator and classifies.

        Returns:
            The validated report of the operator; the availability report
            when a declared input is unavailable; a ``fail`` or ``warn``
            report for a described error; an error report for any other
            exception or for an unresolved operator.
        """
        planned = self.instance.planned
        operator = self.instance.operator
        if operator is None:
            return _error_report(
                status.MISSING_OPERATOR_RESULT,
                f"operator {planned.operator_id} could not be resolved; "
                "no result",
            )
        requirements = self._requirements_for(operator)
        started = time.monotonic()
        try:
            blocked = input_gate.check_inputs(
                self._input_view(ctx, requirements), requirements
            )
            if blocked is not None:
                return blocked
            report = operator.evaluate(self._eval_ctx(ctx))
            report.elapsed_ms = (time.monotonic() - started) * 1000
        except dataview.DataAccessError as exc:
            return input_gate.exception_report(exc) or self._unexpected_error(
                exc
            )
        except status.DescribedError as exc:
            return _described_report(
                exc,
                _described_verdict(exc),
                elapsed=(time.monotonic() - started) * 1000,
            )
        except Exception as exc:  # noqa: BLE001
            # Any other exception is an infrastructure error, not a
            # statement about the data.
            return self._unexpected_error(exc)
        return _validated(report, planned.instance_id)

    def _input_view(
        self, ctx: ChainContext, requirements: protocols.AssetRequirements
    ) -> dataview.DataView | None:
        """Returns the view the operator reads its inputs from."""
        info = self.instance.info
        attribute = (
            "_source_view"
            if (
                requirements.source_view
                or (info and info.stage == "pre_convert")
            )
            else "_view"
        )
        return getattr(ctx.episode, attribute, None)

    def _unexpected_error(self, exc: Exception) -> reporting.OperatorReport:
        """Builds the error report for an exception raised by an operator."""
        instance_id = self.instance.planned.instance_id
        if _is_readonly_write(exc):
            # Writing in place to read-only evidence is a defect of the
            # operator implementation, not a statement about the data.
            return _error_report(
                status.INVALID_OPERATOR_IMPLEMENTATION,
                f"{instance_id} in-place write to read-only data: {exc}",
                error={
                    "type": "ValueError",
                    "kind": "infrastructure",
                    "message": str(exc),
                },
            )
        return _error_report(
            type(exc).__name__,
            f"{instance_id} execution error: {exc}",
            error=_exception_error(exc),
        )

    def _selected(self, ctx: ChainContext) -> bool:
        """Returns whether sampling selects the subject for this instance."""
        if ctx.selected_ids is not None:
            return ctx.subject_id in ctx.selected_ids
        sampling = self.instance.planned.sampling
        if sampling is None or sampling.strategy == "all":
            return True
        if _scope(self.instance) != "episode":
            # The sampling population consists of episodes; run-scope and
            # dataset-scope checks are not sampled per episode.
            return True
        presampled = ctx.sampled.get(self.instance.planned.instance_id)
        if presampled is not None:
            # The runner sampled once over the full input set. Sampling must
            # not be repeated for every episode on its own.
            return presampled
        population = list(ctx.all_input_ids) or [ctx.subject_id]
        return ctx.subject_id in sampling.select(population)

    def _effective_format(self, ctx: ChainContext) -> str | None:
        """Returns the format of the data the operator will see."""
        fmt = (
            getattr(ctx.episode, "format", None)
            if ctx.episode is not None
            else None
        )
        if (
            self._needs_converted_view()
            and fmt != "mbdf"
            and ctx.conversion is not None
        ):
            # After the conversion, operators on the converted view see MBDF.
            return "mbdf"
        return fmt

    def _eval_ctx(self, ctx: ChainContext) -> protocols.EvaluationContext:
        """Builds the evaluation context, including the prior results.

        Dependencies are always visible. Aggregate operators additionally
        see every result recorded for the episode so far.
        """
        planned = self.instance.planned
        info = self.instance.info
        scope = _scope(self.instance)
        prior = {}
        for dependency in planned.after + planned.requires_pass:
            report = self.registry.get(scope, ctx.subject_id, dependency)
            if report is not None:
                prior[dependency] = report
        if info is not None and (info.aggregates or info.stage == "aggregate"):
            for report in self.registry.episode_results(ctx.subject_id):
                if report.instance_id and report.instance_id not in prior:
                    prior[report.instance_id] = report
        return _evaluation_context(ctx, planned, prior, run=ctx.run)


class ConversionHandler(Handler):
    """Converts the episode and attaches the outcome to the context.

    The provider callback performs the conversion and stores a
    `convert.ConvertOutcome` in ``ctx.conversion``, where the operators that
    follow read it.

    The handler skips the conversion when the fail-fast circuit breaker has
    tripped: a fatal defect in the source makes the expensive conversion
    pointless. A failed conversion report with error type
    ``PRE_CONVERT_DEFECT_BLOCKED`` is stored instead, for auditing. An
    exception raised by the provider is stored as a failed conversion report
    as well, so that it is counted rather than lost. The handler never stops
    the chain.

    Attributes:
        provider: Callback that converts the episode of the given context.
    """

    def __init__(
        self,
        provider: Callable[[ChainContext], Any],
        next_handler: Handler | None = None,
    ):
        super().__init__(next_handler)
        self.provider = provider

    def process_guarded(self, ctx: ChainContext) -> None:
        """Runs the conversion unless the circuit breaker has tripped."""
        if ctx.circuit_broken:
            ctx.conversion = _failed_conversion(
                ctx,
                converter={
                    "converter_id": "(fail-fast)",
                    "selected_by": "circuit_breaker",
                    "target_format": "mbdf",
                },
                error={
                    "type": status.PRE_CONVERT_DEFECT_BLOCKED,
                    "kind": "data_defect",
                    "message": (
                        "pre-convert source checks found fatal defects; "
                        "skipping conversion"
                    ),
                },
            )
            return
        try:
            self.provider(ctx)
        except Exception as exc:  # noqa: BLE001
            ctx.conversion = _failed_conversion(
                ctx,
                converter={
                    "converter_id": "(orchestrator)",
                    "target_format": "mbdf",
                    "selected_by": "orchestrator",
                },
                error={
                    "type": type(exc).__name__,
                    "kind": "infrastructure",
                    "message": f"conversion orchestration error: {exc}",
                },
            )


def _failed_conversion(
    ctx: ChainContext, *, converter: dict[str, str], error: dict[str, str]
) -> convert.ConvertOutcome:
    """Builds the outcome of a conversion that produced no MBDF data."""
    return convert.ConvertOutcome(
        mbdf_uri=None,
        report=reporting.ConversionReport(
            episode_id=getattr(ctx.episode, "episode_id", "") or "",
            converter=converter,
            params={},
            execution_status="error",
            error=error,
        ),
        cache_hit=False,
    )


class HookHandler(Handler):
    """Runs a framework callback at a fixed position of the chain.

    The runner uses it, for example, to record the skeleton defect of an
    episode before the aggregate operators run. The handler has no
    conditions of its own and never stops the chain; an exception raised by
    the hook is contained like any other handler defect.
    """

    def __init__(
        self,
        hook: Callable[[ChainContext], None],
        next_handler: Handler | None = None,
    ):
        super().__init__(next_handler)
        self._hook = hook

    def process_guarded(self, ctx: ChainContext) -> None:
        """Calls the hook with the chain context."""
        self._hook(ctx)


def dataset_instances(
    instances: list[ResolvedInstance],
) -> list[ResolvedInstance]:
    """Returns the dataset-scope instances, in order."""
    return [instance for instance in instances if _scope(instance) == "dataset"]


class DatasetMapHandler(Handler):
    """Runs the map step of the dataset-scope operators for one episode.

    The handler sits at the end of the episode chain. For every dataset
    instance it calls `map_episode` and hands a small partial result to the
    sink. The partial is wrapped in a framework envelope and contains only
    JSON-serialisable data.

    Mapping is not an episode check: nothing is written to the
    `ResultRegistry` and nothing is counted in the episode totals. When the
    required view is unavailable or `map_episode` raises, the envelope
    records ``skipped`` or ``error`` with the reason instead of being
    dropped, so that the dataset result can account for the missing input.

    The handler does nothing when no sink is given. It skips instances that
    a profile declared inapplicable and instances whose operator could not
    be resolved; the finalize step reports both. It never stops the chain.

    Attributes:
        chain_ctx: Context the chain was built with. Plan metadata is read
            from it; the handled context is used when it is None.
        instances: Dataset-scope instances to map.
        registry: Registry whose episode results are passed to the operator
            as prior reports.
        sink: Callback that receives one envelope per instance.
    """

    def __init__(
        self,
        chain_ctx: ChainContext | None = None,
        instances: list[ResolvedInstance] | tuple = (),
        registry: ResultRegistry | None = None,
        sink: Callable[[dict], None] | None = None,
        next_handler: Handler | None = None,
    ):
        super().__init__(next_handler)
        self.chain_ctx = chain_ctx
        self.instances = list(instances)
        self.registry = registry
        self.sink = sink

    def process_guarded(self, ctx: ChainContext) -> None:
        """Maps the episode for every dataset instance."""
        if self.sink is None:
            return
        for instance in self.instances:
            if instance.planned.inapplicable or instance.operator is None:
                continue
            try:
                envelope = self._map_one(ctx, instance)
            except Exception as exc:  # noqa: BLE001
                # Keep a map record for this input whatever went wrong.
                envelope = self._envelope(
                    ctx,
                    instance,
                    "error",
                    status.INVALID_OPERATOR_IMPLEMENTATION,
                    f"map pre-step failed: {type(exc).__name__}: {exc}",
                )
            self.sink(envelope)

    @staticmethod
    def _envelope(
        ctx: ChainContext,
        instance: ResolvedInstance,
        map_status: str,
        reason_code: str | None = None,
        message: str = "",
        data: dict | None = None,
    ) -> dict:
        """Wraps the map outcome of one input in the framework envelope."""
        record = ctx.episode
        return {
            "instance_id": instance.planned.instance_id,
            "operator_id": instance.planned.operator_id,
            "input_id": ctx.subject_id,
            "episode_id": getattr(record, "episode_id", None),
            "input_digest": getattr(record, "input_digest", None),
            "map_status": map_status,
            "reason_code": reason_code,
            "message": message,
            "data": data,
        }

    def _gate(
        self, ctx: ChainContext, instance: ResolvedInstance
    ) -> tuple[str, str] | None:
        """Checks that the view the operator needs is available.

        Returns:
            None when the operator can be mapped, otherwise the reason code
            and a user-facing reason.
        """
        record = ctx.episode
        requirements = instance.dataset_operator.requirements()
        if getattr(record, "_schema_ok", True) is False:
            return status.UNSUPPORTED_SCHEMA, "MBDF schema negotiation failed"
        if requirements.objects:
            view = getattr(
                record,
                "_source_view" if requirements.source_view else "_view",
                None,
            )
            blocked = input_gate.check_inputs(view, requirements)
            if blocked is not None:
                return (
                    blocked.reason_code or status.DEPENDENCY_UNSATISFIED,
                    blocked.summary,
                )
        if requirements.source_view:
            if getattr(record, "_source_view", None) is None:
                return status.DEPENDENCY_UNSATISFIED, "source view unavailable"
            return None
        if not requirements.view_required:
            return None
        if getattr(record, "_view", None) is None:
            if ctx.circuit_broken:
                return (
                    status.PRE_CONVERT_DEFECT_BLOCKED,
                    "fatal pre-convert source defects; not converted",
                )
            if (
                ctx.conversion is not None
                and ctx.conversion.report.execution_status != "completed"
            ):
                return (
                    status.CONVERSION_FAILED,
                    "conversion failed; no MBDF view",
                )
            return status.DEPENDENCY_UNSATISFIED, "no MBDF view"
        skeleton = getattr(record, "_skeleton", None)
        if skeleton:
            if skeleton["meta"] is not None or not skeleton["has_assets"]:
                return (
                    status.DEPENDENCY_UNSATISFIED,
                    "required MBDF skeleton missing",
                )
            if not skeleton["state_pt"] and requirements.signals:
                return status.DEPENDENCY_UNSATISFIED, "state.pt missing"
        return None

    def _map_one(self, ctx: ChainContext, instance: ResolvedInstance) -> dict:
        """Maps one episode for one instance and returns the envelope."""
        envelope = self._not_applicable(ctx, instance)
        if envelope is not None:
            return envelope
        gate = self._gate(ctx, instance)
        if gate is not None:
            return self._envelope(ctx, instance, "skipped", gate[0], gate[1])
        return self._call_map(ctx, instance)

    def _not_applicable(
        self, ctx: ChainContext, instance: ResolvedInstance
    ) -> dict | None:
        """Returns the envelope of an instance that does not apply.

        The checks mirror the applicability gates of `OperatorHandler`: data
        kind, the plan's purpose and format limits, and the formats the
        operator supports.
        """
        planned = instance.planned
        plan_meta = (self.chain_ctx or ctx).plan_meta
        fmt = getattr(ctx.episode, "format", "") or ""
        if ctx.conversion is not None:
            fmt = "mbdf"
        kind_reason = data_kind_mismatch(instance.info, plan_meta)
        if kind_reason:
            return self._envelope(
                ctx,
                instance,
                "not_applicable",
                status.NOT_APPLICABLE,
                kind_reason,
            )
        if planned.applicability is not None:
            purpose = plan_meta.get("purpose", "unspecified")
            if not planned.applicability.applies(purpose=purpose, fmt=fmt):
                return self._envelope(
                    ctx,
                    instance,
                    "not_applicable",
                    status.NOT_APPLICABLE,
                    f"not applicable for purpose={purpose} format={fmt}",
                )
        if (
            instance.info is not None
            and "*" not in instance.info.supported_formats
            and fmt not in instance.info.supported_formats
        ):
            return self._envelope(
                ctx,
                instance,
                "skipped",
                status.NO_APPLICABLE_VARIANT,
                f"{planned.instance_id} has not adapted the {fmt} data view "
                f"yet ({list(instance.info.supported_formats)})",
            )
        return None

    def _call_map(self, ctx: ChainContext, instance: ResolvedInstance) -> dict:
        """Calls `map_episode` and checks that the partial is strict JSON."""
        prior = (
            self.registry.episode_results(ctx.subject_id)
            if self.registry is not None
            else []
        )
        eval_ctx = _evaluation_context(
            ctx,
            instance.planned,
            {
                report.instance_id: report
                for report in prior
                if report.instance_id
            },
            run=None,
        )
        try:
            data = instance.dataset_operator.map_episode(eval_ctx)
        except status.DescribedError as exc:
            return self._envelope(
                ctx, instance, "skipped", exc.reason_code, exc.message
            )
        except Exception as exc:  # noqa: BLE001
            # A technical failure: the map of this input is not complete.
            return self._envelope(
                ctx,
                instance,
                "error",
                type(exc).__name__,
                f"map_episode error: {exc}",
            )
        if not isinstance(data, dict):
            return self._envelope(
                ctx,
                instance,
                "error",
                status.INVALID_OPERATOR_IMPLEMENTATION,
                f"map_episode must return dict, got {type(data).__name__}",
            )
        try:
            data = json.loads(json.dumps(data, allow_nan=False))
        except (TypeError, ValueError) as exc:
            return self._envelope(
                ctx,
                instance,
                "error",
                status.INVALID_OPERATOR_IMPLEMENTATION,
                "map_episode return value is not strict-JSON "
                f"serializable: {exc}",
            )
        return self._envelope(ctx, instance, "completed", data=data)


class DatasetAccumulator:
    """Reduces map partials as they arrive, in the main process.

    Every partial is handed to the operator's `reduce` and then dropped;
    only the coverage ledger (which inputs were mapped, and how) is kept.

    Attributes:
        instances: Dataset instances by instance id.
    """

    def __init__(self, instances: list[ResolvedInstance]):
        self.instances = {
            instance.planned.instance_id: instance for instance in instances
        }
        self._seen: dict[str, set] = {key: set() for key in self.instances}
        self._counts: dict[str, dict] = {
            key: dict.fromkeys(MAP_STATUSES, 0) for key in self.instances
        }
        self._incomplete: dict[str, list] = {key: [] for key in self.instances}

    def reduce(self, partial: dict) -> None:
        """Feeds one map envelope to its operator and updates the ledger.

        Envelopes of unknown or unresolved instances are ignored. A
        `reduce` that raises on a mapped input turns that input into an
        error.
        """
        instance_id = partial.get("instance_id")
        if not isinstance(instance_id, str):
            return
        instance = self.instances.get(instance_id)
        if instance is None or instance.operator is None:
            return
        self._seen[instance_id].add(partial["input_id"])
        map_status = partial["map_status"]
        if map_status in ("completed", "not_applicable"):
            try:
                instance.dataset_operator.reduce(partial)
            except Exception as exc:  # noqa: BLE001
                # A defect in `reduce`: this input was not reduced.
                map_status = "error"
                partial = {
                    **partial,
                    "map_status": "error",
                    "reason_code": "REDUCE_FAILED",
                    "message": f"reduce error: {type(exc).__name__}: {exc}",
                }
        else:
            # Tell the operator which inputs are missing. The ledger already
            # records the missing input, so a failure here changes nothing.
            with contextlib.suppress(Exception):
                instance.dataset_operator.reduce(partial)
        self._counts[instance_id][map_status] += 1
        if map_status in ("skipped", "error"):
            self._incomplete[instance_id].append(
                {
                    key: partial.get(key)
                    for key in (
                        "input_id",
                        "episode_id",
                        "map_status",
                        "reason_code",
                        "message",
                    )
                }
            )

    def coverage(self, instance_id: str, expected_ids: list[str]) -> dict:
        """Returns the map coverage of an instance over the expected inputs.

        Args:
            instance_id: Dataset instance.
            expected_ids: Ids of all inputs of the run.

        Returns:
            The number of expected inputs, the count per map status and the
            inputs that were skipped or failed. An expected input without
            any map result counts as an error.
        """
        counts = dict(self._counts[instance_id])
        incomplete = list(self._incomplete[instance_id])
        for input_id in expected_ids:
            if input_id not in self._seen[instance_id]:
                counts["error"] += 1
                incomplete.append(
                    {
                        "input_id": input_id,
                        "episode_id": None,
                        "map_status": "error",
                        "reason_code": status.MISSING_OPERATOR_RESULT,
                        "message": "this input produced no map result",
                    }
                )
        incomplete.sort(key=lambda entry: entry["input_id"] or "")
        return {
            "expected": len(expected_ids),
            **counts,
            "incomplete_inputs": incomplete,
        }


class DatasetFinalizeHandler(Handler):
    """Produces the dataset-level result of every dataset-scope operator.

    The handler runs once, after all episodes have been mapped. For every
    instance it calls `finalize` and records a single report whose subject
    is the dataset.

    `finalize` is not called when a profile declared the instance
    inapplicable (not applicable, without map coverage), when the instance
    applied to no input (not applicable) or when no input had a suitable
    variant (skipped).

    The framework enforces map coverage on the result: when maps failed for
    technical reasons and the verdict is not ``fail``, the result becomes an
    error; when inputs lack map evidence and the verdict is ``pass``, it
    becomes a warning. A ``fail`` verdict is kept, because the defect was
    found in the evidence that is available.

    The handler does nothing without an accumulator and a registry, and it
    skips instances whose operator could not be resolved unless they are
    declared inapplicable. It never stops the chain.

    Attributes:
        instances: Dataset-scope instances to finalize.
        accumulator: Accumulator that reduced the map partials.
        registry: Registry the results are recorded in.
        stamper: Callback that adds the run-level fields to a report.
    """

    def __init__(
        self,
        instances: list[ResolvedInstance] | tuple = (),
        accumulator: DatasetAccumulator | None = None,
        registry: ResultRegistry | None = None,
        stamper: Stamper | None = None,
        next_handler: Handler | None = None,
    ):
        super().__init__(next_handler)
        self.instances = list(instances)
        self.accumulator = accumulator
        self.registry = registry
        self.stamper = stamper

    def process_guarded(self, ctx: ChainContext) -> None:
        """Finalizes every dataset instance and records its report."""
        if self.accumulator is None or self.registry is None:
            return
        for instance in self.instances:
            instance_id = instance.planned.instance_id
            if instance.planned.inapplicable:
                report = _inapplicable_report(instance.planned)
            elif instance.operator is None:
                continue
            else:
                try:
                    report = self._finalize_one(ctx, instance)
                except Exception as exc:  # noqa: BLE001
                    # Every instance must end up with a result.
                    report = _error_report(
                        status.INVALID_OPERATOR_IMPLEMENTATION,
                        f"{instance_id} finalize pre-step failed: {exc}",
                    )
            _stamp_identity(report, instance)
            report.scope = "dataset"
            if self.stamper is not None:
                report = self.stamper(report, ctx)
            self.registry.record("dataset", ctx.subject_id, instance_id, report)

    def _finalize_one(
        self, ctx: ChainContext, instance: ResolvedInstance
    ) -> reporting.OperatorReport:
        """Returns the dataset report of one instance, with map coverage."""
        instance_id = instance.planned.instance_id
        if self.accumulator is None:
            raise FrameworkError("dataset finalization requires an accumulator")
        coverage = self.accumulator.coverage(
            instance_id, list(ctx.all_input_ids)
        )
        expected = coverage["expected"]
        if expected and coverage["not_applicable"] == expected:
            report = reporting.OperatorReport(
                execution_status="not_applicable",
                reason_code=status.NOT_APPLICABLE,
                summary=f"{instance_id} not applicable to any input",
            )
        elif (
            expected
            and coverage["skipped"] == expected
            and all(
                entry["reason_code"] == status.NO_APPLICABLE_VARIANT
                for entry in coverage["incomplete_inputs"]
            )
        ):
            report = reporting.OperatorReport(
                execution_status="skipped",
                reason_code=status.NO_APPLICABLE_VARIANT,
                summary=(
                    f"{instance_id} has not adapted the inspected data "
                    "view; dataset check not run"
                ),
            )
        else:
            report = self._call_finalize(instance)
            # An advisory quality failure must not hide incomplete maps, so
            # the policies are applied before the coverage rule.
            report = apply_failure_policy(
                missing_policy.missing_evidence_warning(report),
                instance.planned,
            )
            report = self._apply_coverage(instance_id, report, coverage)
        report.details = {**(report.details or {}), "map_coverage": coverage}
        return report

    @staticmethod
    def _call_finalize(instance: ResolvedInstance) -> reporting.OperatorReport:
        """Calls `finalize` and classifies its outcome like `evaluate`."""
        instance_id = instance.planned.instance_id
        started = time.monotonic()
        try:
            report = instance.dataset_operator.finalize()
            report.elapsed_ms = (time.monotonic() - started) * 1000
            return _validated(report, instance_id)
        except status.DescribedError as exc:
            return _described_report(
                exc,
                _described_verdict(exc),
                elapsed=(time.monotonic() - started) * 1000,
            )
        except Exception as exc:  # noqa: BLE001
            return _error_report(
                type(exc).__name__,
                f"{instance_id} finalize error: {exc}",
                error=_exception_error(exc),
            )

    @staticmethod
    def _apply_coverage(
        instance_id: str, report: reporting.OperatorReport, coverage: dict
    ) -> reporting.OperatorReport:
        """Limits a dataset result to what the map coverage supports.

        Args:
            instance_id: Dataset instance.
            report: Result of `finalize` after the policies were applied.
            coverage: Map coverage from `DatasetAccumulator.coverage`.

        Returns:
            The report itself when it is not completed, when it fails, or
            when every input was mapped. An error when maps failed for
            technical reasons. A partial warning when a passing result lacks
            map evidence for some inputs. The original report is kept in
            ``details`` in both cases.
        """
        if report.execution_status != "completed" or report.verdict == "fail":
            return report
        error_count, skipped_count = coverage["error"], coverage["skipped"]
        original = {"original_report": report.to_json_dict()}
        if error_count:
            return _error_report(
                status.DATASET_MAP_INCOMPLETE,
                f"{instance_id}: {error_count}/{coverage['expected']}"
                " input(s) had unfinished map due to technical errors; "
                "cannot conclude over the full set",
                error={
                    "type": status.DATASET_MAP_INCOMPLETE,
                    "kind": "infrastructure",
                    "message": f"{error_count} input(s) had unfinished map",
                },
                details=original,
            )
        if skipped_count and report.verdict == "pass":
            input_ids = [
                entry["input_id"] for entry in coverage["incomplete_inputs"]
            ]
            message = (
                f"{instance_id}: {skipped_count}/{coverage['expected']}"
                " input(s) lack map evidence; partial pass obtained but "
                "full-set pass cannot be claimed"
            )
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="warn",
                disposition="warn",
                verification_status="partial",
                reason_code=status.DATASET_EVIDENCE_INCOMPLETE,
                summary=message,
                failures=[
                    reporting.FailureDescription(
                        summary=message,
                        detail=f"inputs lacking evidence: {input_ids}",
                        reason_code=status.DATASET_EVIDENCE_INCOMPLETE,
                        observed={
                            "skipped_inputs": input_ids,
                            "expected": coverage["expected"],
                        },
                        suggestion="fix missing views/evidence and re-run",
                    )
                ],
                observed=report.observed,
                thresholds=report.thresholds,
                evidence=report.evidence,
                details=original,
            )
        return report


def validate_chain_dependencies(instances: list[ResolvedInstance]) -> None:
    """Checks the ``after`` and ``requires_pass`` references of a chain.

    Raises:
        ChainValidationError: If an instance refers to an unknown instance
            or to an instance of another scope. The message lists every
            problem found.
    """
    errors: list[str] = []
    by_id = {instance.planned.instance_id: instance for instance in instances}
    for instance in instances:
        planned = instance.planned
        refs = (*planned.after, *planned.requires_pass)
        for ref in refs:
            if ref not in by_id:
                errors.append(
                    f"{planned.instance_id}: references missing instance {ref}"
                )
        scope = _scope(instance)
        for ref in refs:
            target = by_id.get(ref)
            if target is not None and _scope(target) != scope:
                errors.append(
                    f"{planned.instance_id}({scope}) depends on "
                    f"{ref}({_scope(target)}): "
                    "cross-scope dependency is illegal"
                )
    if errors:
        raise ChainValidationError("; ".join(errors))


def topo_sort_instances(
    instances: list[ResolvedInstance],
) -> list[ResolvedInstance]:
    """Orders instances so that dependencies run first.

    The order of a plan is not a dependency order. If a dependency were
    listed after its dependent, the dependent would be skipped with
    ``DEPENDENCY_NOT_PASSED`` (``requires_pass``) or would not see the
    earlier result (``after``).

    Args:
        instances: Instances of one stage.

    Returns:
        The instances sorted topologically by ``after`` and
        ``requires_pass``; instances that are ready at the same time keep
        their plan order. Dependencies on instances outside the group are
        ignored, because the stage order already guarantees them. If the
        dependencies contain a cycle, the instances involved keep their
        plan order at the end.
    """
    by_id = {instance.planned.instance_id: instance for instance in instances}
    order = {
        instance.planned.instance_id: position
        for position, instance in enumerate(instances)
    }
    dependents: dict[str, list[str]] = {
        instance.planned.instance_id: [] for instance in instances
    }
    in_degree = dict.fromkeys(dependents, 0)
    for instance in instances:
        planned = instance.planned
        for dependency in set(planned.after) | set(planned.requires_pass):
            if dependency in by_id and dependency != planned.instance_id:
                dependents[dependency].append(planned.instance_id)
                in_degree[planned.instance_id] += 1
    ready = sorted(
        (
            instance_id
            for instance_id in dependents
            if in_degree[instance_id] == 0
        ),
        key=lambda instance_id: order[instance_id],
    )
    ordered: list[ResolvedInstance] = []
    while ready:
        current = ready.pop(0)
        ordered.append(by_id[current])
        for dependent in dependents[current]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                ready.append(dependent)
        ready.sort(key=lambda instance_id: order[instance_id])
    if len(ordered) < len(instances):
        # A cycle remains. Plan validation rejects cycles, so this only
        # keeps the function total.
        done = {instance.planned.instance_id for instance in ordered}
        ordered.extend(
            instance
            for instance in instances
            if instance.planned.instance_id not in done
        )
    return ordered


def _link(handlers: Sequence[Handler]) -> None:
    """Makes every handler pass the context on to its successor."""
    for handler, successor in itertools.pairwise(handlers):
        handler._next = successor


class ChainBuilder:
    """Assembles the handler chains of a run.

    The builder decides the handler order; see the module docstring for the
    resulting chains.
    """

    def build_episode_chain(
        self,
        instances: list[ResolvedInstance],
        conversion_handler: ConversionHandler,
        registry: ResultRegistry,
        stamper: Stamper,
        chain_ctx: ChainContext,
        before_aggregate: Callable[[ChainContext], None] | None = None,
        dataset_sink: Callable[[dict], None] | None = None,
        bind_after_conversion: Callable[
            [list[ResolvedInstance]], list[ResolvedInstance]
        ]
        | None = None,
    ) -> Handler:
        """Builds the chain that is handled once per episode.

        Args:
            instances: All resolved instances of the plan. Episode-scope
                instances become operator handlers; dataset-scope instances
                are mapped at the end of the chain.
            conversion_handler: Handler placed between the ``pre_convert``
                and ``post_convert`` operators.
            registry: Registry the results are recorded in.
            stamper: Callback that adds the run-level fields to a report.
            chain_ctx: Context that provides the plan metadata.
            before_aggregate: Framework hook that runs after the
                ``post_convert`` operators and before the aggregate
                operators.
            dataset_sink: Callback that receives the map envelope of every
                dataset instance for the episode. None disables the map
                step.
            bind_after_conversion: Optional binding of post-convert and
                aggregate instances to the current episode's available data.

        Returns:
            The first handler of the chain.

        Raises:
            ChainValidationError: If a dependency is unknown or crosses
                scopes.
        """
        validate_chain_dependencies(instances)
        episode_instances = [
            instance for instance in instances if _scope(instance) == "episode"
        ]
        pre_convert = [
            instance
            for instance in episode_instances
            if self._stage(instance) == "pre_convert"
        ]

        def operator_handlers(stage: list[ResolvedInstance]) -> list[Handler]:
            # Plan order does not guarantee that dependencies come first.
            return [
                OperatorHandler(chain_ctx, instance, stamper, registry)
                for instance in topo_sort_instances(stage)
            ]

        handlers = operator_handlers(pre_convert)
        handlers.append(conversion_handler)
        remaining = [
            instance
            for instance in episode_instances
            if self._stage(instance) != "pre_convert"
        ]

        def remaining_handlers(bound: list[ResolvedInstance]) -> list[Handler]:
            tail = operator_handlers(
                [inst for inst in bound if not self._aggregates(inst)]
            )
            if chain_ctx.episode is not None:
                # A shared measurement can run on first use without
                # reordering its consumers or bypassing their gates.
                chain_ctx.episode._post_convert_operators = tuple(
                    handler.instance.operator
                    for handler in tail
                    if isinstance(handler, OperatorHandler)
                    and handler.instance.operator is not None
                    and not handler.instance.planned.inapplicable
                    and not handler.instance.planned.requires_pass
                    and handler._selected(chain_ctx)
                )
            if before_aggregate is not None:
                tail.append(HookHandler(before_aggregate))
            tail.extend(
                operator_handlers(
                    [inst for inst in bound if self._aggregates(inst)]
                )
            )
            return tail

        if bind_after_conversion is None:
            handlers.extend(remaining_handlers(remaining))
        else:

            def run_bound(ctx: ChainContext) -> None:
                for handler in remaining_handlers(
                    bind_after_conversion(remaining)
                ):
                    handler.handle(ctx)

            handlers.append(HookHandler(run_bound))
        handlers.append(
            DatasetMapHandler(
                chain_ctx, dataset_instances(instances), registry, dataset_sink
            )
        )
        _link(handlers)
        return handlers[0]

    def build_dataset_chain(
        self,
        instances: list[ResolvedInstance],
        accumulator: DatasetAccumulator,
        registry: ResultRegistry,
        stamper: Stamper,
    ) -> Handler:
        """Builds the chain that is handled once after all episodes.

        It consists of the finalize step of the dataset-scope instances.
        Episodes whose results were reused are mapped again before this
        chain runs.
        """
        return DatasetFinalizeHandler(
            dataset_instances(instances), accumulator, registry, stamper
        )

    def build_run_chain(
        self,
        instances: list[ResolvedInstance],
        registry: ResultRegistry,
        stamper: Stamper,
        chain_ctx: ChainContext,
    ) -> Handler:
        """Builds the chain of run-scope operators, in dependency order.

        Returns:
            The first handler of the chain. A plan without run-scope
            operators yields a handler that does nothing.
        """
        run_instances = [
            instance for instance in instances if _scope(instance) == "run"
        ]
        handlers = [
            OperatorHandler(chain_ctx, instance, stamper, registry)
            for instance in topo_sort_instances(run_instances)
        ]
        _link(handlers)
        return handlers[0] if handlers else DatasetFinalizeHandler()

    @staticmethod
    def _stage(instance: ResolvedInstance) -> str:
        """Returns the stage; unresolved instances count as post_convert."""
        return instance.info.stage if instance.info else "post_convert"

    @staticmethod
    def _aggregates(instance: ResolvedInstance) -> bool:
        """Returns whether the instance runs with the aggregate operators.

        The ``aggregate`` stage is sufficient. The ``aggregates`` flag is an
        older way to declare the same thing and is still honoured.
        """
        if not instance.info:
            return False
        return bool(
            instance.info.aggregates or instance.info.stage == "aggregate"
        )
