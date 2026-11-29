# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Status constants, reason codes and exceptions of the framework.

A result is described by three independent fields: an execution status, a
verdict and a disposition. This module defines the values each field may
take, the stable machine-readable reason codes shared by reports and
exceptions, and the exception hierarchy raised by operators, converters and
the framework itself.

The module has no heavy dependencies (no torch, no yaml), so the registry and
the protocol layer can import it safely.
"""

from typing import Any

EXECUTION_STATUSES = ("completed", "error", "skipped", "not_applicable")
VERDICTS = ("pass", "fail", "warn")
DISPOSITIONS = ("accept", "quarantine", "rework", "warn", "pending")
OVERALL_STATUSES = ("pass", "fail", "warn", "incomplete", "not_evaluated")
RUN_STATUSES = ("completed", "aborted")
# Kinds of data an operator can apply to: `robot` is a real robot body
# (joints, gripper, torque), `ego` is first-person human hands and `umi` is a
# hand-held gripper.
DATA_KINDS = ("robot", "ego", "umi")
# Quality-check stages: `format` checks the source format (for example MCAP
# or LeRobot) and `filter` checks the converted MBDF episode.
QC_STAGES = ("format", "filter")

# Reason codes. Reports and exceptions share this table; register a new code
# here before using it.
DATA_DEFECT = "DATA_DEFECT"
EVIDENCE_INSUFFICIENT = "EVIDENCE_INSUFFICIENT"
MISSING_REQUIRED_ASSET = "MISSING_REQUIRED_ASSET"
FOCAL_NON_POSITIVE = "FOCAL_NON_POSITIVE"
NON_FINITE_INTRINSIC = "NON_FINITE_INTRINSIC"
CONVERSION_FAILED = "CONVERSION_FAILED"
CONVERTER_NOT_INSTALLED = "CONVERTER_NOT_INSTALLED"
CONVERTER_AMBIGUOUS = "CONVERTER_AMBIGUOUS"
CONVERTER_FORMAT_MISMATCH = "CONVERTER_FORMAT_MISMATCH"
CONVERTER_PARAMS_INVALID = "CONVERTER_PARAMS_INVALID"
FORMAT_UNDETECTED = "FORMAT_UNDETECTED"
FORMAT_DECLARATION_CONFLICT = "FORMAT_DECLARATION_CONFLICT"
DEPENDENCY_NOT_PASSED = "DEPENDENCY_NOT_PASSED"
DEPENDENCY_UNSATISFIED = "DEPENDENCY_UNSATISFIED"
NOT_SELECTED_FOR_SAMPLING = "NOT_SELECTED_FOR_SAMPLING"
NOT_APPLICABLE = "NOT_APPLICABLE"
FILTER_MODE_SOURCE_CHECK = "FILTER_MODE_SOURCE_CHECK"
# A source-format check of the format stage met another format, including the
# MBDF input of the filter stage, so the check is not applicable.
FORMAT_STAGE_ONLY = "FORMAT_STAGE_ONLY"
# In format mode, filter-stage checks are left to a separate run on the
# converted output (mode="filter").
FILTER_STAGE_DEFERRED = "FILTER_STAGE_DEFERRED"
# The MBDF episode of the filter stage does not keep native per-frame
# timestamps, because time alignment was completed in the format stage, so
# checks that depend on the native timeline are not applicable.
NATIVE_TIMELINE_UNAVAILABLE = "NATIVE_TIMELINE_UNAVAILABLE"
NO_APPLICABLE_VARIANT = "NO_APPLICABLE_VARIANT"
OPERATOR_NOT_INSTALLED = "OPERATOR_NOT_INSTALLED"
MISSING_OPERATOR_RESULT = "MISSING_OPERATOR_RESULT"
INVALID_OPERATOR_REPORT = "INVALID_OPERATOR_REPORT"
INVALID_OPERATOR_IMPLEMENTATION = "INVALID_OPERATOR_IMPLEMENTATION"
UNSUPPORTED_SCHEMA = "UNSUPPORTED_SCHEMA"
PREFLIGHT_FAILED = "PREFLIGHT_FAILED"
AUTO_PROFILE_FAILED = "AUTO_PROFILE_FAILED"
RUN_ABORTED = "RUN_ABORTED"
ENUMERATION_INCOMPLETE = "ENUMERATION_INCOMPLETE"
SCAFFOLD_PLACEHOLDER = "SCAFFOLD_PLACEHOLDER"
PRE_CONVERT_DEFECT_BLOCKED = "PRE_CONVERT_DEFECT_BLOCKED"
# Container-level corruption: bad magic number, truncation or a record that
# runs out of bounds.
CONTAINER_CORRUPTED = "CONTAINER_CORRUPTED"
# A required map step did not finish because of a technical failure; the
# dataset result is an error.
DATASET_MAP_INCOMPLETE = "DATASET_MAP_INCOMPLETE"
# Some inputs have no map evidence; the dataset result is a warning.
DATASET_EVIDENCE_INCOMPLETE = "DATASET_EVIDENCE_INCOMPLETE"


class AuditionError(Exception):
    """Base class of every exception raised by the framework."""


class DescribedError(AuditionError):
    """Exception that carries the parts of a failure description.

    A direct subclass represents a defect by default. Subclass
    `EvidenceInsufficientError` to report an unverified warning.

    Attributes:
        message: Human-readable statement of what was found. It becomes the
            report summary.
        reason_code: Stable machine-readable code from this module.
        observed: Measured values that support the finding, or None.
        thresholds: Thresholds the measured values were compared with, or
            None.
        evidence: Where the finding was observed, such as channels, time
            intervals or frame indices, or None.
        impact: Quantified impact, such as the number or ratio of affected
            frames, or None.
        suggestion: Recommended handling or review action.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        observed: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        evidence: dict[str, Any] | None = None,
        impact: dict[str, Any] | None = None,
        suggestion: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.reason_code = reason_code
        self.observed = observed
        self.thresholds = thresholds
        self.evidence = evidence
        self.impact = impact
        self.suggestion = suggestion


# Compatibility alias for plugins written before the base was public.
_DescribedError = DescribedError


class DataDefectError(DescribedError):
    """A confirmed data defect.

    Raised when a required asset is missing, corrupt or cannot be decoded.
    The framework records the instance as completed with a failing verdict.
    The reason code defaults to `DATA_DEFECT`; the remaining keyword
    arguments are those of the base class.
    """

    def __init__(
        self, message: str, *, reason_code: str = DATA_DEFECT, **kwargs: Any
    ) -> None:
        super().__init__(message, reason_code=reason_code, **kwargs)


class EvidenceInsufficientError(DescribedError):
    """The evidence does not support a pass or fail conclusion.

    Raised for insufficient evidence, candidate anomalies and cases that need
    a human decision. The framework records the instance as completed with a
    warning; a warning is not a failure. The reason code defaults to
    `EVIDENCE_INSUFFICIENT`; the remaining keyword arguments are those of the
    base class.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = EVIDENCE_INSUFFICIENT,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, reason_code=reason_code, **kwargs)


class InfrastructureError(AuditionError):
    """An execution failure that says nothing about the data.

    Examples are a missing decoder, a permission or network problem and a
    failing tool. The framework records the instance as an error.
    """


class DependencyMissingError(InfrastructureError):
    """An optional runtime dependency is not installed.

    An example is `av` from the `[video]` extra. Operators must not swallow
    this exception as a missing asset or convert it into a data defect; they
    let it propagate so that the framework records an error.
    """


class PlanResolutionError(AuditionError):
    """The plan, the input format or the converter could not be resolved.

    Attributes:
        message: Human-readable reason for the failure.
        report: Partial run report that can still be delivered to the caller,
            or None when no report was produced.
    """

    def __init__(self, message: str, report: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.report = report


class RegistryError(AuditionError):
    """A registration conflict or an entry point naming an invalid class.

    Conflicts are duplicate entry names, duplicate pairs of `operator_id` and
    variant, and duplicate `converter_id` values.
    """


__all__ = [
    "AUTO_PROFILE_FAILED",
    "CONTAINER_CORRUPTED",
    "CONVERSION_FAILED",
    "CONVERTER_AMBIGUOUS",
    "CONVERTER_FORMAT_MISMATCH",
    "CONVERTER_NOT_INSTALLED",
    "CONVERTER_PARAMS_INVALID",
    "DATASET_EVIDENCE_INCOMPLETE",
    "DATASET_MAP_INCOMPLETE",
    "DATA_DEFECT",
    "DATA_KINDS",
    "DEPENDENCY_NOT_PASSED",
    "DEPENDENCY_UNSATISFIED",
    "DISPOSITIONS",
    "ENUMERATION_INCOMPLETE",
    "EVIDENCE_INSUFFICIENT",
    "EXECUTION_STATUSES",
    "FILTER_MODE_SOURCE_CHECK",
    "FILTER_STAGE_DEFERRED",
    "FOCAL_NON_POSITIVE",
    "FORMAT_DECLARATION_CONFLICT",
    "FORMAT_STAGE_ONLY",
    "FORMAT_UNDETECTED",
    "INVALID_OPERATOR_IMPLEMENTATION",
    "INVALID_OPERATOR_REPORT",
    "MISSING_OPERATOR_RESULT",
    "MISSING_REQUIRED_ASSET",
    "NATIVE_TIMELINE_UNAVAILABLE",
    "NON_FINITE_INTRINSIC",
    "NOT_APPLICABLE",
    "NOT_SELECTED_FOR_SAMPLING",
    "NO_APPLICABLE_VARIANT",
    "OPERATOR_NOT_INSTALLED",
    "OVERALL_STATUSES",
    "PREFLIGHT_FAILED",
    "PRE_CONVERT_DEFECT_BLOCKED",
    "QC_STAGES",
    "RUN_ABORTED",
    "RUN_STATUSES",
    "SCAFFOLD_PLACEHOLDER",
    "UNSUPPORTED_SCHEMA",
    "VERDICTS",
    "AuditionError",
    "DataDefectError",
    "DescribedError",
    "DependencyMissingError",
    "EvidenceInsufficientError",
    "InfrastructureError",
    "PlanResolutionError",
    "RegistryError",
]
