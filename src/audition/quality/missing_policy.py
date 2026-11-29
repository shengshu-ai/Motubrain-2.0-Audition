# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Policy that turns missing-evidence failures into warnings.

A check that could not run because a required object is absent has measured
nothing. Its result is reported as a warning that performed no verification;
it is never proof that the data are valid or usable, and it is not a measured
defect either.
"""

import copy
import dataclasses

from audition import dataview
from audition import reporting
from audition import status

# Only unambiguous absence reasons belong here. A reason that mixes structural
# defects with absence must be split by the operator before it reaches this
# policy.
MISSING_CODES = frozenset(
    {
        "MISSING_REQUIRED_ASSET",
        "FMT_SOURCE_MISSING_REQUIRED",
        "FMT_TIMESTAMP_INPUT_MISSING",
        "EXT_STREAM_REQUIRED_MISSING",
        "EXT_TASK_TEXT_RAW_FIELD_MISSING",
        "EXT_TASK_TEXT_MAPPED_FIELD_MISSING",
        "EXT_META_FIELD_MISSING",
        "EXT_ASSET_MISSING",
    }
)


def classify_missing_exception(exc: status.DescribedError) -> None:
    """Reclassifies a missing-asset error that was caused by a failed read.

    Operators sometimes wrap a failed read in an error that carries a
    missing-asset reason code. When the underlying cause is not an absent
    object, the reason code is replaced in place with ``DATA_DEFECT`` so that
    the failure is not downgraded to a missing-evidence warning.

    Args:
        exc: Error raised by an operator. Errors without a missing-asset
            reason code or without a cause are left unchanged.
    """
    if exc.reason_code not in MISSING_CODES or exc.__cause__ is None:
        return
    cause = exc.__cause__
    absent = (
        isinstance(cause, (FileNotFoundError, KeyError))
        or isinstance(cause, dataview.DataAccessError)
        and cause.availability == "missing"
    )
    if not absent:
        exc.reason_code = status.DATA_DEFECT


def missing_evidence_warning(
    report: reporting.OperatorReport,
) -> reporting.OperatorReport:
    """Downgrades a result that only reports missing evidence to a warning.

    Args:
        report: Result of one operator instance.

    Returns:
        The report itself when it is not a completed fail / warn whose reason
        codes are all missing-asset codes. Otherwise a copy with verdict and
        disposition ``warn``, evidence marked as unverified, and every mask
        demoted to audit evidence.
    """
    if (
        report.execution_status != "completed"
        or report.verdict not in ("fail", "warn")
        or report.reason_code not in MISSING_CODES
        or any(
            failure.reason_code not in MISSING_CODES
            for failure in report.failures
        )
    ):
        return report
    result = copy.copy(report)
    result.verdict = result.disposition = "warn"
    result.evidence = {
        **(report.evidence or {}),
        "verification_performed": False,
        "acceptance_status": "incomplete",
    }
    # Absence is not a measured invalid interval. Masks attached to such a
    # result are kept as audit evidence only, so that neither the gate nor
    # window filtering can consume them.
    result.masks = [
        dataclasses.replace(mask, usage="audit", participates_in_gate=False)
        for mask in report.masks
    ]
    return result
