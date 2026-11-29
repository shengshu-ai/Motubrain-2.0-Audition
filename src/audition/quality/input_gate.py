# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Input availability policy shared by episode and dataset execution.

The caller evaluates applicability first. Evidence that is absent, unbound or
unsupported produces a warning that does not claim verification. Unreadable
inputs remain errors, and measured defects keep their verdicts.
"""

from collections.abc import Collection, Iterable
import dataclasses

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status


def access_report(
    descriptors: Iterable[dataview.DataDescriptor],
) -> reporting.OperatorReport | None:
    """Builds the report for inputs that are not available.

    Args:
        descriptors: Descriptors of every input an operator declared.

    Returns:
        None when every input is present. An error report when at least one
        input is unreadable. Otherwise a warning that records the unavailable
        inputs and states that no verification was performed.
    """
    unavailable = [
        descriptor
        for descriptor in descriptors
        if descriptor.availability != "present"
    ]
    if not unavailable:
        return None
    evidence = {
        "inputs": [dataclasses.asdict(descriptor) for descriptor in unavailable]
    }
    if any(
        descriptor.availability == "unreadable" for descriptor in unavailable
    ):
        message = "failed to read inputs; quality check not completed"
        return reporting.OperatorReport(
            execution_status="error",
            reason_code=status.DEPENDENCY_UNSATISFIED,
            summary=message,
            evidence=evidence,
            error={
                "type": "DataAccessError",
                "kind": "infrastructure",
                "message": message,
            },
        )
    names = ", ".join(
        f"{descriptor.ref.kind}:{descriptor.ref.name}"
        f" ({descriptor.availability})"
        for descriptor in unavailable
    )
    message = (
        f"required input evidence unavailable: {names}; verification not "
        "performed"
    )
    evidence["verification_performed"] = False
    evidence["acceptance_status"] = "incomplete"
    reason_code = (
        status.MISSING_REQUIRED_ASSET
        if any(
            descriptor.availability == "missing" for descriptor in unavailable
        )
        and any(descriptor.ref.kind != "timeline" for descriptor in unavailable)
        else status.EVIDENCE_INSUFFICIENT
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="warn",
        reason_code=reason_code,
        summary=message,
        evidence=evidence,
        failures=[
            reporting.FailureDescription(
                summary=message,
                detail=message,
                reason_code=reason_code,
                observed={
                    "unavailable_inputs": [
                        descriptor.ref.name for descriptor in unavailable
                    ]
                },
                evidence=evidence,
                suggestion=(
                    "supply the objects or fix the binding/adapter and "
                    "re-check; this warning does not prove acceptable "
                    "quality"
                ),
            )
        ],
    )


def exception_report(
    exc: dataview.DataAccessError,
) -> reporting.OperatorReport | None:
    """Converts a data access error raised by an operator into a report."""
    return access_report(
        [dataview.DataDescriptor(exc.ref, exc.availability, reason=str(exc))]
    )


def check_inputs(
    view: dataview.DataView | None,
    requirements: protocols.AssetRequirements,
) -> reporting.OperatorReport | None:
    """Checks that the inputs an operator declared are available.

    Args:
        view: Data view the operator will read, or None when no view could be
            opened.
        requirements: Inputs declared by the operator instance.

    Returns:
        None when the operator can run, otherwise the report to record instead
        of running it (see `access_report`).
    """
    if view is None and (
        requirements.objects
        or requirements.modalities
        or requirements.timelines
    ):
        return access_report(
            [
                dataview.DataDescriptor(
                    dataview.DataRef("metadata", "data_view"),
                    "unreadable",
                    reason="Data view is unavailable",
                )
            ]
        )
    descriptors = []
    for ref in requirements.objects:
        try:
            refs = view.list_data(ref.kind) if ref.name == "*" else (ref,)
            if not refs:
                descriptors.append(
                    dataview.DataDescriptor(
                        ref, "missing", reason="Required collection is empty"
                    )
                )
            descriptors.extend(view.describe_data(item) for item in refs)
        except dataview.DataAccessError as exc:
            descriptors.append(
                dataview.DataDescriptor(
                    exc.ref, exc.availability, reason=str(exc)
                )
            )
    # Requirements declared by modality or timeline name follow the same
    # rule: missing required evidence is reported, not treated as "not
    # applicable".
    if requirements.modalities:
        provided = getattr(view, "provided_modalities", None)
        for name in requirements.modalities:
            descriptors.append(
                dataview.DataDescriptor(
                    dataview.DataRef("metadata", "modality:" + name),
                    _availability(name, provided),
                )
            )
    if requirements.timelines and not requirements.objects:
        list_timelines = getattr(view, "list_timelines", None)
        timelines = list_timelines() if callable(list_timelines) else None
        for name in requirements.timelines:
            descriptors.append(
                dataview.DataDescriptor(
                    dataview.DataRef("timeline", name),
                    _availability(name, timelines),
                )
            )
    return access_report(descriptors)


def _availability(name: str, inventory: Collection[str] | None) -> str:
    """Returns the availability of a name given an optional inventory.

    A view that cannot report an inventory does not support the requirement.
    """
    if inventory is None:
        return "unsupported"
    return "present" if name in inventory else "missing"
