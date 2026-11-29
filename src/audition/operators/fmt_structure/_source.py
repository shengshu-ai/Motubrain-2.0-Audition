# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared adapter that turns a source view into a source inventory.

The source checks of this package run before conversion and read a duck-typed
source view. This module normalises such a view into a `SourceIndex`: the
sources it contains and the roles bound to them. Views are tried in order:

1.  MCAP-like views expose `channel_table`. The sources are the topics of the
    channel table and the roles come from `effective_params["topics"]`.
2.  Generic views expose `list_sources()` and, optionally, `source_roles()`,
    and report sources and roles themselves.
3.  Any other input yields no index. The operator then reports
    `not_applicable`, because an unsupported input shape is not a data
    defect.

Every step is read-only and cheap; no message is decoded.
"""

import dataclasses
from typing import Any

from audition import protocols
from audition import reporting
from audition import status

SOURCE_FORMATS = ("mcap",)


def not_applicable(summary: str, **evidence: Any) -> reporting.OperatorReport:
    """Builds a report for an input the check does not apply to.

    Args:
        summary: User-facing explanation.
        **evidence: Optional evidence entries attached to the report.

    Returns:
        A report with execution status `not_applicable`.
    """
    return reporting.OperatorReport.make(
        execution_status="not_applicable",
        reason_code=status.NOT_APPLICABLE,
        summary=summary,
        evidence=evidence or None,
    )


def normalize_role(spec: Any) -> dict[str, str]:
    """Converts a role declaration into a mapping from target to topic.

    Args:
        spec: A topic name, a sequence of topic names, or a mapping from
            target (camera or body part name) to topic name.

    Returns:
        The topics keyed by target. A sequence is keyed by position and a
        single name by the empty string. Entries whose topic is not a string
        are dropped, and any other declaration yields an empty mapping.
    """
    if isinstance(spec, dict):
        return {
            str(target): topic
            for target, topic in spec.items()
            if isinstance(topic, str)
        }
    if isinstance(spec, (list, tuple)):
        return {
            str(position): topic
            for position, topic in enumerate(spec)
            if isinstance(topic, str)
        }
    if isinstance(spec, str):
        return {"": spec}
    return {}


@dataclasses.dataclass
class SourceIndex:
    """Normalised inventory of the sources of one episode.

    Attributes:
        sources: Source name mapped to its properties, such as
            `message_count` and `schema_name`.
        roles: Role name mapped to its target-to-source bindings, or None
            when the role declaration is unavailable.
        view: The source view the index was built from.
    """

    sources: dict[str, dict] = dataclasses.field(default_factory=dict)
    roles: dict[str, dict[str, str]] | None = None
    view: Any = None


def mcap_like(view: Any) -> bool:
    """Returns whether the view exposes an MCAP-style channel table."""
    return view is not None and hasattr(view, "channel_table")


def source_index(ctx: protocols.EvaluationContext) -> SourceIndex | None:
    """Builds the source index of the episode under evaluation.

    Args:
        ctx: Evaluation context holding the source view.

    Returns:
        The index, or None when there is no source view or the view exposes
        neither a channel table nor `list_sources()`.

    Raises:
        status.EvidenceInsufficientError: If the channel table of an
            MCAP-like view cannot be read quickly.
    """
    view = ctx.source_view
    if mcap_like(view):
        return _index_mcap_view(view)
    if view is not None and hasattr(view, "list_sources"):
        return _index_generic_view(view)
    return None


def _index_mcap_view(view: Any) -> SourceIndex:
    """Indexes a view by its channel table and declared topic roles."""
    try:
        table = dict(view.channel_table)
    except status.DependencyMissingError:
        raise
    except status.InfrastructureError as exc:
        # A valid container whose channel table cannot be read quickly, for
        # example one without a summary section, lacks evidence; the data
        # itself is not shown to be defective.
        raise status.EvidenceInsufficientError(
            f"source view cannot quickly read the channel table: {exc}",
            observed={"uri": getattr(view, "uri", None)},
            suggestion="rebuild the summary section with mcap recover / "
            "mcap info, then re-check",
        ) from exc
    roles: dict[str, dict[str, str]] | None
    try:
        topics = (view.effective_params or {}).get("topics") or {}
        roles = {role: normalize_role(spec) for role, spec in topics.items()}
    except status.DependencyMissingError:
        raise
    except status.InfrastructureError:
        # The layout preset is not recognised, so no roles are declared.
        roles = None
    return SourceIndex(sources=table, roles=roles, view=view)


def _index_generic_view(view: Any) -> SourceIndex:
    """Indexes a view that reports its own sources and roles."""
    sources = dict(view.list_sources() or {})
    list_roles = getattr(view, "source_roles", None)
    roles = (
        {
            role: normalize_role(spec)
            for role, spec in (list_roles() or {}).items()
        }
        if callable(list_roles)
        else None
    )
    return SourceIndex(sources=sources, roles=roles, view=view)
