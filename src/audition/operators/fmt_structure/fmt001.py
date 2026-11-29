# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-001: required sources are matched by the episode source.

A source check that runs before conversion. The plan names the sources an
episode must contain, and each one must resolve to channels that exist in the
source view and carry at least one message.

For MCAP input a required source is either a role name, which is a key of
`effective_params["topics"]` such as `video` or `keypoints`, or a full topic
name. Every topic bound to a role must be in the channel table with a
message count above zero.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_structure import _source
from audition.operators.fmt_structure import reasons


class MetadataSourceMatchCheck(protocols.Operator):
    """Checks that every required source is present and not empty.

    The verdict is decided as follows:

    *   pass: every required source is matched.
    *   fail: a required source exists but holds no message (reason
        `DATA_DEFECT`), or an undeclared source exists while
        `allow_extra_sources` is false (reason `FMT_SOURCE_UNEXPECTED`).
    *   missing: a required source matches no channel. The reason code
        `FMT_SOURCE_MISSING_REQUIRED` is downgraded by the framework to an
        unverified warning.
    *   warn: a role name cannot be resolved because the source layout is not
        recognised.
    *   not applicable: the episode has no usable source view.

    Plan parameters (see `params_spec`):
        required_sources: Role names or full topic names that must be
            matched. Required, at least one entry.
        allow_extra_sources: Whether sources that no required entry matches
            are tolerated. Defaults to true.
    """

    operator_id = "FMT-001"
    variant_id = "source"
    version = "0.1.0"
    supported_formats = _source.SOURCE_FORMATS
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "required_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "required sources: mcap role name/topic",
                },
                "allow_extra_sources": {
                    "type": "boolean",
                    "default": True,
                    "description": "when False, undeclared sources fail",
                },
            },
            "required": ["required_sources"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that only the source view is read."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="mcap source view channel table",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Matches the required sources against the source inventory.

        Args:
            ctx: Evaluation context holding the source view.

        Returns:
            A passing report when every required source is matched, or a
            `not_applicable` report when there is no usable source view.

        Raises:
            status.DataDefectError: If a required source is empty or missing,
                or a forbidden extra source exists.
            status.EvidenceInsufficientError: If a role name cannot be
                resolved to channels.
        """
        required = list(self.params.get("required_sources") or [])
        allow_extra = bool(self.params.get("allow_extra_sources", True))
        index = _source.source_index(ctx)
        if index is None:
            return _source.not_applicable(
                "no source view; cannot check source matching"
            )
        missing, matched = _match_required(index, required)
        available = set(index.sources)
        extra = sorted(available - matched)
        empty = [entry for entry in missing if entry.get("empty")]
        if empty or (extra and not allow_extra):
            raise status.DataDefectError(
                "present source is empty or a disallowed extra source exists",
                reason_code=(
                    status.DATA_DEFECT
                    if empty
                    else reasons.FMT_SOURCE_UNEXPECTED
                ),
                observed={"empty": empty, "extra": extra, "missing": missing},
                suggestion="fix the count or provenance contract of present "
                "sources; missing-source warnings must not mask other "
                "defects",
            )
        if missing:
            raise status.DataDefectError(
                f"required sources not matched: "
                f"{[entry['source'] for entry in missing]}",
                reason_code=reasons.FMT_SOURCE_MISSING_REQUIRED,
                observed={
                    "missing": missing,
                    "available": sorted(available)[:50],
                },
                thresholds={"required_sources": required},
                impact={"episode_blocked": True},
                suggestion="check source declarations in the capture/export "
                "config against actual files/channels; add what is "
                "missing and resubmit",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"all {len(required)} required sources matched",
            observed={"matched": sorted(matched), "extra_count": len(extra)},
            thresholds={
                "required_sources": required,
                "allow_extra_sources": allow_extra,
            },
        )


def _match_required(
    index: _source.SourceIndex, required: list[str]
) -> tuple[list[dict[str, Any]], set[str]]:
    """Resolves each required source to the sources that satisfy it.

    Args:
        index: Source inventory of the episode.
        required: Role names or source names from the plan.

    Returns:
        A pair `(missing, matched)`. `missing` holds one diagnostic entry per
        required source that is absent or empty; `matched` holds the names of
        the non-empty sources that satisfy a requirement.

    Raises:
        status.EvidenceInsufficientError: If a name that is not a full topic
            cannot be resolved because no role declaration is available.
    """
    table = index.sources
    roles = index.roles or {}
    # A source without a message count is assumed to hold data.
    present = {
        name
        for name, properties in table.items()
        if (properties or {}).get("message_count", 1) not in (0, None)
    }
    missing: list[dict[str, Any]] = []
    matched: set[str] = set()
    for source in required:
        if source in roles:
            topics = sorted(set(roles[source].values()))
            entry = _missing_role(source, topics, table, present)
            if entry is not None:
                missing.append(entry)
            matched.update(topic for topic in topics if topic in present)
        elif source in present:
            matched.add(source)
        elif index.roles is None and not source.startswith("/"):
            raise status.EvidenceInsufficientError(
                f"source layout preset unrecognized; cannot resolve role "
                f"{source!r} to a concrete channel",
                observed={"source": source, "topics": sorted(table)[:50]},
                suggestion=(
                    "specify the converter preset explicitly, "
                    "or use full topic names in required_sources"
                ),
            )
        else:
            missing.append(_missing_topic(source, table))
    return missing, matched


def _missing_role(
    role: str,
    topics: list[str],
    table: dict[str, dict],
    present: set[str],
) -> dict[str, Any] | None:
    """Describes a role whose topics are not all present.

    Args:
        role: Role name from the plan.
        topics: Topics bound to the role.
        table: Source name mapped to its properties.
        present: Names of the sources that hold data.

    Returns:
        A diagnostic entry, or None when every topic of the role is present.
        The `empty` list names the topics that exist without any message.
    """
    if not topics:
        return {
            "source": role,
            "kind": "role",
            "unmatched": [],
            "note": "role declaration is empty",
        }
    unmatched = [topic for topic in topics if topic not in present]
    if not unmatched:
        return None
    return {
        "source": role,
        "kind": "role",
        "unmatched": unmatched,
        "empty": [topic for topic in unmatched if topic in table],
    }


def _missing_topic(source: str, table: dict[str, dict]) -> dict[str, Any]:
    """Describes a required source that is absent or holds no message."""
    return {
        "source": source,
        "kind": "topic" if source.startswith("/") else "role_or_topic",
        "unmatched": [source],
        "message_count": (table.get(source) or {}).get("message_count"),
        "empty": source in table,
    }
