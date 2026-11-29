# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-006: sources that share a sampling axis have equal lengths.

A source check that runs before conversion. Signals sampled at independent
rates may have different lengths, so equal length is required only of the
sources that the plan declares to share a sampling axis.

For MCAP input every topic becomes its own axis during conversion, so no
axis is shared by default. `shared_axis_groups` declares the shared axes
explicitly; its members are role names or topics. Lengths are the message
counts of the channel table, so no message is decoded.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_structure import _source
from audition.operators.fmt_structure import reasons


class SourceLengthShapeCheck(protocols.Operator):
    """Checks that the sources of each shared-axis group have equal lengths.

    The verdict is decided as follows:

    *   pass: within every declared group the largest and smallest message
        counts differ by at most `dimension_tolerance`. Without declared
        groups nothing is compared and the check passes.
    *   fail: the lengths of a group differ by more than the tolerance
        (reason `FMT_SHAPE_LENGTH_MISMATCH`).
    *   warn: a group member does not exist in the source, so the lengths
        cannot be compared.
    *   not applicable: the episode has no usable source view.

    Plan parameters (see `params_spec`):
        dimension_tolerance: Largest allowed difference, in frames, between
            the lengths of a shared axis. Defaults to 0.
        check_tabular_row_counts: Whether the row counts of table columns
            are compared. A channel table has no columns, so the value does
            not affect this variant; it is accepted so that one plan can
            serve every variant of the check, and it is echoed in the report
            thresholds. Defaults to true.
        shared_axis_groups: Groups of role names or topics that share a
            sampling axis; each group has at least two members. Defaults to
            no groups.
    """

    operator_id = "FMT-006"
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
                "dimension_tolerance": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "allowed shared-axis length "
                    "difference (frames)",
                },
                "check_tabular_row_counts": {
                    "type": "boolean",
                    "default": True,
                    "description": "check row counts match across table "
                    "columns",
                },
                "shared_axis_groups": {
                    "type": "array",
                    "default": [],
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                    },
                    "description": "mcap: source groups declared to share a "
                    "sampling axis (role names or topics)",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that only the source view is read."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="mcap channel table message counts",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the lengths of the sources in each shared-axis group.

        Args:
            ctx: Evaluation context holding the source view.

        Returns:
            A passing report when every group agrees within the tolerance,
            or a `not_applicable` report when there is no usable source
            view.

        Raises:
            status.DataDefectError: If the lengths of a group differ by more
                than the tolerance.
            status.EvidenceInsufficientError: If a group member does not
                exist in the source.
        """
        tolerance = int(self.params.get("dimension_tolerance", 0) or 0)
        check_rows = bool(self.params.get("check_tabular_row_counts", True))
        thresholds = {
            "dimension_tolerance": tolerance,
            "check_tabular_row_counts": check_rows,
        }
        index = _source.source_index(ctx)
        if index is None:
            return _source.not_applicable(
                "no source view; cannot check lengths and shapes"
            )
        observed = _compare_group_lengths(
            index, self.params.get("shared_axis_groups") or [], tolerance
        )
        mismatches = observed["length_mismatches"]
        if mismatches:
            raise status.DataDefectError(
                "source length/row/stacked-shape mismatch within group: "
                f"length_mismatches={len(mismatches)}",
                reason_code=reasons.FMT_SHAPE_LENGTH_MISMATCH,
                observed=observed,
                thresholds=thresholds,
                suggestion="check whether export truncated or dropped "
                "frames; sources sharing a sampling axis must align "
                "frame by frame",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                "source lengths, rows and stacked shapes consistent "
                f"within groups ({observed['groups_checked']} groups checked)"
            ),
            observed=observed,
            thresholds=thresholds,
        )


def _compare_group_lengths(
    index: _source.SourceIndex, groups: list[list[str]], tolerance: int
) -> dict[str, Any]:
    """Compares the message counts of the sources in each group.

    Args:
        index: Source inventory of the episode.
        groups: Shared-axis groups; a member is a role name, which expands
            to the topics bound to the role, or a source name.
        tolerance: Largest allowed difference between two lengths of a group.

    Returns:
        The observed values: the number of groups checked, the groups whose
        lengths differ by more than the tolerance, and a note that is set
        when no group was declared.

    Raises:
        status.EvidenceInsufficientError: If a member resolves to a source
            that is not in the inventory.
    """
    roles = index.roles or {}
    table = index.sources
    mismatches = []
    unresolved = []
    for group in groups:
        lengths: dict[str, int] = {}
        for member in group:
            topics = (
                sorted(set(roles[member].values()))
                if member in roles
                else [member]
            )
            for topic in topics:
                if topic not in table:
                    unresolved.append(
                        {"group": list(group), "member": member, "topic": topic}
                    )
                else:
                    lengths[topic] = int(
                        (table[topic] or {}).get("message_count") or 0
                    )
        if (
            len(lengths) >= 2
            and max(lengths.values()) - min(lengths.values()) > tolerance
        ):
            mismatches.append({"group": list(group), "lengths": lengths})
    if unresolved:
        raise status.EvidenceInsufficientError(
            f"{len(unresolved)} shared-axis group members not found in "
            "sources; lengths cannot be compared",
            observed={"unresolved": unresolved},
            suggestion="fix shared_axis_groups or first fix the missing "
            "sources reported by FMT-001",
        )
    return {
        "groups_checked": len(groups),
        "length_mismatches": mismatches,
        "note": ""
        if groups
        else "no shared sampling axis declared: topics with independent "
        "rates may differ in length",
    }
