# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-050: MCAP container integrity.

Checks the magic bytes, truncation, the summary section and a lower bound on
the message count of an MCAP source container. Typical defects are a
truncated container, corrupt magic bytes and a missing summary section.

The outcomes are graded as follows:

* A corrupt container is a failure that quarantines the episode. In the
  operator chain it trips the fail-fast circuit breaker, which blocks the
  expensive conversion.
* A container without a summary section is valid but has no counts, so the
  evidence is insufficient and the result is a warning.
* A message count below the threshold is a data defect and a failure; it
  does not trip the circuit breaker.

When the operator is called directly, corruption and insufficient evidence
are raised as exceptions; the operator chain converts them into reports. A
missing source view is an execution error.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status


class McapContainerIntegrityCheck(protocols.Operator):
    """Checks that an MCAP source container is intact and not empty.

    The check reads the container summary from the source view. It passes
    when the container is readable, has a summary section (unless
    ``require_summary`` is off) and holds at least ``min_messages``
    messages. A corrupt container and a message count below the minimum
    fail; a missing summary section warns because the message count cannot
    be verified. The operator runs before conversion on MCAP inputs only, so
    it has no not-applicable outcome; a missing source view is an execution
    error.

    Plan parameters (see `params_spec`):
        require_summary: Whether a summary section is required. A container
            without one produces a warning.
        min_messages: Minimum number of messages in the container. A lower
            count fails.
    """

    operator_id = "EXT-050"
    variant_id = "mcap"
    version = "0.2.0"
    supported_formats = ("mcap",)
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "require_summary": {
                    "type": "boolean",
                    "default": True,
                    "description": "Require a summary section (absent -> warn)",
                },
                "min_messages": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": (
                        "Minimum container message count (below -> fail)"
                    ),
                },
            },
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the operator reads the MCAP source view."""
        return protocols.AssetRequirements(
            source_view=True,
            note="Needs container_info() from the mcap source view",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Evaluates the container summary of the source view.

        Args:
            ctx: Evaluation context holding the MCAP source view.

        Returns:
            A passing report with the message count, the number of topics
            and the schema encodings.

        Raises:
            status.InfrastructureError: If the source view is absent or
                cannot report container information.
            status.DataDefectError: If the container is corrupt (reason code
                ``CONTAINER_CORRUPTED``) or holds fewer messages than the
                minimum.
            status.EvidenceInsufficientError: If the container has no
                summary section and one is required.
        """
        source_view = ctx.source_view
        if source_view is None or not hasattr(source_view, "container_info"):
            raise status.InfrastructureError(
                "EXT-050 needs container info from the source view, but "
                "source_view is unavailable (input is not mcap or the "
                "converter provides no open_view)"
            )
        info = source_view.container_info()
        if not info.get("ok"):
            raise status.DataDefectError(
                "mcap container corrupted: "
                f"{info.get('error', 'unknown cause')}",
                reason_code=status.CONTAINER_CORRUPTED,
                observed={"error": info.get("error"), "kind": info.get("kind")},
                impact={
                    "episode_blocked": True,
                    "note": (
                        "container-level corruption; whole episode unusable, "
                        "downstream conversion halted"
                    ),
                },
                suggestion=(
                    "Verify the source file with mcap info; re-export the "
                    "episode from the original recorder"
                ),
            )
        if not info.get("has_summary") and self.params.get(
            "require_summary", True
        ):
            raise status.EvidenceInsufficientError(
                "mcap has no summary section (valid file without channel "
                "statistics); cannot verify message counts; if acceptable, "
                "set require_summary=False"
            )
        count = info.get("message_count") or 0
        minimum = int(self.params.get("min_messages", 1))
        if count < minimum:
            raise status.DataDefectError(
                f"message count {count} below minimum {minimum}",
                observed={"message_count": count, "min_messages": minimum},
                impact={"episode_blocked": False},
                suggestion=(
                    "Confirm the recorder wrote completely; empty containers "
                    "should be filtered upstream"
                ),
            )
        topics = info.get("topics") or {}
        encodings = info.get("schema_encodings") or []
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"container intact: {count} messages, {len(topics)} channels, "
                f"schema encodings {encodings}"
            ),
            observed={
                "message_count": count,
                "topics_count": len(topics),
                "schema_encodings": encodings,
                "has_summary": bool(info.get("has_summary")),
            },
        )
