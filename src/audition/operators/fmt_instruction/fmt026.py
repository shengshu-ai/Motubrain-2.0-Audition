# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-026: deducibility of instruction boundaries.

Verifies that the frame interval of every segment can be deduced: with
several segments, at least one of them must carry ``start_frame``,
``end_frame`` or ``frame_count``.
"""

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import common


class InstructionBoundaryDeducibilityCheck(common.InstructionOperatorBase):
    """Checks that segment boundaries can be deduced from the frame fields.

    Several segments without a single frame field cannot be placed on the
    frame axis. One segment without frame fields is taken to cover the whole
    episode when ``allow_implicit_single_segment`` is set. The values of the
    frame fields are not inspected.

    Verdict, per instruction level:
        pass: At least one segment has a frame field, or the level is one
            boundless segment and the implicit single segment is allowed.
        warn (``MISSING_REQUIRED_ASSET``): No segment has a frame field and
            the implicit single segment does not apply; the report is marked
            as unverified. The same applies when the file is missing.
        warn (``EVIDENCE_INSUFFICIENT``): The file cannot be parsed or its
            structure is invalid, which FMT-025 decides.

    This check never fails.

    Plan parameters (see `params_spec`):
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.
        allow_implicit_single_segment: Whether one segment without frame
            fields covers the whole episode.

    The shared keys ``interval``, ``subject_field`` and
    ``expected_end_frame`` are accepted but do not affect this check.
    """

    operator_id = "FMT-026"
    uses_implicit = True

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the deducibility of the current instruction level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or an unverified warning when the boundaries
            cannot be deduced.

        Raises:
            status.EvidenceInsufficientError: If the segments cannot be
                loaded.
        """
        items = self.load_items(ctx)
        n_segments = len(items)
        implicit = common.is_implicit_single(items)
        if common.has_any_boundary(items):
            return self.passed(
                f"boundaries derivable for {n_segments} instruction segments",
                {"n_segments": n_segments, "implicit_single_segment": False},
            )
        if implicit and self._allows_implicit():
            return self.passed(
                "single instruction segment without boundaries; derived as "
                "covering the whole episode",
                {"n_segments": 1, "implicit_single_segment": True},
            )
        cause = (
            "single segment without boundaries and "
            "allow_implicit_single_segment=false"
            if implicit
            else f"none of the {n_segments} instruction segments has "
            "start_frame/end_frame/frame_count"
        )
        return reporting.unverified_report(
            f"instruction boundaries not derivable: {cause}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={
                "n_segments": n_segments,
                "implicit_single_segment": implicit,
            },
        )
