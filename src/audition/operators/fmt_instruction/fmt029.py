# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-029: ordering of the instruction intervals.

Verifies that, once the intervals are deduced, every segment ends on or after
the frame it starts on.
"""

from audition import protocols
from audition import reporting
from audition.operators.fmt_instruction import common


class InstructionIntervalOrderingCheck(common.InstructionOperatorBase):
    """Checks that no deduced segment interval is inverted.

    Missing boundaries are first filled in by `common.deduce_ranges`, then
    each closed interval must satisfy ``end_frame >= start_frame``. With
    ``interval="half_open"`` the ends are converted to closed ends first, so
    an empty interval ``[start, start)`` counts as inverted.

    Verdict, per instruction level:
        pass: Every deduced interval satisfies ``end_frame >= start_frame``.
        fail (``FMT_INSTRUCTION_INTERVAL_INVERTED``): At least one interval
            ends before it starts.
        warn (``EVIDENCE_INSUFFICIENT``): The structure is invalid, a frame
            field is not an integer, the boundaries cannot be deduced, or the
            total frame count is needed but unknown. FMT-025, FMT-027 and
            FMT-026 report the first three conditions.
        warn (``MISSING_REQUIRED_ASSET``): The file is missing.

    Plan parameters (see `params_spec`):
        interval: ``closed`` or ``half_open`` convention of ``end_frame``.
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.
        allow_implicit_single_segment: Whether one segment without frame
            fields covers the whole episode.
        reference_camera: Camera whose video supplies the total frame count;
            empty to use ``frame_count`` of ``meta.json``.

    The shared keys ``subject_field`` and ``expected_end_frame`` are accepted
    but do not affect this check.
    """

    operator_id = "FMT-029"
    uses_implicit = True
    uses_total_frames = True

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the interval ordering of the current instruction level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the deduced intervals.

        Raises:
            status.DataDefectError: If an interval ends before it starts.
            status.EvidenceInsufficientError: If the intervals cannot be
                deduced.
        """
        ranges, info = self.resolve(ctx)
        inverted = [
            {"index": index, "start_frame": start, "end_frame": end}
            for index, (start, end) in enumerate(ranges)
            if end < start
        ]
        if inverted:
            raise common.fail(
                f"{len(inverted)} instruction ranges inverted (end < start)",
                common.INTERVAL_INVERTED,
                {"inverted": inverted, "ranges": ranges},
                n_affected=len(inverted),
                n_total=len(ranges),
                suggestion=(
                    "fix segment boundaries so that end_frame >= start_frame"
                ),
            )
        return self.passed(
            f"all {len(ranges)} instruction ranges are ordered",
            {"ranges": ranges, **info},
        )
