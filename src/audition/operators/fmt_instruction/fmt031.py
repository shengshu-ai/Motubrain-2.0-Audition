# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-031: alignment of the last instruction frame.

Verifies that the last segment ends on the last frame of the video, or on the
frame declared by the plan.
"""

from audition import protocols
from audition import reporting
from audition.operators.fmt_instruction import common


class InstructionFinalFrameAlignmentCheck(common.InstructionOperatorBase):
    """Checks that the last segment ends on the expected frame.

    The deduced closed end of the last segment is compared with
    ``expected_end_frame``, which defaults to ``total_frames - 1``. The total
    frame count is ``frame_count`` of ``meta.json``, or the frame count of
    the ``reference_camera`` video when that parameter is set. Declaring an
    earlier ``expected_end_frame`` allows the video to continue after the
    task has ended.

    Verdict, per instruction level:
        pass: The last segment ends on the expected frame. A mismatch also
            passes when ``enforce_full_video_coverage`` is false; it is then
            only recorded as ``aligned: false`` in the observed values.
        fail (``FMT_INSTRUCTION_FINAL_FRAME_MISMATCH``): The last segment
            ends on another frame and coverage is enforced.
        warn (``EVIDENCE_INSUFFICIENT``): The structure is invalid, a frame
            field is not an integer, the boundaries cannot be deduced, or the
            total frame count is unknown. FMT-025, FMT-027 and FMT-026 report
            the first three conditions.
        warn (``MISSING_REQUIRED_ASSET``): The file is missing.

    An ``expected_end_frame`` outside the frame axis is a configuration error
    and raises ``ValueError``.

    Plan parameters (see `params_spec`):
        interval: ``closed`` or ``half_open`` convention of ``end_frame``.
        expected_end_frame: Closed frame index on which the last segment must
            end; ``null`` for the last frame of the video.
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.
        allow_implicit_single_segment: Whether one segment without frame
            fields covers the whole episode.
        enforce_full_video_coverage: Whether a mismatch fails the check.
        reference_camera: Camera whose video supplies the total frame count;
            empty to use ``frame_count`` of ``meta.json``.

    The shared key ``subject_field`` is accepted but does not affect this
    check.
    """

    operator_id = "FMT-031"
    uses_implicit = True
    uses_enforce = True
    uses_total_frames = True

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the final frame alignment of the current level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report that records whether the last segment is
            aligned and whether alignment was enforced.

        Raises:
            status.DataDefectError: If the last segment ends on another frame
                than expected and coverage is enforced.
            status.EvidenceInsufficientError: If the intervals cannot be
                deduced or the total frame count is unknown.
            ValueError: If ``expected_end_frame`` lies outside the frame
                axis.
        """
        ranges, info = self.resolve(ctx)
        total, source = info["total_frames"], info["total_frames_source"]
        if total is None:
            total, source = self.total_frames(ctx)
        expected = self._expected_end_frame(total)
        last_end = ranges[-1][1]
        observed = {
            "last_end_frame": last_end,
            "expected_end_frame": expected,
            "total_frames": total,
            "total_frames_source": source,
        }
        aligned = last_end == expected
        enforce = self._enforces_coverage()
        if not aligned and enforce:
            raise common.fail(
                f"last instruction segment ends at frame {last_end}, "
                f"expected frame {expected}",
                common.FINAL_FRAME_MISMATCH,
                observed,
                n_affected=1,
                n_total=len(ranges),
                suggestion=(
                    "the last segment end_frame should equal total video "
                    "frames - 1"
                ),
            )
        summary = (
            "last instruction segment aligns with the final video frame"
            if aligned
            else f"last instruction segment not aligned with the final frame "
            f"({last_end} != {expected}); not enforced, audit only"
        )
        return self.passed(
            summary,
            {**observed, "aligned": aligned},
            details={"enforced": enforce},
        )

    def _expected_end_frame(self, total: int) -> int:
        """Returns the frame on which the last segment must end.

        Args:
            total: Total frame count of the episode.

        Returns:
            The configured ``expected_end_frame``, or the last frame.

        Raises:
            ValueError: If the configured frame lies outside the frame axis.
        """
        expected = self.params.get("expected_end_frame")
        expected = total - 1 if expected is None else int(expected)
        if not 0 <= expected < total:
            raise ValueError(
                "expected_end_frame must lie within the reference frame axis"
            )
        return expected
