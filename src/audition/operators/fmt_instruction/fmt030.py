# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-030: continuous coverage of the instruction intervals.

Verifies that consecutive segments join up without gaps, overlaps or
out-of-order starts and, when enforced, that the first segment starts on
frame 0.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import common


def coverage_breaks(
    ranges: list[list[int]], *, from_zero: bool
) -> list[dict[str, Any]]:
    """Finds the places where consecutive segments do not join up.

    Each segment must start on the frame after the previous one ends. Breaks
    between neighbours are listed first, in segment order, followed by a gap
    before the first segment. Alignment of the last frame is left to FMT-031.

    Args:
        ranges: Closed ``[start, end]`` pairs in segment order.
        from_zero: Whether the first segment must start on frame 0.

    Returns:
        One entry per break with the keys ``kind``, ``index``,
        ``start_frame`` and ``expected_start``. The kind is ``out_of_order``
        when a segment starts before the previous start, ``overlap`` when it
        starts on or before the previous end, and ``gap`` when it starts
        later than expected.
    """
    breaks: list[dict[str, Any]] = []
    for index in range(1, len(ranges)):
        previous_start, previous_end = ranges[index - 1]
        start = ranges[index][0]
        if start < previous_start:
            kind = "out_of_order"
        elif start <= previous_end:
            kind = "overlap"
        elif start > previous_end + 1:
            kind = "gap"
        else:
            continue
        breaks.append(
            {
                "kind": kind,
                "index": index,
                "start_frame": start,
                "expected_start": previous_end + 1,
            }
        )
    if from_zero and ranges and ranges[0][0] != 0:
        breaks.append(
            {
                "kind": "gap",
                "index": 0,
                "start_frame": ranges[0][0],
                "expected_start": 0,
            }
        )
    return breaks


class InstructionContinuousCoverageCheck(common.InstructionOperatorBase):
    """Checks that the segments cover the frame axis without breaks.

    The intervals are deduced by `common.deduce_ranges`. Each one must start
    on the frame after the previous one ends, so a gap, an overlap and an
    out-of-order segment are all defects. With
    ``enforce_full_video_coverage`` the first segment must also start on
    frame 0; without it a late start is tolerated, while the joins between
    segments are still required. Whether the last segment reaches the end of
    the video is decided by FMT-031.

    When ``subject_field`` is set, the segments are grouped by the value of
    that field and the rule applies within each group only, so that different
    subjects, such as two arms, may act at the same time. The index of a
    break is then the position within the group of its subject.

    Verdict, per instruction level:
        pass: No break is found, in every subject group when grouping.
        fail (``FMT_INSTRUCTION_COVERAGE_GAP``): At least one break is found,
            or a subject value is neither a string nor an integer.
        warn (``MISSING_REQUIRED_ASSET``): ``subject_field`` is set and a
            segment has no value or an empty one for it, or the file is
            missing.
        warn (``EVIDENCE_INSUFFICIENT``): The structure is invalid, a frame
            field is not an integer, the boundaries cannot be deduced, or the
            total frame count is needed but unknown. FMT-025, FMT-027 and
            FMT-026 report the first three conditions.

    Plan parameters (see `params_spec`):
        interval: ``closed`` or ``half_open`` convention of ``end_frame``.
        subject_field: Segment field naming the acting subject; empty to
            treat all segments as one sequence.
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.
        allow_implicit_single_segment: Whether one segment without frame
            fields covers the whole episode.
        enforce_full_video_coverage: Whether the first segment must start on
            frame 0.
        reference_camera: Camera whose video supplies the total frame count;
            empty to use ``frame_count`` of ``meta.json``.

    The shared key ``expected_end_frame`` is accepted but does not affect
    this check.
    """

    operator_id = "FMT-030"
    uses_implicit = True
    uses_enforce = True
    uses_total_frames = True

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the coverage of the current instruction level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the deduced intervals.

        Raises:
            status.DataDefectError: If the segments do not join up, or a
                subject value has an invalid type.
            status.EvidenceInsufficientError: If the intervals cannot be
                deduced, or a segment lacks the declared subject.
        """
        subject_field = self.params.get("subject_field")
        if subject_field:
            return self._evaluate_by_subject(ctx, subject_field)
        ranges, info = self.resolve(ctx)
        enforce = self._enforces_coverage()
        breaks = coverage_breaks(ranges, from_zero=enforce)
        if breaks:
            raise common.fail(
                f"instruction ranges not contiguous "
                f"({len(breaks)} gaps/overlaps/misorderings)",
                common.COVERAGE_GAP,
                {"breaks": breaks, "ranges": ranges},
                n_affected=len({entry["index"] for entry in breaks}),
                n_total=len(ranges),
                suggestion=(
                    "segments should abut in order: start[i] == end[i-1] + 1"
                ),
            )
        return self.passed(
            f"{len(ranges)} instruction ranges are contiguous",
            {"ranges": ranges, **info},
            details={"enforced": enforce},
        )

    def _evaluate_by_subject(
        self, ctx: protocols.EvaluationContext, subject_field: str
    ) -> reporting.OperatorReport:
        """Decides the coverage separately for every acting subject.

        Args:
            ctx: Evaluation context holding the episode view.
            subject_field: Segment field naming the acting subject.

        Returns:
            A passing report with the deduced intervals of each subject.

        Raises:
            status.DataDefectError: If the segments of one subject do not
                join up, or a subject value has an invalid type.
            status.EvidenceInsufficientError: If the intervals cannot be
                deduced, or a segment lacks the declared subject.
        """
        items = self.load_int_items(ctx)
        groups = _group_by_subject(items, subject_field)
        ranges_by_subject: dict[str, list[list[int]]] = {}
        breaks: list[dict[str, Any]] = []
        for subject, group in groups.items():
            ranges, _ = self.resolve_items(ctx, group)
            ranges_by_subject[subject] = ranges
            breaks.extend(
                {"subject": subject, **entry}
                for entry in coverage_breaks(
                    ranges, from_zero=self._enforces_coverage()
                )
            )
        if breaks:
            raise common.fail(
                "instruction ranges of the same actor are not contiguous",
                common.COVERAGE_GAP,
                {"breaks": breaks},
                n_affected=len(breaks),
                n_total=len(items),
            )
        return self.passed(
            "ranges contiguous within each actor; concurrency across actors "
            "allowed",
            {"subjects": ranges_by_subject},
        )


def _group_by_subject(
    items: list[dict[str, Any]], subject_field: str
) -> dict[str, list[dict[str, Any]]]:
    """Groups the segments by the acting subject they declare.

    Args:
        items: Segments with integer frame fields and closed ends.
        subject_field: Segment field naming the acting subject.

    Returns:
        The segments of each subject in their original order, keyed by the
        subject value converted to a string.

    Raises:
        status.EvidenceInsufficientError: If a segment has no value or an
            empty one for the field.
        status.DataDefectError: If a value is neither a string nor an
            integer.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(items):
        subject = item.get(subject_field)
        if subject is None or subject == "":
            raise status.EvidenceInsufficientError(
                "instruction lacks the declared actor field",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"index": index, "field": subject_field},
            )
        if not isinstance(subject, (str, int)) or isinstance(subject, bool):
            raise common.fail(
                "actor field has an invalid type",
                common.COVERAGE_GAP,
                {"index": index, "field": subject_field},
                n_affected=1,
                n_total=len(items),
            )
        groups.setdefault(str(subject), []).append(item)
    return groups
