# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-027: integer type of the instruction frame fields.

Verifies that ``start_frame``, ``end_frame`` and ``frame_count`` of every
segment are strict integers.
"""

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import common


class InstructionFrameIntegerCastCheck(common.InstructionOperatorBase):
    """Checks that the frame fields of every segment are strict integers.

    Nothing is coerced: booleans, floats (including integral ones such as
    ``12.0``) and numeric strings are all rejected. A frame field that is
    absent or ``null`` is not a type defect.

    Verdict, per instruction level:
        pass: Every segment has integer ``start_frame`` and ``end_frame``,
            and every given ``frame_count`` is an integer.
        fail (``FMT_INSTRUCTION_FRAME_NON_INT``): At least one given frame
            field is not a strict integer.
        warn (``MISSING_REQUIRED_ASSET``): All given frame fields are
            integers, but a segment lacks ``start_frame`` or ``end_frame``.
            The same applies when the file is missing.
        warn (``EVIDENCE_INSUFFICIENT``): The file cannot be parsed or its
            structure is invalid, which FMT-025 decides.

    Plan parameters (see `params_spec`):
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.

    The shared keys ``interval``, ``subject_field`` and
    ``expected_end_frame`` are accepted but do not affect this check.
    """

    operator_id = "FMT-027"

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the frame field types of the current instruction level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the number of segments.

        Raises:
            status.DataDefectError: If a given frame field is not a strict
                integer.
            status.EvidenceInsufficientError: If the segments cannot be
                loaded, or a segment lacks ``start_frame`` or ``end_frame``.
        """
        items = self.load_items(ctx)
        _, bad_fields = common.cast_items(items)
        if bad_fields:
            raise common.fail(
                f"{len(bad_fields)} instruction frame fields are not strict "
                "integers",
                common.FRAME_NON_INT,
                {"bad_fields": bad_fields},
                n_affected=len({entry["index"] for entry in bad_fields}),
                n_total=len(items),
                suggestion=(
                    "delivered frame fields must be integers; record any "
                    "type conversion in the processing layer and re-check"
                ),
            )
        missing_fields = [
            {"index": index, "field": field}
            for index, item in enumerate(items)
            for field in ("start_frame", "end_frame")
            if item.get(field) is None
        ]
        if missing_fields:
            raise status.EvidenceInsufficientError(
                "required instruction frame boundaries missing",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_fields": missing_fields},
            )
        return self.passed(
            f"frame fields of all {len(items)} instruction segments are "
            "integer-convertible",
            {"n_segments": len(items)},
        )
