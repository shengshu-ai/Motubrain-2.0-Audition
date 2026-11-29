# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-025: instruction list and field structure.

Verifies that ``instructions.json`` normalises to a non-empty list of
segments and that every segment carries an ``instruction`` text.
"""

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import common


class InstructionStructureCheck(common.InstructionOperatorBase):
    """Checks that the instruction payload has a valid structure.

    Every payload shape accepted by `common.normalize_items` must yield at
    least one segment, and each segment must have an ``instruction`` text.
    The frame fields are not inspected.

    Verdict, per instruction level:
        pass: The payload normalises without any problem.
        fail (``FMT_INSTRUCTION_FIELD_MISSING``): The file is not valid JSON,
            or the structure is malformed, for example a wrong type or an
            empty list.
        warn (``MISSING_REQUIRED_ASSET``): Every problem is an absent field,
            that is the level key or the ``instruction`` of a segment, so the
            structure is unverified rather than defective. The same applies
            when the file itself is missing.
        warn (``EVIDENCE_INSUFFICIENT``): There is no episode view, or a
            non-default level is absent from the file.

    Plan parameters (see `params_spec`):
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.

    The shared keys ``interval``, ``subject_field`` and
    ``expected_end_frame`` are accepted but do not affect this check.
    """

    operator_id = "FMT-025"

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the structure of the current instruction level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the number of segments.

        Raises:
            status.DataDefectError: If the file is not valid JSON or the
                structure is malformed.
            status.EvidenceInsufficientError: If the file cannot be read or
                all problems are absent fields.
        """
        raw = self.load_raw(ctx)
        if isinstance(raw, common.UnparsablePayload):
            raise common.fail(
                f"instructions.json is not valid JSON: {raw.error}",
                common.FIELD_MISSING,
                {"problems": [f"JSON parse failed: {raw.error}"]},
                n_affected=1,
                n_total=1,
                suggestion="re-export instructions.json",
            )
        key = self.current_key
        missing_fields: list[str] = []
        items, problems = common.normalize_items(
            raw, key, missing_fields=missing_fields
        )
        if problems:
            if len(missing_fields) == len(problems):
                raise status.EvidenceInsufficientError(
                    "instruction fields missing; corresponding structure "
                    "not verified",
                    reason_code=status.MISSING_REQUIRED_ASSET,
                    observed={"missing_fields": missing_fields},
                )
            raise common.fail(
                "instructions.json structure invalid "
                f"({len(problems)} problems)",
                common.FIELD_MISSING,
                {"problems": problems, "n_segments": len(items)},
                n_affected=max(len(problems), 1),
                n_total=max(len(items), 1),
                suggestion=(
                    f"{key} must be a non-empty list; each segment needs "
                    "an instruction text key"
                ),
            )
        return self.passed(
            f"instruction structure valid, {len(items)} segments",
            {"n_segments": len(items), "top_level": type(raw).__name__},
        )
