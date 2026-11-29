# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-032: pre-write validation of ``instructions.json``.

Audits the written file against the strict contract that a writer of
``instructions.json`` must satisfy.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import common

# Reason codes in decreasing priority; the first one present is reported.
_PRIORITY = (
    common.FIELD_MISSING,
    common.FRAME_NON_INT,
    common.INTERVAL_INVERTED,
)


def writer_problems(
    raw: Any, key: str = common.DEFAULT_KEY, *, interval: str = "closed"
) -> tuple[list[dict[str, Any]], int]:
    """Lists the violations of the writer contract in a payload.

    The contract is strict; nothing is deduced or coerced. The payload must
    be a dict that holds a list under `key`. Each segment must be a dict with
    ``instruction`` and integer ``start_frame`` and ``end_frame``, an integer
    ``frame_count`` if one is given, and an end that is not before the start.
    Booleans are deliberately rejected as frame values although
    ``isinstance(True, int)`` holds in Python.

    Args:
        raw: Payload of one instruction level.
        key: Level that holds the segment list. Every level is audited
            against the same contract.
        interval: ``closed`` or ``half_open``. A half-open interval must also
            be non-empty, that is ``end_frame > start_frame``.

    Returns:
        The problems and the number of segments. Each problem has a ``code``
        and a ``problem`` text, the ``index`` of the segment when it concerns
        one, and ``availability: "missing"`` when a field is absent.
    """
    if not isinstance(raw, dict):
        return [
            {
                "code": common.FIELD_MISSING,
                "problem": (
                    f"top level must be a dict, got {type(raw).__name__}"
                ),
            }
        ], 0
    if key not in raw:
        return [
            {
                "code": common.FIELD_MISSING,
                "availability": "missing",
                "problem": f"missing {key}",
            }
        ], 0
    segments = raw.get(key)
    if not isinstance(segments, list):
        return [
            {"code": common.FIELD_MISSING, "problem": f"missing {key} list"}
        ], 0
    problems: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        problems.extend(_segment_problems(index, segment, interval))
    return problems, len(segments)


def _segment_problems(
    index: int, segment: Any, interval: str
) -> list[dict[str, Any]]:
    """Lists the violations of the writer contract in one segment.

    Later rules are skipped when an earlier one makes them undecidable: the
    frame values are not inspected when a boundary is absent, and the order
    is not compared when a boundary is not an integer.

    Args:
        index: Position of the segment in its list.
        segment: Segment entry as found in the payload.
        interval: ``closed`` or ``half_open``.

    Returns:
        The problems of this segment, in the order of the rules.
    """
    if not isinstance(segment, dict):
        return [
            {
                "code": common.FIELD_MISSING,
                "index": index,
                "problem": (
                    f"segment must be a dict, got {type(segment).__name__}"
                ),
            }
        ]
    problems: list[dict[str, Any]] = []
    if "instruction" not in segment:
        problems.append(
            {
                "code": common.FIELD_MISSING,
                "index": index,
                "availability": "missing",
                "problem": "missing instruction",
            }
        )
    if segment.get("start_frame") is None or segment.get("end_frame") is None:
        problems.append(
            {
                "code": common.FIELD_MISSING,
                "index": index,
                "availability": "missing",
                "problem": "missing start_frame or end_frame",
            }
        )
        return problems
    if (
        segment.get("frame_count") is not None
        and type(segment["frame_count"]) is not int
    ):
        problems.append(
            {
                "code": common.FRAME_NON_INT,
                "index": index,
                "problem": "frame_count must be an integer",
            }
        )
    start, end = segment["start_frame"], segment["end_frame"]
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (start, end)
    ):
        problems.append(
            {
                "code": common.FRAME_NON_INT,
                "index": index,
                "problem": f"start/end must be integers: {start!r}, {end!r}",
            }
        )
        return problems
    if end < start or (interval == "half_open" and end == start):
        problems.append(
            {
                "code": common.INTERVAL_INVERTED,
                "index": index,
                "problem": f"end_frame {end} < start_frame {start}",
            }
        )
    return problems


class InstructionPreWriteValidationCheck(common.InstructionOperatorBase):
    """Checks the written ``instructions.json`` against the writer contract.

    This framework does not write ``instructions.json`` itself, so the
    pre-write validation is carried out as an audit of the written file
    after conversion. The contract is the one described in
    `writer_problems`: explicit integer boundaries on every segment, no
    deduction and no coercion. Coverage of the frame axis is not part of it;
    FMT-030 and FMT-031 decide that.

    Verdict, per instruction level:
        pass: The payload satisfies the contract.
        fail: The file is not valid JSON, or at least one problem is more
            than an absent field. The reason code is the first present one of
            ``FMT_INSTRUCTION_FIELD_MISSING``,
            ``FMT_INSTRUCTION_FRAME_NON_INT`` and
            ``FMT_INSTRUCTION_INTERVAL_INVERTED``; all problems are listed in
            the observed values.
        warn (``MISSING_REQUIRED_ASSET``): Every problem is an absent field
            (the level key, ``instruction``, ``start_frame`` or
            ``end_frame``), so the contract is unverified rather than
            violated. The same applies when the file is missing.
        warn (``EVIDENCE_INSUFFICIENT``): There is no episode view, or a
            non-default level is absent from the file.

    Plan parameters (see `params_spec`):
        interval: ``closed`` or ``half_open`` convention of ``end_frame``.
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.

    The shared keys ``subject_field`` and ``expected_end_frame`` are accepted
    but do not affect this check.
    """

    operator_id = "FMT-032"

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides whether the current level satisfies the writer contract.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the number of segments.

        Raises:
            status.DataDefectError: If the file is not valid JSON or the
                payload violates the contract.
            status.EvidenceInsufficientError: If the file cannot be read or
                all problems are absent fields.
        """
        raw = self.load_raw(ctx)
        if isinstance(raw, common.UnparsablePayload):
            raise common.fail(
                f"instructions.json is not valid JSON: {raw.error}",
                common.FIELD_MISSING,
                {
                    "problems": [
                        {"code": common.FIELD_MISSING, "problem": raw.error}
                    ]
                },
                n_affected=1,
                n_total=1,
            )
        key = self.current_key
        problems, n_segments = writer_problems(
            raw, key, interval=self._interval()
        )
        if not problems:
            return self.passed(
                f"instructions.json satisfies the output contract "
                f"({n_segments} segments)",
                {"n_segments": n_segments},
            )
        if all(
            problem.get("availability") == "missing" for problem in problems
        ):
            raise status.EvidenceInsufficientError(
                "instruction artifact fields missing; corresponding structure "
                "not verified",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"problems": problems},
            )
        code = next(
            candidate
            for candidate in _PRIORITY
            if any(problem["code"] == candidate for problem in problems)
        )
        raise common.fail(
            f"instructions.json violates the output contract "
            f"({len(problems)} problems)",
            code,
            {"problems": problems, "n_segments": n_segments},
            n_affected=len({problem.get("index", -1) for problem in problems}),
            n_total=max(n_segments, 1),
            suggestion=f"normalize before writing to {{{key}:[{{instruction,"
            "start_frame:int,end_frame:int}]}",
        )
