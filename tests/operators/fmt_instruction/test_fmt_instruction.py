# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for the instruction structure and interval checks.

Cover the passing case, a failure for every reason code, and the structured
exceptions raised for missing or corrupt input.
"""

import json
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_instruction import fmt025
from audition.operators.fmt_instruction import fmt026
from audition.operators.fmt_instruction import fmt027
from audition.operators.fmt_instruction import fmt029
from audition.operators.fmt_instruction import fmt030
from audition.operators.fmt_instruction import fmt031
from audition.operators.fmt_instruction import fmt032
from audition.tools import testing
from tests.operators.fmt_instruction import fmtinstruction_helpers as helpers

ALL_CHECKS = [
    fmt025.InstructionStructureCheck,
    fmt026.InstructionBoundaryDeducibilityCheck,
    fmt027.InstructionFrameIntegerCastCheck,
    fmt029.InstructionIntervalOrderingCheck,
    fmt030.InstructionContinuousCoverageCheck,
    fmt031.InstructionFinalFrameAlignmentCheck,
    fmt032.InstructionPreWriteValidationCheck,
]
# FMT-026 to FMT-031 load the segments through the shared helpers, which turn
# corrupt or malformed input into a warning.
DOWNSTREAM_CHECKS = ALL_CHECKS[1:-1]

GOOD_PAYLOAD = helpers.payload(
    helpers.segment("Pick up", 0, 4, 5), helpers.segment("Put down", 5, 9, 5)
)

FINE = "instruction_fine_ch"
COARSE = "instruction_coarse_ch"
MULTI_LEVEL_PAYLOAD = {
    "sub_instructions": [helpers.segment("Pick up and put down", 0, 9, 10)],
    COARSE: [helpers.segment("Pick up and put down", 0, 9, 10)],
    FINE: [
        helpers.segment("Pick up", 0, 4, 5),
        helpers.segment("Put down", 5, 9, 5),
    ],
}


def _assert_fails(
    op: protocols.Operator, ctx: protocols.EvaluationContext, code: str
) -> status.DataDefectError:
    """Asserts that the check raises a defect with the given reason code."""
    with pytest.raises(status.DataDefectError) as exc_info:
        op.evaluate(ctx)
    assert exc_info.value.reason_code == code
    return exc_info.value


def _assert_passes(
    op: protocols.Operator, ctx: protocols.EvaluationContext
) -> reporting.OperatorReport:
    """Asserts that the check completes with a valid passing report."""
    report = op.evaluate(ctx)
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    assert report.validate() == []
    return report


@pytest.mark.parametrize("cls", ALL_CHECKS)
def test_contract(cls: type[protocols.Operator]) -> None:
    testing.assert_valid_operator(cls)
    assert cls.stage == "post_convert"
    assert cls.scope == "episode"
    assert cls.supported_formats == ("mbdf",)
    assert cls.operator_id.startswith("FMT-0")


@pytest.mark.parametrize("cls", ALL_CHECKS)
def test_good_payload_passes(
    cls: type[protocols.Operator], make_ctx: helpers.MakeContext
) -> None:
    _assert_passes(*make_ctx(cls, GOOD_PAYLOAD))


@pytest.mark.parametrize("cls", ALL_CHECKS)
def test_missing_file_is_review(
    cls: type[protocols.Operator], make_ctx: helpers.MakeContext
) -> None:
    op, ctx = make_ctx(cls)
    with pytest.raises(status.EvidenceInsufficientError) as exc_info:
        op.evaluate(ctx)
    assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"


@pytest.mark.parametrize("cls", DOWNSTREAM_CHECKS)
def test_corrupt_json_is_review_for_downstream(
    cls: type[protocols.Operator], make_ctx: helpers.MakeContext
) -> None:
    op, ctx = make_ctx(cls, raw="{not json")
    with pytest.raises(status.EvidenceInsufficientError):
        op.evaluate(ctx)


@pytest.mark.parametrize("cls", ALL_CHECKS)
def test_no_view_is_review(cls: type[protocols.Operator]) -> None:
    with pytest.raises(status.EvidenceInsufficientError):
        cls({}).evaluate(protocols.EvaluationContext(params={}))


class TestFmt025:
    def test_accepted_payload_shapes_pass(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        for payload in (
            "A single text entry",
            ["a", "b"],
            {"instruction": "x"},
            {"sub_instruction": [helpers.segment("a")]},
        ):
            _assert_passes(*make_ctx(fmt025.InstructionStructureCheck, payload))

    @pytest.mark.parametrize(
        "payload",
        [
            {"sub_instructions": "x"},
            {"sub_instructions": []},
            helpers.payload(helpers.segment("a"), 3),
            None,
            5,
        ],
    )
    def test_field_missing(
        self, make_ctx: helpers.MakeContext, payload: Any
    ) -> None:
        error = _assert_fails(
            *make_ctx(fmt025.InstructionStructureCheck, payload),
            "FMT_INSTRUCTION_FIELD_MISSING",
        )
        assert error.observed["problems"]

    @pytest.mark.parametrize(
        "payload",
        [
            {"foo": 1},
            helpers.payload(helpers.segment("a"), {"start_frame": 0}),
        ],
    )
    def test_missing_required_fields_warn(
        self, make_ctx: helpers.MakeContext, payload: Any
    ) -> None:
        op, ctx = make_ctx(fmt025.InstructionStructureCheck, payload)
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"

    def test_corrupt_json_fails(self, make_ctx: helpers.MakeContext) -> None:
        _assert_fails(
            *make_ctx(fmt025.InstructionStructureCheck, raw="{bad"),
            "FMT_INSTRUCTION_FIELD_MISSING",
        )


class TestFmt026:
    def test_single_without_boundary_implicit(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt026.InstructionBoundaryDeducibilityCheck,
                helpers.payload(helpers.segment("a")),
            )
        )
        assert report.observed["implicit_single_segment"] is True

    def test_partial_boundary_deducible(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        _assert_passes(
            *make_ctx(
                fmt026.InstructionBoundaryDeducibilityCheck,
                helpers.payload(
                    helpers.segment("a", end=4), helpers.segment("b")
                ),
            )
        )

    def test_multi_without_boundary(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt026.InstructionBoundaryDeducibilityCheck,
            helpers.payload(helpers.segment("a"), helpers.segment("b")),
        )
        report = op.evaluate(ctx)
        assert (
            report.verdict == "warn"
            and report.reason_code == "MISSING_REQUIRED_ASSET"
        )
        assert report.evidence["verification_performed"] is False

    def test_single_implicit_disabled(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt026.InstructionBoundaryDeducibilityCheck,
            helpers.payload(helpers.segment("a")),
            allow_implicit_single_segment=False,
        )
        report = op.evaluate(ctx)
        assert (
            report.verdict == "warn"
            and report.reason_code == "MISSING_REQUIRED_ASSET"
        )
        assert report.evidence["verification_performed"] is False


class TestFmt027:
    def test_strict_integer_variants(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        _assert_passes(
            *make_ctx(
                fmt027.InstructionFrameIntegerCastCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 5, 9, 5)
                ),
            )
        )

    @pytest.mark.parametrize(
        "bad", ["x", "12", 12.0, 1.5, True, [1], {"a": 1}, "1.5"]
    )
    def test_non_int(self, make_ctx: helpers.MakeContext, bad: Any) -> None:
        error = _assert_fails(
            *make_ctx(
                fmt027.InstructionFrameIntegerCastCheck,
                helpers.payload(helpers.segment("a", 0, bad)),
            ),
            "FMT_INSTRUCTION_FRAME_NON_INT",
        )
        assert error.observed["bad_fields"][0]["field"] == "end_frame"


class TestFmt029:
    def test_deduced_ranges_ordered(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt029.InstructionIntervalOrderingCheck,
                helpers.payload(
                    helpers.segment("a", count=5), helpers.segment("b")
                ),
            )
        )
        assert report.observed["ranges"] == [[0, 4], [5, 9]]

    def test_inverted(self, make_ctx: helpers.MakeContext) -> None:
        error = _assert_fails(
            *make_ctx(
                fmt029.InstructionIntervalOrderingCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 7, 5)
                ),
            ),
            "FMT_INSTRUCTION_INTERVAL_INVERTED",
        )
        assert error.observed["inverted"] == [
            {"index": 1, "start_frame": 7, "end_frame": 5}
        ]

    def test_undeducible_is_review(self, make_ctx: helpers.MakeContext) -> None:
        op, ctx = make_ctx(
            fmt029.InstructionIntervalOrderingCheck,
            helpers.payload(helpers.segment("a"), helpers.segment("b")),
        )
        with pytest.raises(status.EvidenceInsufficientError):
            op.evaluate(ctx)


class TestFmt030:
    @pytest.mark.parametrize(
        "segments,kind",
        [
            (
                (helpers.segment("a", 0, 3), helpers.segment("b", 5, 9)),
                "gap",
            ),
            (
                (helpers.segment("a", 0, 5), helpers.segment("b", 5, 9)),
                "overlap",
            ),
            (
                (helpers.segment("a", 5, 9), helpers.segment("b", 0, 4)),
                "out_of_order",
            ),
            (
                (helpers.segment("a", 1, 4), helpers.segment("b", 5, 9)),
                "gap",
            ),
        ],
    )
    def test_gap(
        self,
        make_ctx: helpers.MakeContext,
        segments: tuple[dict[str, Any], ...],
        kind: str,
    ) -> None:
        error = _assert_fails(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(*segments),
            ),
            "FMT_INSTRUCTION_COVERAGE_GAP",
        )
        assert error.observed["breaks"][0]["kind"] == kind

    def test_not_enforced_allows_late_start(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        _assert_passes(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(
                    helpers.segment("a", 2, 4), helpers.segment("b", 5, 9)
                ),
                enforce_full_video_coverage=False,
            )
        )

    def test_not_enforced_still_rejects_internal_gap(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        _assert_fails(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(
                    helpers.segment("a", 0, 3), helpers.segment("b", 5, 9)
                ),
                enforce_full_video_coverage=False,
            ),
            "FMT_INSTRUCTION_COVERAGE_GAP",
        )


class TestFmt031:
    def test_short(self, make_ctx: helpers.MakeContext) -> None:
        error = _assert_fails(
            *make_ctx(
                fmt031.InstructionFinalFrameAlignmentCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 5, 8)
                ),
            ),
            "FMT_INSTRUCTION_FINAL_FRAME_MISMATCH",
        )
        assert error.observed == {
            "last_end_frame": 8,
            "expected_end_frame": 9,
            "total_frames": 10,
            "total_frames_source": "meta.frame_count",
        }

    def test_overrun(self, make_ctx: helpers.MakeContext) -> None:
        _assert_fails(
            *make_ctx(
                fmt031.InstructionFinalFrameAlignmentCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 5, 12)
                ),
            ),
            "FMT_INSTRUCTION_FINAL_FRAME_MISMATCH",
        )

    def test_implicit_single_covers_all(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        _assert_passes(
            *make_ctx(
                fmt031.InstructionFinalFrameAlignmentCheck,
                helpers.payload(helpers.segment("a")),
            )
        )

    def test_not_enforced_passes_with_audit(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt031.InstructionFinalFrameAlignmentCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 5, 8)
                ),
                enforce_full_video_coverage=False,
            )
        )
        assert report.details["enforced"] is False
        assert report.observed["aligned"] is False

    def test_total_frames_unknown_is_review(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt031.InstructionFinalFrameAlignmentCheck, GOOD_PAYLOAD
        )
        meta_path = ctx.view._root / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.pop("frame_count")
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(status.EvidenceInsufficientError):
            op.evaluate(ctx)

    def test_reference_camera_missing_video_is_review(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt031.InstructionFinalFrameAlignmentCheck,
            GOOD_PAYLOAD,
            reference_camera="cam_high",
        )
        with pytest.raises(status.EvidenceInsufficientError):
            op.evaluate(ctx)


class TestFmt032:
    @pytest.mark.parametrize(
        "payload",
        [
            ["a"],
            {"sub_instructions": "x"},
            helpers.payload("a"),
        ],
    )
    def test_field_missing(
        self, make_ctx: helpers.MakeContext, payload: Any
    ) -> None:
        _assert_fails(
            *make_ctx(fmt032.InstructionPreWriteValidationCheck, payload),
            "FMT_INSTRUCTION_FIELD_MISSING",
        )

    @pytest.mark.parametrize(
        "payload",
        [
            helpers.payload({"start_frame": 0, "end_frame": 1}),
            helpers.payload(helpers.segment("a", 0)),
            helpers.payload(helpers.segment("a", end=3)),
        ],
    )
    def test_missing_required_fields_warn(
        self, make_ctx: helpers.MakeContext, payload: Any
    ) -> None:
        op, ctx = make_ctx(fmt032.InstructionPreWriteValidationCheck, payload)
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"

    @pytest.mark.parametrize("bad", ["3", 3.0, True])
    def test_non_int_strict(
        self, make_ctx: helpers.MakeContext, bad: Any
    ) -> None:
        _assert_fails(
            *make_ctx(
                fmt032.InstructionPreWriteValidationCheck,
                helpers.payload(helpers.segment("a", 0, bad)),
            ),
            "FMT_INSTRUCTION_FRAME_NON_INT",
        )

    def test_inverted(self, make_ctx: helpers.MakeContext) -> None:
        _assert_fails(
            *make_ctx(
                fmt032.InstructionPreWriteValidationCheck,
                helpers.payload(helpers.segment("a", 5, 4)),
            ),
            "FMT_INSTRUCTION_INTERVAL_INVERTED",
        )

    def test_corrupt_json_fails(self, make_ctx: helpers.MakeContext) -> None:
        _assert_fails(
            *make_ctx(fmt032.InstructionPreWriteValidationCheck, raw="[1,"),
            "FMT_INSTRUCTION_FIELD_MISSING",
        )


class TestSupplement:
    def test_reference_camera_video_frames(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        pytest.importorskip("av")
        op, ctx = make_ctx(
            fmt031.InstructionFinalFrameAlignmentCheck,
            helpers.payload(
                helpers.segment("a", 0, 4), helpers.segment("b", 5, 11)
            ),
            reference_camera="cam_high",
        )
        testing.write_test_video(
            ctx.view._root / "raw_video" / "cam_high.mp4",
            np.zeros((12, 16, 16, 3), dtype=np.uint8),
        )
        report = _assert_passes(op, ctx)
        assert report.observed["total_frames"] == 12
        assert report.observed["total_frames_source"] == "video:cam_high"

    @pytest.mark.parametrize(
        "cls",
        [
            fmt029.InstructionIntervalOrderingCheck,
            fmt030.InstructionContinuousCoverageCheck,
            fmt031.InstructionFinalFrameAlignmentCheck,
        ],
    )
    def test_implicit_disabled_is_review_downstream(
        self, make_ctx: helpers.MakeContext, cls: type[protocols.Operator]
    ) -> None:
        op, ctx = make_ctx(
            cls,
            helpers.payload(helpers.segment("a")),
            allow_implicit_single_segment=False,
        )
        with pytest.raises(status.EvidenceInsufficientError):
            op.evaluate(ctx)

    @pytest.mark.parametrize("cls", DOWNSTREAM_CHECKS)
    def test_structure_defect_is_review_downstream(
        self, make_ctx: helpers.MakeContext, cls: type[protocols.Operator]
    ) -> None:
        op, ctx = make_ctx(cls, {"sub_instructions": "x"})
        with pytest.raises(status.EvidenceInsufficientError):
            op.evaluate(ctx)

    def test_fmt030_implicit_single_passes(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(helpers.segment("a")),
            )
        )
        assert report.observed["ranges"] == [[0, 9]]

    def test_fmt032_priority_and_all_problems(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        error = _assert_fails(
            *make_ctx(
                fmt032.InstructionPreWriteValidationCheck,
                helpers.payload(
                    helpers.segment("a", 5, 4),
                    helpers.segment("b", 0, "1"),
                    {"start_frame": 0, "end_frame": 1},
                ),
            ),
            "FMT_INSTRUCTION_FIELD_MISSING",
        )
        codes = {problem["code"] for problem in error.observed["problems"]}
        assert codes == {
            "FMT_INSTRUCTION_FIELD_MISSING",
            "FMT_INSTRUCTION_FRAME_NON_INT",
            "FMT_INSTRUCTION_INTERVAL_INVERTED",
        }

    def test_fmt032_is_writer_faithful_no_coverage(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        # The writer contract covers structure, types and inversion only;
        # coverage belongs to FMT-030 and FMT-031.
        _assert_passes(
            *make_ctx(
                fmt032.InstructionPreWriteValidationCheck,
                helpers.payload(helpers.segment("a", 3, 4)),
            )
        )

    def test_fail_report_via_framework_is_valid(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        """The impact of a defect is a dict, as failure descriptions need."""
        error = _assert_fails(
            *make_ctx(
                fmt029.InstructionIntervalOrderingCheck,
                helpers.payload(
                    helpers.segment("a", 0, 4), helpers.segment("b", 7, 5)
                ),
            ),
            "FMT_INSTRUCTION_INTERVAL_INVERTED",
        )
        assert error.impact == {
            "affected_segments": 1,
            "n_segments": 2,
            "ratio": 0.5,
        }


class TestMultiKey:
    KEYS = ("sub_instructions", COARSE, FINE)

    def test_default_param_is_sub_instructions(self) -> None:
        spec = fmt025.InstructionStructureCheck.params_spec()["properties"][
            "instruction_keys"
        ]
        assert spec["default"] == ["sub_instructions"]

    def test_explicit_default_equals_implicit(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        """Naming the default level explicitly changes nothing.

        The message, observed values and impact equal those obtained without
        the parameter.
        """
        implicit = _assert_fails(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(
                    helpers.segment("a", 0, 3), helpers.segment("b", 5, 9)
                ),
            ),
            "FMT_INSTRUCTION_COVERAGE_GAP",
        )
        explicit = _assert_fails(
            *make_ctx(
                fmt030.InstructionContinuousCoverageCheck,
                helpers.payload(
                    helpers.segment("a", 0, 3), helpers.segment("b", 5, 9)
                ),
                instruction_keys=["sub_instructions"],
            ),
            "FMT_INSTRUCTION_COVERAGE_GAP",
        )
        assert (implicit.message, implicit.observed, implicit.impact) == (
            explicit.message,
            explicit.observed,
            explicit.impact,
        )

    @pytest.mark.parametrize("cls", ALL_CHECKS)
    def test_all_levels_pass(
        self, cls: type[protocols.Operator], make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                cls, MULTI_LEVEL_PAYLOAD, instruction_keys=list(self.KEYS)
            )
        )
        assert report.observed["instruction_keys"] == list(self.KEYS)
        assert {
            key: entry["verdict"]
            for key, entry in report.observed["per_key"].items()
        } == dict.fromkeys(self.KEYS, "pass")

    def test_single_non_default_key(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt031.InstructionFinalFrameAlignmentCheck,
                MULTI_LEVEL_PAYLOAD,
                instruction_keys=[FINE],
            )
        )
        # A single level yields the plain report without per-level nesting.
        assert report.observed["last_end_frame"] == 9

    def test_fine_level_gap_fails_with_key(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        payload = dict(
            MULTI_LEVEL_PAYLOAD,
            **{
                FINE: [
                    helpers.segment("Pick up", 0, 3),
                    helpers.segment("Put down", 5, 9),
                ]
            },
        )
        op, ctx = make_ctx(
            fmt030.InstructionContinuousCoverageCheck,
            payload,
            instruction_keys=list(self.KEYS),
        )
        report = op.evaluate(ctx)
        assert (report.execution_status, report.verdict) == (
            "completed",
            "fail",
        )
        assert report.reason_code == "FMT_INSTRUCTION_COVERAGE_GAP"
        assert report.validate() == []
        assert FINE in report.summary
        assert len(report.failures) == 1 and report.failures[
            0
        ].summary.startswith(f"[{FINE}]")
        assert report.failures[0].observed["instruction_key"] == FINE
        assert report.failures[0].observed["breaks"][0]["kind"] == "gap"
        assert report.observed["per_key"][FINE]["verdict"] == "fail"
        assert (
            report.observed["per_key"]["sub_instructions"]["verdict"] == "pass"
        )

    def test_fail_beats_review(self, make_ctx: helpers.MakeContext) -> None:
        """A missing level plus an inverted level gives a failing report.

        The missing level alone would warn. Both failures carry the level
        prefix.
        """
        payload = {
            "sub_instructions": [helpers.segment("a", 0, 9)],
            FINE: [helpers.segment("a", 0, 4), helpers.segment("b", 7, 5)],
        }
        op, ctx = make_ctx(
            fmt029.InstructionIntervalOrderingCheck,
            payload,
            instruction_keys=["sub_instructions", COARSE, FINE],
        )
        report = op.evaluate(ctx)
        assert (
            report.verdict == "fail"
            and report.reason_code == "FMT_INSTRUCTION_INTERVAL_INVERTED"
        )
        assert {failure.reason_code for failure in report.failures} == {
            "FMT_INSTRUCTION_INTERVAL_INVERTED",
            "EVIDENCE_INSUFFICIENT",
        }
        assert all(
            failure.summary.startswith("[") for failure in report.failures
        )
        assert "2/3 levels did not pass" in report.summary
        assert report.validate() == []

    @pytest.mark.parametrize("cls", ALL_CHECKS)
    def test_missing_key_is_review(
        self, cls: type[protocols.Operator], make_ctx: helpers.MakeContext
    ) -> None:
        payload = {
            key: value
            for key, value in MULTI_LEVEL_PAYLOAD.items()
            if key != FINE
        }
        op, ctx = make_ctx(cls, payload, instruction_keys=list(self.KEYS))
        report = op.evaluate(ctx)
        assert (report.verdict, report.reason_code) == (
            "warn",
            "EVIDENCE_INSUFFICIENT",
        )
        assert report.validate() == []
        assert (
            report.failures[0].summary
            == f"[{FINE}] missing instruction level {FINE}"
        )
        assert report.observed["per_key"][COARSE]["verdict"] == "pass"

    def test_single_missing_key_raises_review(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt025.InstructionStructureCheck,
            helpers.payload(helpers.segment("a")),
            instruction_keys=[FINE],
        )
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            op.evaluate(ctx)
        assert str(exc_info.value) == f"missing instruction level {FINE}"
        assert exc_info.value.observed["available_keys"] == ["sub_instructions"]

    @pytest.mark.parametrize("cls", ALL_CHECKS)
    def test_missing_file_multi_key_keeps_behavior(
        self, cls: type[protocols.Operator], make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(cls, instruction_keys=list(self.KEYS))
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            op.evaluate(ctx)
        assert exc_info.value.reason_code == "MISSING_REQUIRED_ASSET"

    def test_structure_problem_names_level(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt025.InstructionStructureCheck,
            {"sub_instructions": [helpers.segment("a")], FINE: []},
            instruction_keys=["sub_instructions", FINE],
        )
        report = op.evaluate(ctx)
        assert report.verdict == "fail"
        assert report.failures[0].observed["problems"] == [
            f"{FINE} is an empty list"
        ]

    def test_fmt032_writer_contract_per_level(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        payload = {
            "sub_instructions": [helpers.segment("a", 0, 9)],
            FINE: [helpers.segment("a", 0, "4")],
        }
        op, ctx = make_ctx(
            fmt032.InstructionPreWriteValidationCheck,
            payload,
            instruction_keys=["sub_instructions", FINE],
        )
        report = op.evaluate(ctx)
        assert (report.verdict, report.reason_code) == (
            "fail",
            "FMT_INSTRUCTION_FRAME_NON_INT",
        )
        assert report.failures[0].summary.startswith(f"[{FINE}]")

    def test_corrupt_json_multi_key_fmt025_fails(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        op, ctx = make_ctx(
            fmt025.InstructionStructureCheck,
            raw="{bad",
            instruction_keys=list(self.KEYS),
        )
        report = op.evaluate(ctx)
        assert (report.verdict, report.reason_code) == (
            "fail",
            "FMT_INSTRUCTION_FIELD_MISSING",
        )

    def test_duplicate_keys_deduplicated(
        self, make_ctx: helpers.MakeContext
    ) -> None:
        report = _assert_passes(
            *make_ctx(
                fmt025.InstructionStructureCheck,
                MULTI_LEVEL_PAYLOAD,
                instruction_keys=[FINE, FINE, COARSE],
            )
        )
        assert report.observed["instruction_keys"] == [FINE, COARSE]

    def test_params_spec_rejects_empty_keys(self) -> None:
        spec = fmt030.InstructionContinuousCoverageCheck.params_spec()
        assert protocols.validate_params_against_spec(
            {"instruction_keys": []}, spec
        )
        assert not protocols.validate_params_against_spec(
            {"instruction_keys": [FINE]}, spec
        )

    def test_reference_camera_read_once(
        self, make_ctx: helpers.MakeContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The levels share one total frame count.

        The video metadata of the reference camera is read once per episode.
        """
        op, ctx = make_ctx(
            fmt031.InstructionFinalFrameAlignmentCheck,
            MULTI_LEVEL_PAYLOAD,
            instruction_keys=list(self.KEYS),
            reference_camera="cam_high",
        )
        calls = []
        monkeypatch.setattr(
            ctx.view,
            "video_info",
            lambda camera: calls.append(camera) or {"n_frames": 10},
        )
        report = _assert_passes(op, ctx)
        assert calls == ["cam_high"]
        assert report.observed["per_key"][FINE]["verdict"] == "pass"
