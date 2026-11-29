# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the report data model and its strict JSON output."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest

import audition
from audition import reporting
from audition.tools import testing


def make_pass_report() -> reporting.OperatorReport:
    """Returns a valid passing report."""
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary="all required assets exist and are readable",
    )


def make_fail_report(**overrides: Any) -> reporting.OperatorReport:
    """Returns a valid failing report, with `make` arguments overridden."""
    failure = reporting.FailureDescription(
        summary="camera cam_high has negative fx, violating the pinhole model",
        detail=(
            "measured fx -3.2 px, required > 0 px; affects the projection of"
            " all 1200 frames of this episode."
        ),
        reason_code="FOCAL_NON_POSITIVE",
        observed={"fx": {"value": -3.2, "unit": "px"}},
        thresholds={"fx": {"operator": ">", "value": 0, "unit": "px"}},
        impact={"affected_frames": 1200, "total_frames": 1200, "ratio": 1.0},
        suggestion="verify the calibration and re-check",
    )
    arguments: dict[str, Any] = {
        "execution_status": "completed",
        "verdict": "fail",
        "disposition": "rework",
        "reason_code": "FOCAL_NON_POSITIVE",
        "summary": (
            "camera cam_high has negative fx, violating the pinhole model"
        ),
        "failures": [failure],
    }
    arguments.update(overrides)
    return reporting.OperatorReport.make(**arguments)


class TestMaskEvidence:
    def test_valid_rle(self) -> None:
        mask = reporting.MaskEvidence(
            mask_id="m1",
            asset_id="camera.cam_high",
            domain="video_frame",
            timeline_id="camera.cam_high",
            time_base="clock_a@ns",
            length=1200,
            usage="defect",
            denominator_ref="full",
            rle=[[0, 9], [100, 119]],
            participates_in_gate=True,
        )
        assert mask.validate() == []

    def test_rle_overlap_and_bounds_rejected(self) -> None:
        mask = reporting.MaskEvidence(
            mask_id="m",
            asset_id="a",
            domain="state_frame",
            timeline_id="state",
            time_base="c@ns",
            length=100,
            usage="defect",
            denominator_ref="full",
            rle=[[10, 20], [15, 30], [90, 100]],
        )
        errors = mask.validate()
        # [15, 30] overlaps [10, 20].
        assert any("overlap" in error for error in errors)
        # [90, 100] is out of bounds: with length 100 the last index is 99.
        assert any("out of range" in error for error in errors)

    def test_only_defect_may_participate_in_gate(self) -> None:
        mask = reporting.MaskEvidence(
            mask_id="m",
            asset_id="a",
            domain="state_frame",
            timeline_id="state",
            time_base="c@ns",
            length=10,
            usage="sampling_exclusion",
            denominator_ref="full",
            rle=[[0, 4]],
            participates_in_gate=True,
        )
        assert any("gating" in error for error in mask.validate())


class TestOperatorReportValidate:
    def test_completed_needs_verdict(self) -> None:
        report = reporting.OperatorReport.make(
            execution_status="completed", summary="x"
        )
        assert any("verdict" in error for error in report.validate())

    def test_fail_requires_failures_and_reason_code(self) -> None:
        report = reporting.OperatorReport.make(
            execution_status="completed",
            verdict="fail",
            disposition="rework",
            summary="fx is negative",
        )
        errors = report.validate()
        assert any("failure" in error for error in errors)
        assert any("reason_code" in error for error in errors)

    def test_error_requires_error_dict(self) -> None:
        report = reporting.OperatorReport.make(
            execution_status="error",
            summary="decoding failed",
            reason_code="INFRASTRUCTURE",
        )
        assert any("error" in error for error in report.validate())

    def test_skipped_must_not_have_verdict(self) -> None:
        report = reporting.OperatorReport.make(
            execution_status="skipped",
            verdict="pass",
            reason_code="CONVERSION_FAILED",
            summary="conversion failed; not run",
        )
        assert any("verdict" in error for error in report.validate())

    def test_valid_pass_and_fail_reports(self) -> None:
        assert make_pass_report().validate() == []
        assert make_fail_report().validate() == []


class TestStrictJson:
    def test_sanitize_nan_inf(self) -> None:
        out = reporting.sanitize_json(
            {"fx": float("nan"), "fy": float("inf"), "ok": 1.5}
        )
        assert out["fx"] == {"value": None, "value_kind": "nan"}
        assert out["fy"] == {"value": None, "value_kind": "inf"}
        assert out["ok"] == 1.5

    def test_sanitize_numpy_float32_nan_inf(self) -> None:
        # np.float32 is not a subclass of float. Operators often take such
        # values from single-precision tensors, and a bare NaN or infinity
        # must not get through to the strict JSON output.
        out = reporting.sanitize_json(
            {
                "fx": np.float32("nan"),
                "fy": np.float32("inf"),
                "ok": np.float32(1.5),
            }
        )
        assert out["fx"] == {"value": None, "value_kind": "nan"}
        assert out["fy"] == {"value": None, "value_kind": "inf"}
        assert out["ok"] == 1.5

    def test_sanitize_numpy_integer_passes_through(self) -> None:
        out = reporting.sanitize_json({"n": np.int64(3)})
        assert out["n"] == 3

    def test_fail_report_with_nan_serializes_strictly(self) -> None:
        report = make_fail_report()
        report.observed = {"ratio": float("nan")}
        data = report.to_json_dict()
        # Serialisation must not raise.
        json.dumps(data, allow_nan=False)
        assert data["observed"]["ratio"] == {"value": None, "value_kind": "nan"}

    def test_conversion_report_serializes(self) -> None:
        conversion = reporting.ConversionReport(
            episode_id="e1",
            converter={"converter_id": "c", "version": "1"},
            params={"preset": "x"},
            execution_status="completed",
        )
        json.dumps(conversion.to_json_dict(), allow_nan=False)


def test_operator_report_warnings_roundtrip_and_counts() -> None:
    """A passing result may carry warnings without changing its verdict.

    The warnings are written to JSON and counted under `counts["warned"]`.
    """
    warnings = [
        {
            "code": "EXT_UNIT_UNDECLARED",
            "message": "5 signals declare no unit",
            "signals": ["a"],
        }
    ]
    report = reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        summary="passed with warnings",
        warnings=warnings,
    )
    assert report.validate() == []
    data = report.to_json_dict()
    assert data["warnings"] == warnings
    assert reporting.OperatorReport.from_json_dict(data).warnings == warnings
    counts = reporting.build_counts(
        [
            report,
            reporting.OperatorReport.make(
                execution_status="completed", verdict="pass", summary="passed"
            ),
        ]
    )
    assert counts["warned"] == 1 and counts["pass"] == 2


def test_operator_report_warning_requires_code_and_message() -> None:
    report = reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        summary="x",
        warnings=[{"message": "missing code"}],
    )
    assert any("warning" in error for error in report.validate())


def test_run_summary_lists_operator_warnings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run summary lists the warnings of every instance.

    They are also counted under `counts["warned"]`, and the overall status
    is unaffected.
    """
    testing.install_fake_entry_points(
        monkeypatch,
        operators={"warn": ("tests.fixtures.demo_plugins", "DemoWarnCheck")},
    )
    run_report = audition.inspect(
        str(testing.make_mbdf_root(tmp_path / "d", n_episodes=1)),
        ops=["DEMO-WARN"],
    )
    assert run_report.summary["overall_status"] == "pass"
    assert run_report.summary["counts"]["warned"] == 1
    warning = run_report.summary["warnings"][0]
    assert warning["code"] == "DEMO_WARNING"
    assert warning["operator_id"] == "DEMO-WARN"
    assert run_report.to_json_dict()["summary"]["warnings"][0]["message"]
