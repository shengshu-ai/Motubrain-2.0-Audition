# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the `audition` command line."""

import json
import pathlib

import pytest

from audition import cli
from audition import reporting
from audition.tools import testing

_CAMERA_PARAMS = ["--ops", "FLT-001"]


def _mbdf_root(tmp_path: pathlib.Path) -> pathlib.Path:
    return testing.make_mbdf_root(tmp_path / "data", n_episodes=2, n_frames=40)


def _result(
    operator_id: str, subject: str, **fields
) -> reporting.OperatorReport:
    return reporting.OperatorReport(
        instance_id=operator_id.lower(),
        operator_id=operator_id,
        subject_id=subject,
        execution_status="completed",
        **fields,
    )


def _report(results, overall: str) -> reporting.RunReport:
    episodes = [
        reporting.EpisodeReport(
            input_id=subject,
            episode_id=subject,
            uri="",
            input_format="mbdf",
            input_digest="",
            mbdf_uri=None,
            conversion=None,
            operators=[r for r in results if r.subject_id == subject],
            summary={},
        )
        for subject in sorted({r.subject_id for r in results})
    ]
    return reporting.RunReport(
        run_id="qc-test",
        episodes=episodes,
        summary={
            "overall_status": overall,
            "counts": {"planned": len(results)},
        },
    )


@pytest.mark.parametrize("command", ["inspect", "profile"])
def test_missing_source_is_reported_as_such(command, capsys) -> None:
    assert cli.main([command, "/no/such/dataset"]) == 2
    captured = capsys.readouterr()
    assert "input path does not exist: /no/such/dataset" in captured.err
    assert "variant" not in captured.err


def test_missing_source_with_declared_format(capsys) -> None:
    code = cli.main(["inspect", "/no/such/dataset", "--format", "lerobot"])
    assert code == 2
    assert "input path does not exist" in capsys.readouterr().err


def test_unrecognised_directory_names_the_format_problem(
    tmp_path, capsys
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["inspect", str(empty)]) == 2
    assert "cannot recognize input format" in capsys.readouterr().err


def test_unreadable_convert_params_is_a_usage_error(tmp_path, capsys) -> None:
    root = _mbdf_root(tmp_path)
    missing = tmp_path / "nope.yaml"
    code = cli.main(["inspect", str(root), "--convert-params", str(missing)])
    assert code == 2
    assert f"cannot read {missing}" in capsys.readouterr().err

    broken = tmp_path / "broken.yaml"
    broken.write_text("a: [1\n", encoding="utf-8")
    code = cli.main(["inspect", str(root), "--convert-params", str(broken)])
    assert code == 2
    assert "is not valid YAML/JSON" in capsys.readouterr().err


def test_report_directory_is_checked_before_the_run(
    tmp_path, capsys, monkeypatch
) -> None:
    root = _mbdf_root(tmp_path)

    def fail(*args, **kwargs):
        raise AssertionError("the inspection must not start")

    monkeypatch.setattr(cli.api, "inspect", fail)
    target = tmp_path / "missing_dir" / "report.json"
    code = cli.main(["inspect", str(root), "--report", str(target)])
    assert code == 2
    error = capsys.readouterr().err
    assert "--report" in error and "does not exist" in error


def test_inspect_writes_report_and_exit_status(tmp_path, capsys) -> None:
    root = _mbdf_root(tmp_path)
    target = tmp_path / "report.json"
    code = cli.main(
        ["inspect", str(root), *_CAMERA_PARAMS, "--report", str(target)]
    )
    assert code == 0
    assert "overall status : pass" in capsys.readouterr().out
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["summary"]["overall_status"] == "pass"


def test_summary_groups_repeated_findings() -> None:
    results = [
        _result(
            "FLT-007",
            f"episode_{index:06d}",
            verdict="warn",
            summary="no workspace distance constraint declared",
        )
        for index in range(3)
    ]
    results.append(
        _result(
            "FMT-031",
            "episode_000001",
            verdict="fail",
            summary="last instruction segment ends early",
        )
    )
    text = cli.format_summary(_report(results, "fail"))
    findings = text.split("findings (failures first):")[1].splitlines()
    listed = [line for line in findings if line.strip()]
    assert len(listed) == 2
    assert listed[0].startswith("  [fail ] FMT-031 episode_000001:")
    assert "FLT-007 3 results, first episode_000000" in listed[1]
    assert "why incomplete" not in text


def test_summary_counts_measurement_separately() -> None:
    measurement = _result(
        "FLT-004",
        "episode_000000",
        result_kind="measurement",
        summary="Stillness measured",
        disposition="pending",
    )
    text = cli.format_summary(_report([measurement], "incomplete"))
    lines = text.splitlines()
    header = next(
        line.split()[1:] for line in lines if line.startswith("operator ")
    )
    values = next(
        line.split()[1:] for line in lines if line.startswith("FLT-004 ")
    )
    counts = dict(zip(header, values, strict=True))
    assert counts["pass"] == "-"
    assert counts["measured"] == "1"


def test_summary_explains_an_incomplete_run() -> None:
    results = [
        _result("FLT-001", "episode_000000", verdict="pass"),
        _result(
            "FLT-007",
            "episode_000000",
            verdict="warn",
            verification_status="unverified",
            summary="no workspace distance constraint declared",
        ),
        _result(
            "FMT-031",
            "episode_000000",
            verdict="warn",
            verification_status="unverified",
            required=False,
            summary="optional check",
        ),
    ]
    text = cli.format_summary(_report(results, "incomplete"))
    explanation = text.split("why incomplete:")[1]
    assert "1 required result(s) are not fully verified" in explanation
    assert "FLT-007" in explanation and "unverified" in explanation
    assert "no workspace distance constraint declared" in explanation
    # Optional and completely verified checks do not hold the status back.
    assert "FMT-031" not in explanation and "FLT-001" not in explanation
    assert "audition profile SOURCE -o profile.yaml" in explanation.replace(
        "\n ", ""
    ).replace("  ", " ")


def test_incomplete_explanation_lists_errors_before_skips() -> None:
    hint = "torch is required (pip install ss-audition[torch])"
    results = [
        reporting.OperatorReport(
            instance_id="cam-001",
            operator_id="CAM-001",
            subject_id="episode_000000",
            execution_status="skipped",
            summary="conversion failed, skipping cam-001",
        ),
        reporting.OperatorReport(
            instance_id="conversion",
            operator_id="CONVERSION",
            subject_id="episode_000000",
            execution_status="error",
            summary="conversion failed; no MBDF produced: " + "x" * 80 + hint,
            error={"type": "E", "kind": "infrastructure", "message": hint},
        ),
    ]
    text = cli.format_summary(_report(results, "incomplete"))
    explanation = text.split("why incomplete:")[1]
    assert explanation.index("CONVERSION") < explanation.index("CAM-001")
    # The remedy at the end of a long error message is not cut off.
    assert hint in explanation
