# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-034, written artifacts versus the artifact list."""

import pathlib
from typing import Any

import pytest

from audition import reporting
from audition import status
from audition.formats import inputs
from audition.operators.fmt_artifact import fmt017
from audition.operators.fmt_artifact import fmt034
from audition.tools import testing
from tests.operators.fmt_artifact import fmtartifact_helpers

CODE = "FMT_ARTIFACT_MISSING_ON_DISK"


def _run(
    ep: pathlib.Path,
    params: dict[str, Any] | None = None,
    conv: reporting.ConversionReport | None = None,
) -> reporting.OperatorReport:
    ctx = fmtartifact_helpers.make_ctx(ep, params, conv)
    return fmt034.WrittenArtifactExistenceAudit(ctx.params).evaluate(ctx)


def _kinds(
    excinfo: pytest.ExceptionInfo[status.AuditionError],
) -> set[tuple[str, str | None]]:
    return {
        (problem["kind"], problem["path"])
        for problem in excinfo.value.observed["problems"]
    }


def test_contract() -> None:
    assert fmt034.WrittenArtifactExistenceAudit.operator_id == "FMT-034"
    assert fmt034.WrittenArtifactExistenceAudit.stage == "post_convert"
    spec = fmt034.WrittenArtifactExistenceAudit.params_spec()
    assert spec["properties"]["required_artifacts"]["default"] == [
        "meta.json",
        "state.pt",
    ]
    testing.assert_valid_operator(fmt034.WrittenArtifactExistenceAudit)
    # The audit must still run and report when state.pt is missing, so it
    # declares no signals.
    assert fmt034.WrittenArtifactExistenceAudit({}).requirements().signals == ()


def test_pass_with_manifest(ep: pathlib.Path) -> None:
    report = _run(ep, conv=fmtartifact_helpers.conversion(ep))
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    assert report.validate() == []
    assert report.observed["manifest_audit"] == "verified"
    assert report.observed["declared_artifacts"] >= 3


def test_native_mbdf_without_conversion_checks_required_only(
    ep: pathlib.Path,
) -> None:
    report = _run(ep)
    assert report.verdict == "pass"
    assert report.observed["manifest_audit"] == "skipped_no_conversion_report"


def test_native_mbdf_missing_required(ep: pathlib.Path) -> None:
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        _run(
            ep, params={"required_artifacts": ["meta.json", "instruction.json"]}
        )
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"
    assert _kinds(excinfo) == {("required_missing", "instruction.json")}


def test_declared_artifact_missing(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    (ep / "camera.pt").unlink()
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        _run(ep, conv=conv)
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"
    assert ("missing", "camera.pt") in _kinds(excinfo)


def test_size_mismatch(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    with (ep / "meta.json").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep, conv=conv)
    assert ("size_mismatch", "meta.json") in _kinds(excinfo)


def test_sha256_mismatch_same_size(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    path = ep / "meta.json"
    data = bytearray(path.read_bytes())
    data[-2] = ord(" ") if data[-2] != ord(" ") else ord("\n")
    path.write_bytes(bytes(data))
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep, conv=conv)
    assert _kinds(excinfo) == {("sha256_mismatch", "meta.json")}
    # Without the checksum only presence and size are compared.
    assert (
        _run(ep, params={"verify_checksum": False}, conv=conv).verdict == "pass"
    )


def test_required_missing_with_manifest(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    (ep / "state.pt").unlink()
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        _run(ep, conv=conv)
    assert {
        ("required_missing", "state.pt"),
        ("missing", "state.pt"),
    } <= _kinds(excinfo)


def test_malformed_and_escaping_entries_are_structured(
    ep: pathlib.Path,
) -> None:
    conv = fmtartifact_helpers.conversion(
        ep,
        artifacts=[
            "junk",
            {"size": 1},
            {"path": "../outside.bin", "size": 1, "sha256": "x"},
            {"path": "meta.json", "size": None, "sha256": None},
        ],
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep, conv=conv)
    kinds = [problem["kind"] for problem in excinfo.value.observed["problems"]]
    assert kinds == ["malformed_entry", "malformed_entry", "path_escapes_root"]


def test_directory_in_place_of_file(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    (ep / "state.pt").unlink()
    (ep / "state.pt").mkdir()
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        _run(ep, conv=conv)
    assert ("missing", "state.pt") in _kinds(excinfo)


def test_empty_manifest_passes_on_required(ep: pathlib.Path) -> None:
    report = _run(ep, conv=fmtartifact_helpers.conversion(ep, artifacts=[]))
    assert report.verdict == "pass"
    assert report.observed["declared_artifacts"] == 0


def test_required_path_escaping_root_is_invalid(ep: pathlib.Path) -> None:
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep, params={"required_artifacts": ["../meta.json"]})
    assert excinfo.value.reason_code == CODE
    assert _kinds(excinfo) == {("path_escapes_root", "../meta.json")}


def test_nested_artifact_path_and_bad_size_type(ep: pathlib.Path) -> None:
    (ep / "timestamps").mkdir()
    (ep / "timestamps" / "main.json").write_text("[0, 1]", encoding="utf-8")
    conv = fmtartifact_helpers.conversion(ep)
    assert any(
        artifact["path"] == "timestamps/main.json"
        for artifact in conv.artifacts
    )
    assert _run(ep, conv=conv).verdict == "pass"
    # A size of the wrong type is not compared, so the audit does not
    # crash; the SHA-256 digest is still verified.
    conv.artifacts[0]["size"] = "big"
    assert _run(ep, conv=conv).verdict == "pass"


def test_end_to_end_with_fake_converter_manifest(
    tmp_path: pathlib.Path,
) -> None:
    """The audits classify artifacts written by the reference converter.

    The artifact list comes from a real conversion instead of a handwritten
    one, so its shape is the one the audits meet in production.
    """
    src = tmp_path / "src"
    src.mkdir()
    (src / "data.fake").write_text("x", encoding="utf-8")
    out = tmp_path / "out"
    report = testing.FakeFmtConverter().convert(
        inputs.EpisodeInput(
            input_id="i", episode_id="ep", uri=str(src), format="fakefmt"
        ),
        out,
        {},
    )
    for cls, expected in (
        (fmt017.PtKeyUniquenessAudit, ("completed", "pass")),
        (fmt034.WrittenArtifactExistenceAudit, ("completed", "pass")),
    ):
        ctx = fmtartifact_helpers.make_ctx(out, {}, report)
        result = cls(ctx.params).evaluate(ctx)
        assert (result.execution_status, result.verdict) == expected
    (out / "data.txt").unlink()
    ctx = fmtartifact_helpers.make_ctx(out, {}, report)
    with pytest.raises(status.EvidenceInsufficientError) as excinfo:
        fmt034.WrittenArtifactExistenceAudit(ctx.params).evaluate(ctx)
    assert _kinds(excinfo) == {("missing", "data.txt")}
