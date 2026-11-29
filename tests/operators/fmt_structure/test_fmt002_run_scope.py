# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the run-scoped FMT-002 check.

Covers the verdict logic on synthetic manifests and end-to-end execution
through the runner, where the result is recorded in the preflight section of
the run report.
"""

import pathlib
import sys
from typing import Any

import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.formats import inputs as inputs_lib
from audition.operators.fmt_structure import fmt002
from audition.quality import plan as plan_lib
from audition.quality import runner
from audition.tools import testing
from tests.operators.fmt_structure import helpers

OPERATOR_ENTRY_POINTS = {
    "fmt002": (
        "audition.operators.fmt_structure.fmt002",
        "EpisodeMatchUniquenessCheck",
    )
}


def manifest_entry(
    input_id: str,
    episode_id: str,
    uri: str | pathlib.Path,
    fmt: str = "mcap",
    digest: str = "d",
) -> dict[str, str]:
    return {
        "input_id": input_id,
        "episode_id": episode_id,
        "uri": str(uri),
        "format": fmt,
        "input_digest": digest,
    }


def evaluate(
    params: dict[str, Any],
    manifest: list[dict],
    inputs: list[Any] | None = None,
) -> reporting.OperatorReport:
    return fmt002.EpisodeMatchUniquenessCheck(params).evaluate(
        helpers.make_run_ctx(params, manifest, inputs)
    )


class TestUnit:
    def test_contract(self):
        testing.assert_valid_operator(fmt002.EpisodeMatchUniquenessCheck)
        assert fmt002.EpisodeMatchUniquenessCheck.scope == "run"
        assert fmt002.EpisodeMatchUniquenessCheck.stage == "pre_convert"
        assert set(fmt002.EpisodeMatchUniquenessCheck.supported_formats) == {
            "mbdf",
            "mcap",
            "lerobot",
        }

    def test_unique_pass(self):
        report = evaluate(
            {},
            [
                manifest_entry("a", "a", "/d/a.mcap"),
                manifest_entry("b", "b", "/d/b.mcap"),
            ],
        )
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        # An unambiguous manifest must not open any container.
        assert report.observed["summary_probes"] == 0
        assert report.validate() == []

    def test_empty_not_applicable(self):
        report = fmt002.EpisodeMatchUniquenessCheck({}).evaluate(
            protocols.EvaluationContext(params={}, run=None)
        )
        assert report.execution_status == "not_applicable"
        assert evaluate({}, []).execution_status == "not_applicable"

    def test_inputs_fallback(self):
        inputs = [
            inputs_lib.EpisodeInput(
                input_id="a", episode_id="x", uri="/d/a", format="mbdf"
            ),
            inputs_lib.EpisodeInput(
                input_id="b", episode_id="x", uri="/d/b", format="mbdf"
            ),
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate({}, [], inputs)
        assert excinfo.value.reason_code == "FMT_EPISODE_MATCH_NON_UNIQUE"

    def test_duplicate_non_mcap_by_digest(self):
        manifest = [
            manifest_entry("a", "x", "/d/a", "mbdf", "h1"),
            manifest_entry("b", "x", "/d/b", "mbdf", "h1"),
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate({}, manifest)
        collision = excinfo.value.observed["non_unique"][0]
        assert collision["kind"] == "duplicate_copy"
        assert collision["group"] == {"episode_id": "x"}
        manifest[1]["input_digest"] = "h2"
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate({}, manifest)
        assert excinfo.value.observed["non_unique"][0]["kind"] == "id_collision"

    def test_multi_source(self):
        manifest = [
            manifest_entry("a", "x", "/d/x.mcap", "mcap"),
            manifest_entry("b", "x", "/e/x", "lerobot"),
        ]
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate({}, manifest)
        assert excinfo.value.observed["non_unique"][0]["kind"] == "multi_source"
        # Grouped by (episode_id, format), each source is unique.
        assert (
            evaluate({"group_keys": ["episode_id", "format"]}, manifest).verdict
            == "pass"
        )

    def test_enforce_false_records_only(self):
        manifest = [
            manifest_entry("a", "x", "/d/a", "mbdf"),
            manifest_entry("b", "x", "/d/b", "mbdf"),
        ]
        report = evaluate({"enforce_single_match": False}, manifest)
        assert report.verdict == "pass"
        assert len(report.observed["non_unique"]) == 1

    def test_filename_fallback_and_unbound(self):
        manifest = [
            manifest_entry("a", "", "/d/ep1.mcap"),
            manifest_entry("b", "", "/e/ep1.mcap"),
        ]
        # An empty episode_id falls back to the file stem.
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate({}, manifest)
        assert excinfo.value.observed["non_unique"][0]["group"] == {
            "episode_id": "ep1"
        }
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate(
                {"group_keys": ["episode_id", "session"]},
                [manifest_entry("a", "a", "/d/a.mcap")],
            )
        assert excinfo.value.reason_code == "FMT_EPISODE_KEY_UNBOUND"
        assert excinfo.value.observed["unbound"][0]["unbound_keys"] == [
            "session"
        ]

    def test_path_keys(self):
        manifest = [
            manifest_entry("a", "x", "/s1/x.mcap"),
            manifest_entry("b", "x", "/s2/x.mcap"),
        ]
        assert (
            evaluate({"group_keys": ["episode_id", "parent"]}, manifest).verdict
            == "pass"
        )
        with pytest.raises(status.DataDefectError):
            evaluate({"group_keys": ["name"]}, manifest)

    def test_mcap_same_name_duplicate_copy(self, tmp_path):
        (tmp_path / "s1").mkdir()
        (tmp_path / "s2").mkdir()
        first = helpers.write_raw_mcap(tmp_path / "s1" / "ep.mcap")
        second = helpers.write_raw_mcap(tmp_path / "s2" / "ep.mcap")
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate(
                {},
                [
                    manifest_entry("s1/ep", "ep", first, digest="1"),
                    manifest_entry("s2/ep", "ep", second, digest="2"),
                ],
            )
        assert (
            excinfo.value.observed["non_unique"][0]["kind"] == "duplicate_copy"
        )
        # The summaries are read only because the group is ambiguous.
        assert excinfo.value.observed["summary_probes"] == 2

    def test_mcap_same_name_different_content(self, tmp_path):
        (tmp_path / "s1").mkdir()
        (tmp_path / "s2").mkdir()
        first = helpers.write_raw_mcap(tmp_path / "s1" / "ep.mcap", n=3)
        second = helpers.write_raw_mcap(
            tmp_path / "s2" / "ep.mcap", n=4, t0=100
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate(
                {},
                [
                    manifest_entry("s1/ep", "ep", first, digest="1"),
                    manifest_entry("s2/ep", "ep", second, digest="2"),
                ],
            )
        assert excinfo.value.observed["non_unique"][0]["kind"] == "id_collision"

    def test_mcap_metadata_disambiguates(self, tmp_path):
        (tmp_path / "s1").mkdir()
        (tmp_path / "s2").mkdir()
        first = helpers.write_raw_mcap(
            tmp_path / "s1" / "ep.mcap", metadata={"episode_id": "E1"}
        )
        second = helpers.write_raw_mcap(
            tmp_path / "s2" / "ep.mcap", metadata={"episode_id": "E2"}
        )
        report = evaluate(
            {},
            [
                manifest_entry("s1/ep", "ep", first),
                manifest_entry("s2/ep", "ep", second),
            ],
        )
        assert report.verdict == "pass"
        assert report.observed["summary_probes"] == 2
        # Metadata that declares the same identifier keeps the group
        # non-unique.
        same_id = helpers.write_raw_mcap(
            tmp_path / "s2" / "ep.mcap", metadata={"episode_id": "E1"}
        )
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate(
                {},
                [
                    manifest_entry("s1/ep", "ep", first),
                    manifest_entry("s2/ep", "ep", same_id),
                ],
            )
        assert excinfo.value.observed["non_unique"][0][
            "metadata_episode_ids"
        ] == ["E1", "E1"]

    def test_mcap_corrupt_probe_not_crash(self, tmp_path):
        (tmp_path / "s1").mkdir()
        (tmp_path / "s2").mkdir()
        corrupt = tmp_path / "s1" / "ep.mcap"
        corrupt.write_bytes(b"garbage")
        intact = helpers.write_raw_mcap(tmp_path / "s2" / "ep.mcap")
        with pytest.raises(status.DataDefectError) as excinfo:
            evaluate(
                {},
                [
                    manifest_entry("s1/ep", "ep", corrupt, digest="1"),
                    manifest_entry("s2/ep", "ep", intact, digest="2"),
                ],
            )
        assert excinfo.value.observed["non_unique"][0]["kind"] == "id_collision"

    def test_mcap_lib_missing(self, tmp_path, monkeypatch):
        (tmp_path / "s1").mkdir()
        (tmp_path / "s2").mkdir()
        first = helpers.write_raw_mcap(tmp_path / "s1" / "ep.mcap")
        second = helpers.write_raw_mcap(tmp_path / "s2" / "ep.mcap")
        monkeypatch.setitem(sys.modules, "mcap.reader", None)
        with pytest.raises(status.DependencyMissingError):
            evaluate(
                {},
                [
                    manifest_entry("s1/ep", "ep", first),
                    manifest_entry("s2/ep", "ep", second),
                ],
            )


def _plan(**params: Any) -> plan_lib.InspectionPlan:
    return plan_lib.InspectionPlan(
        plan_id="fmt002",
        version="1.0",
        operators=[
            plan_lib.PlannedOperator(
                instance_id="fmt002", operator_id="FMT-002", params=params
            )
        ],
    )


class TestRunnerEndToEnd:
    def test_duplicate_mbdf_ids_in_preflight(self, tmp_path, monkeypatch):
        testing.install_fake_entry_points(
            monkeypatch, operators=OPERATOR_ENTRY_POINTS
        )
        # Both episodes carry the same episode_id.
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        report = runner.Runner(plan=_plan()).run(str(root))
        assert len(report.preflight) == 1
        result = report.preflight[0]
        assert (result.instance_id, result.scope) == ("fmt002", "run")
        assert (result.execution_status, result.verdict) == (
            "completed",
            "fail",
        )
        assert result.reason_code == "FMT_EPISODE_MATCH_NON_UNIQUE"
        assert result.failures and result.failures[0].observed["non_unique"][0][
            "kind"
        ] in ("duplicate_copy", "id_collision")
        assert report.summary["overall_status"] == "fail"
        # The run-scoped instance must not be repeated in per-episode results.
        assert all(
            operator_report.instance_id != "fmt002"
            for episode in report.episodes
            for operator_report in episode.operators
        )

    def test_unique_mbdf_ids_pass(self, tmp_path, monkeypatch):
        testing.install_fake_entry_points(
            monkeypatch, operators=OPERATOR_ENTRY_POINTS
        )
        root = tmp_path / "data"
        testing.make_mbdf_episode(root / "a", episode_id="ep-a")
        testing.make_mbdf_episode(root / "b", episode_id="ep-b")
        report = runner.Runner(plan=_plan()).run(str(root))
        result = report.preflight[0]
        assert (result.execution_status, result.verdict) == (
            "completed",
            "pass",
        )
        assert result.observed["inputs"] == 2

    def test_group_keys_param_reaches_operator(self, tmp_path, monkeypatch):
        testing.install_fake_entry_points(
            monkeypatch, operators=OPERATOR_ENTRY_POINTS
        )
        root = testing.make_mbdf_root(tmp_path / "data", n_episodes=2)
        report = runner.Runner(
            plan=_plan(group_keys=["episode_id", "input_id"])
        ).run(str(root))
        assert report.preflight[0].verdict == "pass"

    def test_mcap_directory_filenames_unique(self, tmp_path, monkeypatch):
        testing.install_fake_entry_points(
            monkeypatch,
            operators=OPERATOR_ENTRY_POINTS,
            converters={
                "mcap": ("audition.converters.mcap.converter", "McapConverter")
            },
        )
        root = tmp_path / "mcaps"
        root.mkdir()
        helpers.write_raw_mcap(root / "ep_001.mcap")
        helpers.write_raw_mcap(root / "ep_002.mcap")
        report = runner.Runner(plan=_plan()).run(str(root), format="mcap")
        result = report.preflight[0]
        assert result.verdict == "pass"
        # Unambiguous file names must not trigger any summary read.
        assert result.observed["summary_probes"] == 0
