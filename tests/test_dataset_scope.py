# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_dataset_scope.py
"""Tests for dataset-scope checks.

map runs with each episode, the main process reduces as a stream, and
finalize runs once after all episodes.
"""

from __future__ import annotations

import json

import pytest

from audition.protocols import Operator
from audition.protocols import validate_operator_class
from audition.quality.runner import Runner
from audition.reporting import RunReport
from audition.status import PlanResolutionError
from audition.tools.testing import install_fake_entry_points
from audition.tools.testing import make_mbdf_root
from tests.fixtures.demo_plugins import DemoDatasetDupCheck

DS = "DEMO-DS-001"
PARTIAL_KEYS = {
    "instance_id",
    "operator_id",
    "input_id",
    "episode_id",
    "input_digest",
    "map_status",
    "reason_code",
    "message",
    "data",
}


@pytest.fixture(autouse=True)
def _plugins(monkeypatch):
    install_fake_entry_points(
        monkeypatch,
        operators={
            "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
            "demods": ("tests.fixtures.demo_plugins", "DemoDatasetDupCheck"),
        },
    )
    DemoDatasetDupCheck.reduce_log.clear()


def _run(root, params=None, *, resume_from=None, input_format=None, **kw):
    return Runner(ops=["FLT-001", DS], params={DS: params or {}}, **kw).run(
        str(root), resume_from=resume_from, format=input_format
    )


class TestProtocol:
    def test_validate_dataset_class(self):
        assert validate_operator_class(DemoDatasetDupCheck) == []

    def test_dataset_scope_requires_dataset_operator(self):
        class Bad(Operator):
            operator_id = "X"
            variant_id = "mbdf"
            version = "0"
            supported_formats = ("mbdf",)
            scope = "dataset"

            def evaluate(self, ctx):  # pragma: no cover
                raise AssertionError

        assert any("DatasetOperator" in e for e in validate_operator_class(Bad))

    def test_dataset_operator_must_keep_scope(self):
        class Bad(DemoDatasetDupCheck):
            scope = "episode"

        assert any("dataset" in e for e in validate_operator_class(Bad))

    def test_discover_reports_scope(self):
        from audition.quality.registry import discover_operators

        info = next(i for i in discover_operators() if i.operator_id == DS)
        assert info.scope == "dataset"


class TestRun:
    def test_dataset_report_and_counts(self, tmp_path):
        root = make_mbdf_root(
            tmp_path / "d", n_episodes=3
        )  # the first two episodes share an episode_id
        rr = _run(root)
        assert len(rr.dataset_checks) == 1
        r = rr.dataset_checks[0]
        assert r.scope == "dataset" and r.subject_id == rr.dataset_id == str(
            root
        )
        assert r.instance_id == "demo-ds-001" and r.operator_id == DS
        assert r.run_id == rr.run_id and r.operator_version == "0.1.0"
        assert r.verdict == "fail"
        # map does not count as an episode planned result.
        for ep in rr.episodes:
            assert ep.summary["counts"]["planned"] == 1
            assert all(o.scope == "episode" for o in ep.operators)
        # Dataset results count in the run counts and overall_status.
        assert rr.summary["counts"]["planned"] == 3 + 1
        assert rr.summary["counts"]["fail"] == 1
        assert rr.summary["overall_status"] == "fail"
        cov = r.details["map_coverage"]
        assert cov["expected"] == 3 and cov["completed"] == 3
        # The report serializes to strict JSON and rebuilds.
        js = rr.to_json_dict()
        json.dumps(js, allow_nan=False)
        assert RunReport.from_json_dict(js).dataset_checks[0].scope == "dataset"

    def test_pass_and_streaming_reduce(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        rr = _run(root, {"key": "input_id"})
        assert rr.dataset_checks[0].verdict == "pass"
        assert rr.summary["overall_status"] == "pass"
        log = DemoDatasetDupCheck.reduce_log
        assert len(log) == 3
        assert all(set(p) == PARTIAL_KEYS for p in log)
        assert {p["input_id"] for p in log} == {"ep_000", "ep_001", "ep_002"}
        assert all(
            p["map_status"] == "completed" and p["input_digest"] for p in log
        )

    def test_map_error_makes_error(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        rr = _run(root, {"key": "input_id", "raise_inputs": ["ep_001"]})
        r = rr.dataset_checks[0]
        assert r.execution_status == "error"
        assert r.reason_code == "DATASET_MAP_INCOMPLETE"
        cov = r.details["map_coverage"]
        assert cov["error"] == 1
        assert cov["incomplete_inputs"][0]["input_id"] == "ep_001"
        assert "RuntimeError" in cov["incomplete_inputs"][0]["reason_code"]
        assert rr.summary["overall_status"] == "incomplete"
        # The episodes themselves are unaffected.
        assert all(ep.summary["overall_status"] == "pass" for ep in rr.episodes)

    def test_bad_partial_is_error(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        rr = _run(root, {"key": "input_id", "bad_partial_inputs": ["ep_000"]})
        assert rr.dataset_checks[0].execution_status == "error"

    def test_map_fail_keeps_fail(self, tmp_path):
        # A real defect found on incomplete input keeps fail and is marked
        # incomplete.
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        rr = _run(root, {"raise_inputs": ["ep_002"]})
        r = rr.dataset_checks[0]
        assert r.verdict == "fail"
        assert r.details["map_coverage"]["error"] == 1

    def test_insufficient_evidence_downgrades_pass_to_review(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        rr = _run(root, {"key": "input_id", "insufficient_inputs": ["ep_000"]})
        r = rr.dataset_checks[0]
        assert r.execution_status == "completed" and r.verdict == "warn"
        assert r.reason_code == "DATASET_EVIDENCE_INCOMPLETE"
        assert r.failures and r.validate() == []
        assert r.details["map_coverage"]["skipped"] == 1
        assert r.details["original_report"]["verdict"] == "pass"

    def test_missing_view_recorded(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        (
            root / "ep_001" / "meta.json"
        ).unlink()  # broken skeleton: no usable view
        rr = _run(root, {"key": "input_id"})
        r = rr.dataset_checks[0]
        assert r.verdict == "warn"
        inc = r.details["map_coverage"]["incomplete_inputs"]
        assert inc[0]["input_id"] == "ep_001"
        assert inc[0]["map_status"] == "skipped"
        assert inc[0]["reason_code"] == "DEPENDENCY_UNSATISFIED"

    def test_finalize_exception_is_error(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        rr = _run(root, {"key": "input_id", "finalize_raises": True})
        r = rr.dataset_checks[0]
        assert r.execution_status == "error" and r.scope == "dataset"

    def test_reconcile_missing_dataset_result(self, tmp_path, monkeypatch):
        from audition.quality import chain

        monkeypatch.setattr(
            chain.DatasetFinalizeHandler,
            "process_guarded",
            lambda self, ctx: None,
        )
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        rr = _run(root, {"key": "input_id"})
        assert len(rr.dataset_checks) == 1
        r = rr.dataset_checks[0]
        assert r.reason_code == "MISSING_OPERATOR_RESULT"
        assert r.scope == "dataset" and r.subject_id == str(root)
        assert rr.summary["counts"]["error"] == 1

    def test_filter_mode_runs_dataset(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        rr = _run(root, {"key": "input_id"}, mode="filter")
        assert rr.dataset_checks[0].verdict == "pass"

    def test_workers_parallel_matches_serial(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        serial = _run(root)
        par = _run(root, workers=2)
        a, b = serial.dataset_checks[0], par.dataset_checks[0]
        assert (a.verdict, a.observed) == (b.verdict, b.observed)
        assert a.details["map_coverage"] == b.details["map_coverage"]
        assert serial.summary["counts"] == par.summary["counts"]

    def test_workers_parallel_map_error(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        rr = _run(
            root, {"key": "input_id", "raise_inputs": ["ep_000"]}, workers=2
        )
        assert rr.dataset_checks[0].execution_status == "error"


class TestResume:
    def test_resume_reruns_map_on_all_inputs(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        first = _run(root, {"key": "input_id"})
        DemoDatasetDupCheck.reduce_log.clear()
        second = _run(root, {"key": "input_id"}, resume_from=first)
        assert all(
            o.reused_from_run_id == first.run_id
            for ep in second.episodes
            for o in ep.operators
        )
        assert (
            len(DemoDatasetDupCheck.reduce_log) == 3
        )  # reused episodes are mapped again
        r = second.dataset_checks[0]
        assert r.verdict == "pass" and r.reused_from_run_id is None
        assert r.details["map_coverage"]["completed"] == 3

    def test_resume_reruns_map_parallel(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=3)
        first = _run(root)
        second = _run(root, workers=2, resume_from=first)
        assert second.dataset_checks[0].verdict == "fail"
        assert (
            second.dataset_checks[0].details["map_coverage"]["completed"] == 3
        )

    def test_dataset_params_in_fingerprint(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        first = _run(root, {"key": "input_id"})
        with pytest.raises(PlanResolutionError, match="fingerprint mismatch"):
            _run(root, {"key": "episode_id"}, resume_from=first)

    def test_resume_from_persisted_json(self, tmp_path):
        root = make_mbdf_root(tmp_path / "d", n_episodes=2)
        first = _run(root, {"key": "input_id"})
        rebuilt = RunReport.from_json_dict(
            json.loads(json.dumps(first.to_json_dict()))
        )
        second = _run(root, {"key": "input_id"}, resume_from=rebuilt)
        assert second.dataset_checks[0].verdict == "pass"


class TestConvertedSource:
    def _source(self, tmp_path):
        root = tmp_path / "src"
        for i in range(2):
            d = root / f"s{i}"
            d.mkdir(parents=True)
            (d / "data.fake").write_text(str(i), encoding="utf-8")
        return root

    def test_map_sees_converted_view_and_resume(self, tmp_path, monkeypatch):
        install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
                "demods": (
                    "tests.fixtures.demo_plugins",
                    "DemoDatasetDupCheck",
                ),
            },
            converters={
                "fakefmt": ("audition.tools.testing", "FakeFmtConverter")
            },
        )
        root = self._source(tmp_path)
        kw = {"cache_dir": str(tmp_path / "cache"), "input_format": "fakefmt"}
        first = _run(root, {"key": "input_id"}, **kw)
        assert first.dataset_checks[0].verdict == "pass"
        assert first.dataset_checks[0].details["map_coverage"]["completed"] == 2
        DemoDatasetDupCheck.reduce_log.clear()
        second = _run(root, {"key": "input_id"}, resume_from=first, **kw)
        assert [p["map_status"] for p in DemoDatasetDupCheck.reduce_log] == [
            "completed"
        ] * 2
        assert second.dataset_checks[0].verdict == "pass"
