# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_resume.py
"""Tests for resume and multiprocessing.

A fingerprint mismatch is rejected explicitly instead of silently running
everything again.
"""

import pytest

from audition.quality.runner import Runner
from audition.tools.testing import make_mbdf_root
from tests.fixtures import demo_plugins


def run_once(tmp_path, monkeypatch, ops=("FLT-001",)):
    from audition.tools.testing import install_fake_entry_points

    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
    )
    root = make_mbdf_root(tmp_path / "data", n_episodes=2)
    report = Runner(ops=list(ops)).run(str(root))
    return root, report


class TestResume:
    def test_fingerprint_match_reuses_episodes(self, tmp_path, monkeypatch):
        root, first = run_once(tmp_path, monkeypatch)
        second = Runner(ops=["FLT-001"]).run(str(root), resume_from=first)
        assert second.run_id != first.run_id
        assert len(second.episodes) == 2
        for ep in second.episodes:
            r = ep.operators[0]
            assert r.reused_from_run_id == first.run_id
            assert r.verdict == "pass"
        # Reused episodes count in the aggregate: planned is complete, overall
        # pass.
        assert second.summary["counts"]["planned"] == 2
        assert second.summary["overall_status"] == "pass"
        # Event stream: reused episodes are marked reused and emit no
        # operator_completed.
        events = []
        Runner(ops=["FLT-001"], on_event=events.append).run(
            str(root), resume_from=first
        )
        assert (
            sum(
                1
                for e in events
                if e["type"] == "episode_completed" and e.get("reused")
            )
            == 2
        )
        assert sum(1 for e in events if e["type"] == "operator_completed") == 0

    def test_fingerprint_mismatch_raises(self, tmp_path, monkeypatch):
        root, first = run_once(tmp_path, monkeypatch)
        # Another set of checks changes the fingerprint; resume is refused.
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
                "ext050m": ("tests.fixtures.demo_plugins", "DemoMcapCheck"),
            },
        )
        with pytest.raises(Exception, match="fingerprint mismatch"):
            Runner(ops=["EXT-050"]).run(str(root), resume_from=first)

    def test_core_version_change_rejected(self, tmp_path, monkeypatch):
        # The core version is part of the execution fingerprint: old results
        # must not be reused silently after an upgrade.
        root, first = run_once(tmp_path, monkeypatch)
        from audition import _version

        monkeypatch.setattr(_version, "__version__", "9.9.9")
        with pytest.raises(Exception, match="fingerprint mismatch"):
            Runner(ops=["FLT-001"]).run(str(root), resume_from=first)

    def test_resume_from_persisted_json(self, tmp_path, monkeypatch):
        # A RunReport rebuilt from JSON on disk can be resumed (not only an
        # in-memory instance).
        root, first = run_once(tmp_path, monkeypatch)
        import json as _json

        from audition.reporting import RunReport

        path = tmp_path / "prior.json"
        path.write_text(
            _json.dumps(first.to_json_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
        rebuilt = RunReport.from_json_dict(_json.loads(path.read_text("utf-8")))
        second = Runner(ops=["FLT-001"]).run(str(root), resume_from=rebuilt)
        assert (
            second.episodes[0].operators[0].reused_from_run_id == first.run_id
        )
        assert second.summary["overall_status"] == "pass"

    def test_corrupted_prior_report_raises(self, tmp_path, monkeypatch):
        root, first = run_once(tmp_path, monkeypatch)
        data = first.to_json_dict()
        del data["input_manifest"]  # simulate a corrupt or missing field
        from audition.reporting import RunReport

        broken = RunReport(**data)
        with pytest.raises(Exception, match="resume"):
            Runner(ops=["FLT-001"]).run(str(root), resume_from=broken)


class TestWorkers:
    def test_multiprocess_same_results_as_serial(self, tmp_path, monkeypatch):
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=4)
        serial = Runner(ops=["FLT-001"], workers=1).run(str(root))
        parallel = Runner(ops=["FLT-001"], workers=2).run(str(root))

        def key(rep):
            return sorted(
                (e.input_id, e.operators[0].verdict) for e in rep.episodes
            )

        assert key(serial) == key(parallel)
        assert (
            parallel.summary["overall_status"]
            == serial.summary["overall_status"]
        )
        assert parallel.summary["counts"] == serial.summary["counts"]


class InterruptCheck(demo_plugins.DemoCheck):
    def evaluate(self, ctx):
        raise KeyboardInterrupt("worker interrupt")


class AfterInterruptCheck(demo_plugins.DemoCheck):
    operator_id = "TEST-AFTER"

    def evaluate(self, ctx):
        from pathlib import Path

        (Path(ctx.episode.uri) / "after-interrupt").touch()
        return super().evaluate(ctx)


def test_worker_interrupt_propagates_without_running_next(
    tmp_path, monkeypatch
):
    from audition.tools.testing import install_fake_entry_points

    install_fake_entry_points(
        monkeypatch,
        operators={
            "first": (__name__, "InterruptCheck"),
            "second": (__name__, "AfterInterruptCheck"),
        },
    )
    root = make_mbdf_root(tmp_path / "data", n_episodes=2)
    with pytest.raises(KeyboardInterrupt, match="worker interrupt"):
        Runner(ops=["FLT-001", "TEST-AFTER"], workers=2).run(str(root))
    assert not list(root.rglob("after-interrupt"))
