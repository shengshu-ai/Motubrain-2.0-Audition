# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_runner.py
import json

import pytest

from audition.quality.runner import Runner
from audition.tools.testing import make_mbdf_root


class TestRunnerBasics:
    def test_full_flow_produces_report(self, tmp_path, monkeypatch):
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
            converters={},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=2)
        runner = Runner(ops=["FLT-001"])
        report = runner.run(str(root))
        assert report.run_status == "completed"
        assert report.report_complete is True
        assert len(report.episodes) == 2
        for ep in report.episodes:
            assert ep.input_format == "mbdf"
            assert len(ep.operators) == 1
            assert ep.operators[0].verdict == "pass"
            assert ep.operators[0].instance_id == "flt-001"
        assert report.summary["overall_status"] == "pass"
        assert report.summary["counts"]["planned"] == 2
        json.dumps(report.to_json_dict(), allow_nan=False)

    def test_missing_operator_strict_raises(self, tmp_path):
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        runner = Runner(ops=["NOPE-999"])
        with pytest.raises(Exception, match="NOPE-999"):
            runner.run(str(root))

    def test_missing_operator_non_strict_synthesizes_error(self, tmp_path):
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        runner = Runner(ops=["NOPE-999"], strict=False)
        report = runner.run(str(root))
        r = report.episodes[0].operators[0]
        assert r.execution_status == "error"
        assert r.reason_code == "MISSING_OPERATOR_RESULT"
        assert report.summary["overall_status"] == "incomplete"

    def test_duplicate_episode_ids_both_present(self, tmp_path, monkeypatch):
        # Two episodes share an episode_id but have distinct input_ids; their
        # results stay independent.
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=2)
        report = Runner(ops=["FLT-001"]).run(str(root))
        eids = [e.episode_id for e in report.episodes]
        assert eids[0] == eids[1]  # same episode_id
        iids = sorted(e.input_id for e in report.episodes)
        assert len(set(iids)) == 2  # distinct input_ids
        # Neither result overwrites the other.
        assert len(report.episodes[0].operators) == 1
        assert len(report.episodes[1].operators) == 1

    def test_fakefmt_declared_source_converts_then_checks(
        self, tmp_path, monkeypatch
    ):
        # The declared format wins: format="fakefmt" -> conversion ->
        # post_convert checks run on MBDF.
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
            converters={
                "fakefmt-to-mbdf": (
                    "audition.tools.testing",
                    "FakeFmtConverter",
                )
            },
        )
        src = tmp_path / "src"
        (src / "ep_a").mkdir(parents=True)
        (src / "ep_a" / "data.fake").write_text("x", encoding="utf-8")
        report = Runner(ops=["FLT-001"]).run(str(src), format="fakefmt")
        ep = report.episodes[0]
        assert ep.input_format == "fakefmt"
        assert ep.input_id == "ep_a"
        assert ep.conversion is not None
        assert ep.conversion.execution_status == "completed"
        assert (
            ep.operators[0].verdict == "pass"
        )  # checked on the converted MBDF
        assert report.summary["overall_status"] == "pass"


class TestEnumeration:
    def test_partial_enumeration_failure_continues(self, tmp_path, monkeypatch):
        # One of two episodes is unreadable: report_complete=False and the
        # other episode still gets results.
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        import os

        root = make_mbdf_root(tmp_path / "data", n_episodes=2)
        report = Runner(ops=["FLT-001"]).run(str(root))
        assert report.report_complete is True  # baseline: all enumerable
        # root bypasses chmod, so inject the same permission error at the
        # directory scan boundary.
        bad = root / "ep_001"
        original_scandir = os.scandir

        def unreadable_scandir(path):
            if not isinstance(path, int) and os.fsdecode(path) == str(bad):
                raise PermissionError(13, "Permission denied", str(bad))
            return original_scandir(path)

        monkeypatch.setattr(os, "scandir", unreadable_scandir)
        report2 = Runner(ops=["FLT-001"]).run(str(root))
        assert report2.report_complete is False
        assert report2.run_errors
        assert len(report2.episodes) == 1  # the good episode still has results
        assert report2.episodes[0].operators[0].verdict == "pass"


class TestEvents:
    def test_event_stream_sequence(self, tmp_path, monkeypatch):
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=2)
        events = []
        runner = Runner(ops=["FLT-001"], on_event=events.append)
        runner.run(str(root))
        types = [e["type"] for e in events]
        assert types[0] == "run_started"
        assert types[-1] == "run_finished"
        assert types.count("episode_completed") == 2
        assert types.count("operator_completed") == 2
        assert any(
            e["type"] == "conversion_completed"
            and e["status"] == "not_applicable"
            for e in events
        )  # MBDF needs no conversion: not_applicable event

    def test_filter_mode_rejects_non_mbdf(self, tmp_path):
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        runner = Runner(ops=["FLT-001"], mode="filter")
        with pytest.raises(Exception, match="filter"):
            runner.run(str(root), format="mcap")

    def test_pre_convert_on_mbdf_not_applicable_in_filter_stage(
        self, tmp_path, monkeypatch
    ):
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={
                "flt001": ("tests.fixtures.demo_plugins", "DemoCheck"),
                "ext050m": ("tests.fixtures.demo_plugins", "DemoMcapCheck"),
            },
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        report = Runner(ops=["EXT-050"]).run(str(root))
        r = report.episodes[0].operators[0]
        # A format-stage, source-format check on MBDF input (filter stage) is
        # not applicable rather than skipped.
        assert (r.execution_status, r.reason_code, r.qc_stage) == (
            "not_applicable",
            "FORMAT_STAGE_ONLY",
            "format",
        )
        assert report.summary["by_stage"]["format"]["not_applicable"] == 1


class TestMultiInstance:
    """One operator class runs as several instances with other parameters.

    The instance_id decouples the instances.
    """

    def test_same_operator_two_instances_independent(
        self, tmp_path, monkeypatch
    ):
        from audition.quality.plan import InspectionPlan
        from audition.quality.plan import PlannedOperator
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        root = make_mbdf_root(tmp_path / "data", n_episodes=1)
        plan = InspectionPlan(
            plan_id="pose-jump",
            version="1",
            operators=[
                PlannedOperator(  # instance 1: end-effector poses of both hands
                    instance_id="pose_jump_hands",
                    operator_id="FLT-001",
                    params={
                        "signals": ["endpose_left", "endpose_right"],
                        "translation_threshold": 0.1,
                    },
                ),
                PlannedOperator(  # instance 2: poses of the stereo cameras
                    instance_id="pose_jump_cameras",
                    operator_id="FLT-001",
                    params={
                        "signals": ["camera.head_left", "camera.head_right"],
                        "translation_threshold": 0.05,
                    },
                ),
            ],
        )
        report = Runner(plan=plan).run(str(root))
        ops = report.episodes[0].operators
        assert sorted(o.instance_id for o in ops) == [
            "pose_jump_cameras",
            "pose_jump_hands",
        ]
        by_id = {o.instance_id: o for o in ops}
        assert (
            by_id["pose_jump_hands"].resolved_params["translation_threshold"]
            == 0.1
        )
        assert (
            by_id["pose_jump_cameras"].resolved_params["translation_threshold"]
            == 0.05
        )
        assert by_id["pose_jump_hands"].resolved_params["signals"] == [
            "endpose_left",
            "endpose_right",
        ]
        assert all(o.verdict == "pass" for o in ops)
        assert report.summary["counts"]["planned"] == 2


def test_explicit_plan_is_reusable_across_inspections(tmp_path):
    import audition
    from audition.converters.lerobot import lerobot_fixtures

    root = lerobot_fixtures.make_lerobot_dataset(
        tmp_path / "data", version="v3.0", with_video=True
    )
    plan = audition.plan_from_ops(["FMT-034"])
    plan.convert_params["lerobot"] = {"timestamp_column": "timestamp"}
    before = json.dumps(plan.to_dict(), sort_keys=True)
    first = audition.inspect(
        str(root),
        plan=plan,
        converter="lerobot-to-mbdf",
        convert_params={"lerobot": {"no_video": True}},
        params={"FMT-034": {"verify_checksum": False}},
    )
    conversion = first.episodes[0].conversion
    assert conversion.execution_status == "completed"
    assert conversion.params["no_video"] is True
    assert conversion.mapping["source_videos"] == {}
    assert json.dumps(plan.to_dict(), sort_keys=True) == before
    second = audition.inspect(str(root), plan=plan)
    assert second.episodes[0].conversion.mapping["source_videos"]
    check = second.episodes[0].operators[0]
    assert check.resolved_params.get("verify_checksum", True) is True
    assert json.dumps(plan.to_dict(), sort_keys=True) == before


def test_shared_suite_plan_is_copied(monkeypatch):
    from audition.quality import plan as plan_lib
    from audition.quality import registry

    plan = plan_lib.plan_from_ops(["FMT-034"])
    bundle = plan_lib.SuiteBundle(name="shared", plan=plan)
    monkeypatch.setattr(registry, "discover_suites", lambda: {"shared": bundle})
    runner = Runner(
        suite="shared", params={"FMT-034": {"verify_checksum": False}}
    )
    assert runner.plan.operators[0].params == {"verify_checksum": False}
    assert plan.operators[0].params == {}
