# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_acceptance_end_to_end.py
"""Acceptance test of the one-line entry point.

A single call runs plan -> chain -> per-instance results -> report JSON.
"""

import json

import audition
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import make_mbdf_root

# CAM-001 requires cameras (no default camera name); the make_mbdf_root
# fixture camera is cam_high.
_CAM = {"CAM-001": {"cameras": ["cam_high"]}}


def test_acceptance_m0_one_line_full_flow(tmp_path):
    # Prerequisite: FLT-001/CAM-001 are installed and discoverable.
    inv = audition.discover()
    ids = {o["operator_id"] for o in inv["operators"]}
    assert {"FLT-001", "CAM-001"} <= ids

    # 1) One-line entry point.
    root = make_mbdf_root(tmp_path / "data", n_episodes=3, n_frames=80)
    report = audition.inspect(
        str(root), ops=["FLT-001", "CAM-001"], params=_CAM
    )

    # 2) Per-instance results: exactly one per episode and check, sorted by
    # instance_id.
    for ep in report.episodes:
        assert [r.instance_id for r in ep.operators] == ["cam-001", "flt-001"]
        assert all(
            r.execution_status == "completed" and r.verdict == "pass"
            for r in ep.operators
        )

    # 3) Run report: three status fields, aggregation and count invariants.
    assert report.summary["overall_status"] == "pass"
    c = report.summary["counts"]
    assert c["planned"] == 6 and c["completed"] == 6 and c["pass"] == 6
    assert (
        c["planned"]
        == c["completed"] + c["error"] + c["skipped"] + c["not_applicable"]
    )

    # 4) Strict JSON output (no bare NaN/Inf).
    p = tmp_path / "report.json"
    with open(p, "w", encoding="utf-8") as fp:
        report.write_json(fp)
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["summary"]["overall_status"] == "pass"

    # 5) Online aggregation of the event stream.
    events = []
    audition.inspect(
        str(root),
        ops=["FLT-001"],
        on_event=events.append,
        output_dir=str(tmp_path / "out"),
    )
    assert events[0]["type"] == "run_started"
    assert events[-1]["type"] == "run_finished"

    # 6) Defective data: negative fx -> fail with a human-readable description.
    bad = make_mbdf_episode(
        tmp_path / "bad",
        episode_id="ep-bad",
        n_frames=40,
        cameras={
            "cam_high": {
                "intrinsic": [[-3.2, 0, 320], [0, 811.9, 240], [0, 0, 1]]
            }
        },
    )
    report2 = audition.inspect(str(bad), ops=["CAM-001"], params=_CAM)
    r2 = report2.episodes[0].operators[0]
    assert r2.verdict == "fail" and r2.reason_code == "FOCAL_NON_POSITIVE"
    fd = r2.failures[0]
    assert fd.observed["fx"] == {"value": -3.2, "unit": "px"}
    assert "fx" in fd.summary and "pinhole model" in fd.summary
    assert report2.summary["overall_status"] == "fail"

    # 7) Resume: same inputs and configuration -> results are reused.
    report3 = audition.inspect(
        str(root), ops=["FLT-001", "CAM-001"], params=_CAM, resume_from=report
    )
    assert all(
        r.reused_from_run_id == report.run_id
        for ep in report3.episodes
        for r in ep.operators
    )
