# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""V2.10 numeric coverage and strict instruction integer contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from audition.quality.runner import Runner
from audition.tools.testing import make_mbdf_episode


def _episode(tmp_path, *, signals=None, specs=None, timelines=None):
    signals = signals or {"state": np.zeros((16, 2))}
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=len(next(iter(signals.values()))),
        signals={name: {} for name in signals},
        cameras={},
        defects=signals,
    )
    if specs:
        meta = json.loads((path / "meta.json").read_text())
        meta["signal_specs"] = specs
        (path / "meta.json").write_text(json.dumps(meta))
    if timelines:
        (path / "timestamps").mkdir(exist_ok=True)
        for name, seconds in timelines.items():
            (path / "timestamps" / f"{name}.json").write_text(
                json.dumps(
                    {
                        "timeline_id": name,
                        "clock_id": "recording_clock",
                        "unit": "ns",
                        "timestamp_ns": np.rint(np.asarray(seconds) * 1e9)
                        .astype(np.int64)
                        .tolist(),
                    }
                )
            )
    return path


def _run(path, operator_id, **params):
    run = Runner(
        ops=[operator_id], params={operator_id: params}, mode="filter"
    ).run(str(path), format="mbdf")
    report = next(
        r for r in run.episodes[0].operators if r.operator_id == operator_id
    )
    assert report.validate() == [], report.validate()
    return report


def _instructions(path, item):
    (path / "instructions.json").write_text(
        json.dumps({"sub_instructions": [item]})
    )


@pytest.mark.parametrize("operator_id", ["FMT-027", "FMT-032"])
@pytest.mark.parametrize("field", ["start_frame", "end_frame", "frame_count"])
@pytest.mark.parametrize(
    "value", ["12", 12.0, True], ids=["string", "float", "bool"]
)
def test_explicit_instruction_frame_fields_require_strict_integers(
    tmp_path, operator_id, field, value
):
    path = _episode(tmp_path)
    item = {
        "instruction": "Move the object",
        "start_frame": 0,
        "end_frame": 12,
        "frame_count": 13,
    }
    item[field] = value
    _instructions(path, item)
    report = _run(path, operator_id)
    assert (report.execution_status, report.verdict) == ("completed", "fail")
    assert report.reason_code == "FMT_INSTRUCTION_FRAME_NON_INT"


@pytest.mark.parametrize("operator_id", ["FMT-027", "FMT-032"])
def test_actual_integer_instruction_fields_pass(tmp_path, operator_id):
    path = _episode(tmp_path)
    _instructions(
        path,
        {
            "instruction": "Move",
            "start_frame": 0,
            "end_frame": 12,
            "frame_count": 13,
        },
    )
    assert _run(path, operator_id).verdict == "pass"


@pytest.mark.parametrize("operator_id", ["FMT-027", "FMT-032"])
@pytest.mark.parametrize("field", ["start_frame", "end_frame"])
@pytest.mark.parametrize("missing", ["absent", "null"])
def test_required_instruction_boundary_missing_is_unverified(
    tmp_path, operator_id, field, missing
):
    path = _episode(tmp_path)
    item = {
        "instruction": "Move",
        "start_frame": 0,
        "end_frame": 12,
        "frame_count": 13,
    }
    if missing == "absent":
        del item[field]
    else:
        item[field] = None
    _instructions(path, item)
    report = _run(path, operator_id)
    assert (report.execution_status, report.verdict) == ("completed", "warn")
    assert report.evidence["verification_performed"] is False


def _state_action(tmp_path, *, incorrect=False, with_time=True):
    state = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 3.0], [6.0, 5.0]])
    action = np.diff(state, axis=0)
    if incorrect:
        action[1, 0] += 2.0
    specs = {
        "state": {"frame": "world", "unit": "m", "timeline_id": "state_time"},
        "action": {
            "frame": "world",
            "unit": "m",
            "timeline_id": "action_time",
            "action_semantics": "transition_delta",
        },
    }
    times = {"state_time": [0.0, 0.1, 0.2, 0.3], "action_time": [0.0, 0.1, 0.2]}
    return _episode(
        tmp_path,
        signals={"state": state, "action": action},
        specs=specs,
        timelines=times if with_time else None,
    )


def test_default_finiteness_scan_preserves_existing_action_nan_failure(
    tmp_path,
):
    action = np.zeros((4, 2))
    action[2, 1] = np.nan
    path = _episode(
        tmp_path, signals={"state": np.zeros((4, 2)), "action": action}
    )
    report = _run(path, "EXT-030")
    assert (report.execution_status, report.verdict) == ("completed", "fail")
    assert report.reason_code == "NUMERICAL_VALUE_NAN_DETECTED"
    assert report.observed["nan_count"] == 1
    assert {"state", "action"} <= {
        row["path"] for row in report.details["per_signal"]
    }


@pytest.mark.parametrize("declaration", ["parameter", "metadata"])
@pytest.mark.parametrize("selection", ["exclude", "select_other"])
def test_required_numeric_object_omitted_from_scan_is_unverified(
    tmp_path, declaration, selection
):
    path = _episode(
        tmp_path,
        signals={"state": np.zeros((4, 2)), "action": np.zeros((4, 2))},
    )
    params = (
        {"exclude_signals": ["action"]}
        if selection == "exclude"
        else {"signals": ["state"]}
    )
    if declaration == "parameter":
        params["required_signals"] = ["state", "action"]
    else:
        meta = json.loads((path / "meta.json").read_text())
        meta["quality_context"] = {
            "required_numeric_signals": ["state", "action"]
        }
        (path / "meta.json").write_text(json.dumps(meta))
    report = _run(path, "EXT-030", **params)
    assert (report.execution_status, report.verdict) == ("completed", "warn")
    assert report.evidence["verification_performed"] is False


def test_required_numeric_object_not_exposed_by_view_is_unverified(tmp_path):
    path = _episode(tmp_path, signals={"state": np.zeros((4, 2))})
    report = _run(path, "EXT-030", required_signals=["state", "missing_action"])
    assert (report.execution_status, report.verdict) == ("completed", "warn")
    assert report.evidence["verification_performed"] is False


def test_fully_scanned_required_numeric_objects_can_pass(tmp_path):
    path = _episode(
        tmp_path,
        signals={"state": np.zeros((4, 2)), "action": np.zeros((4, 2))},
    )
    report = _run(path, "EXT-030", required_signals=["state", "action"])
    assert (report.execution_status, report.verdict) == ("completed", "pass")
