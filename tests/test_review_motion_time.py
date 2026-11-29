# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Physical motion checks need real time and comparable signal scales."""

from __future__ import annotations

import json

import numpy as np
import pytest

from audition.formats.mbdf import view as mbdf_view
from audition.quality import autoprofile
from audition.quality.runner import Runner
from audition.tools.testing import make_mbdf_episode


def _episode(tmp_path, signals, *, seconds=None, units=None, bound=True):
    n = len(next(iter(signals.values())))
    path = make_mbdf_episode(
        tmp_path / "episode",
        n_frames=n,
        signals={key: {} for key in signals},
        defects=signals,
    )
    meta = json.loads((path / "meta.json").read_text())
    meta["signal_specs"] = {
        name: {
            "unit": (units or {}).get(name, "m"),
            "frame": "world",
            "timeline_id": "state" if bound else None,
        }
        for name in signals
    }
    (path / "meta.json").write_text(json.dumps(meta))
    if seconds is not None:
        (path / "timestamps").mkdir()
        (path / "timestamps" / "state.json").write_text(
            json.dumps(
                {
                    "timeline_id": "state",
                    "unit": "ns",
                    "timestamp_ns": np.rint(np.asarray(seconds) * 1e9)
                    .astype(np.int64)
                    .tolist(),
                }
            )
        )
    return path


def _run(path, signals, **params):
    run = Runner(
        ops=["FLT-004"],
        params={"FLT-004": {"signals": signals, **params}},
        mode="filter",
    ).run(str(path), format="mbdf")
    result = next(
        r for r in run.episodes[0].operators if r.operator_id == "FLT-004"
    )
    assert result.validate() == []
    return result


@pytest.mark.parametrize("missing", ["time_axis", "signal_binding"])
def test_default_motion_checks_require_real_bound_time(tmp_path, missing):
    seconds = np.arange(40) * 0.1
    path = _episode(
        tmp_path,
        {"position": np.zeros((40, 1))},
        seconds=None if missing == "time_axis" else seconds,
        bound=missing != "signal_binding",
    )
    result = _run(path, ["position"])
    assert (result.execution_status, result.verdict) == ("completed", "warn")
    assert result.evidence["verification_performed"] is False
    assert result.masks == []


def test_static_duration_uses_actual_time_not_nominal_fps(tmp_path):
    # 31 samples cover only 0.3 s. fps_nominal=1 must not invent a 30-s hold.
    seconds = np.arange(31) * 0.01
    path = _episode(tmp_path, {"position": np.zeros((31, 1))}, seconds=seconds)
    result = _run(
        path,
        ["position"],
        time_mode="timestamp",
        fps_nominal=1.0,
        max_static_seconds=1.0,
    )
    assert result.verdict == "pass"
    assert result.observed["n_long_runs"] == 0
    assert not any(m.rle for m in result.masks)


def test_long_timestamp_gap_does_not_prove_continuous_static(tmp_path):
    # Two observed half-second holds, separated by 10 s without observations.
    seconds = np.r_[np.arange(11) * 0.05, 10.5 + np.arange(10) * 0.05]
    path = _episode(tmp_path, {"position": np.zeros((21, 1))}, seconds=seconds)
    result = _run(
        path,
        ["position"],
        time_mode="timestamp",
        fps_nominal=1.0,
        max_static_seconds=1.0,
    )
    assert result.verdict == "pass"
    assert result.observed["n_long_runs"] == 0
    assert not any(m.rle for m in result.masks)


@pytest.mark.parametrize("factor", [1.0, 1000.0])
def test_auto_state_uses_relative_coordinate_changes(tmp_path, factor):
    state = "observation.state"
    seconds = np.arange(51) * 0.1
    # The last axis moves too rarely to have a positive percentile span.
    sparse = np.zeros(51)
    sparse[-1] = 3
    data = np.column_stack((np.maximum(seconds - 2.5, 0), np.zeros(51), sparse))
    path = _episode(
        tmp_path,
        {state: data * factor + 12},
        seconds=seconds,
        units={state: None},
    )
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["signal_specs"][state]["kind"] = "state_vector"
    meta_path.write_text(json.dumps(meta))
    inventory = autoprofile.inspect_episode(mbdf_view.MbdfView(str(path), "ep"))
    params = autoprofile.build_profile(inventory, ["FLT-004"])["params"][
        "FLT-004"
    ]

    result = _run(path, **params)

    assert result.verdict == "pass"
    assert result.details["scale_source"] == "episode_observed"
    assert result.details["signal_scales"][state] == pytest.approx(
        [2.25 * factor, 1.0, 3 * factor]
    )
    assert result.observed["n_long_runs"] == 1
    assert result.masks[0].rle == [[0, 25]]
    assert result.masks[0].usage == "audit"
    assert result.masks[0].participates_in_gate is False


def test_relative_scales_allow_fixed_override_and_require_it_for_gating(
    tmp_path,
):
    seconds = np.arange(31) * 0.1
    path = _episode(
        tmp_path,
        {"position": np.zeros((31, 1))},
        seconds=seconds,
        units={"position": None},
    )
    params = {
        "infer_signal_scales": True,
        "gate": True,
        "quality_constraint": {
            "source": "test policy",
            "version": "1",
            "description": "hold limit",
        },
        "affected_targets": ["training"],
    }

    unverified = _run(path, ["position"], **params)
    assert unverified.evidence["verification_performed"] is False
    assert unverified.masks == []

    scales = {"position": [2.0]}
    audit = _run(
        path,
        ["position"],
        signal_scales=scales,
        infer_signal_scales=True,
    )
    assert audit.details["signal_scales"] == scales
    assert audit.masks[0].usage == "sampling_exclusion"
    fixed = _run(path, ["position"], signal_scales=scales, **params)
    assert fixed.details["signal_scales"] == scales
    assert fixed.result_kind == "measurement"
    assert fixed.masks[0].participates_in_gate is True


def test_relative_scales_reject_state_without_coordinates(tmp_path):
    path = _episode(
        tmp_path,
        {"position": np.zeros((31, 0))},
        seconds=np.arange(31) * 0.1,
        units={"position": None},
    )

    result = _run(path, ["position"], infer_signal_scales=True)

    assert result.verdict == "fail"
    assert result.masks == []


def test_mixed_units_without_declared_scales_are_unverified(tmp_path):
    seconds = np.arange(40) * 0.1
    path = _episode(
        tmp_path,
        {"position": seconds[:, None], "angle": seconds[:, None]},
        seconds=seconds,
        units={"position": "m", "angle": "rad"},
    )
    result = _run(path, ["position", "angle"])
    assert result.verdict == "warn"
    assert result.evidence["verification_performed"] is False
    assert result.masks == []


def test_declared_scales_make_metre_and_millimetre_inputs_equivalent(tmp_path):
    seconds = np.arange(51) * 0.1
    position = np.maximum(seconds - 2.5, 0.0)[:, None]
    angle = np.zeros_like(position)
    reports = []
    for unit, factor in [("m", 1.0), ("mm", 1000.0)]:
        path = _episode(
            tmp_path / unit,
            {"position": position * factor, "angle": angle},
            seconds=seconds,
            units={"position": unit, "angle": "rad"},
        )
        reports.append(
            _run(
                path,
                ["position", "angle"],
                time_mode="timestamp",
                signal_scales={"position": factor, "angle": [1.0]},
            )
        )
    assert all(r.verdict == "pass" for r in reports)
    assert all(r.observed["n_long_runs"] == 1 for r in reports)
    assert reports[0].masks[0].rle == reports[1].masks[0].rle == [[0, 25]]


def test_discrete_gripper_switch_does_not_interrupt_continuous_stillness(
    tmp_path,
):
    seconds = np.arange(31) * 0.1
    gripper = np.zeros((31, 1))
    gripper[15:] = 1.0
    path = _episode(
        tmp_path,
        {"position": np.zeros((31, 1)), "gripper": gripper},
        seconds=seconds,
        units={"position": "m", "gripper": "1"},
    )
    result = _run(
        path,
        ["position", "gripper"],
        time_mode="timestamp",
        signal_scales={"position": 1.0, "gripper": 1.0},
        discrete_signals=["gripper"],
    )
    assert result.verdict == "pass"
    assert result.observed["n_long_runs"] == 1
    assert result.masks[0].rle == [[0, 30]]


def test_nominal_time_requires_explicit_opt_in_and_retains_compatibility(
    tmp_path,
):
    path = _episode(tmp_path, {"position": np.zeros((40, 1))})
    result = _run(path, ["position"], time_mode="nominal")
    assert (result.execution_status, result.verdict) == ("completed", "pass")


def _pose9(seconds, *, linear_speed=0.0, angular_speed_degrees=0.0):
    """Returns xyz plus two rotation-matrix columns, valid at every time."""
    t = np.asarray(seconds)
    angle = np.deg2rad(angular_speed_degrees * t)
    pose = np.zeros((len(t), 9))
    pose[:, 0] = linear_speed * t
    pose[:, 3] = np.cos(angle)
    pose[:, 4] = np.sin(angle)
    pose[:, 6] = -np.sin(angle)
    pose[:, 7] = np.cos(angle)
    return pose


def test_coordinate_frame_named_state_is_not_a_time_binding(tmp_path):
    seconds = np.arange(40) * 0.1
    path = _episode(
        tmp_path, {"pose": _pose9(seconds)}, seconds=seconds, bound=False
    )
    meta = json.loads((path / "meta.json").read_text())
    meta["signal_specs"]["pose"]["frame"] = "state"
    meta["signal_specs"]["pose"].pop("timeline_id", None)
    (path / "meta.json").write_text(json.dumps(meta))
    result = _run(path, ["pose"])
    assert (result.execution_status, result.verdict) == ("completed", "warn")
    assert result.evidence["verification_performed"] is False
    assert result.masks == []
