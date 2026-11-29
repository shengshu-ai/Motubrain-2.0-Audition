# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-007 (raw pose shape, rotation validity and timeline)."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_action import fmt007
from audition.tools import testing

T = 8

ContextFactory = Callable[..., protocols.EvaluationContext]


def _quat(frames: int = T) -> np.ndarray:
    poses = np.zeros((frames, 7))
    poses[:, 3] = 1.0
    return poses


def _rot6d(frames: int = T) -> np.ndarray:
    poses = np.zeros((frames, 9))
    poses[:, 3] = 1.0
    poses[:, 7] = 1.0
    return poses


def _rotmat_xyz(frames: int = T) -> np.ndarray:
    return np.concatenate(
        [np.tile(np.eye(3).reshape(9), (frames, 1)), np.zeros((frames, 3))],
        axis=1,
    )


def _mat44(frames: int = T) -> np.ndarray:
    return np.tile(np.eye(4), (frames, 1, 1))


def _run(ctx: protocols.EvaluationContext) -> reporting.OperatorReport:
    return fmt007.RawPoseShapeTimelineCheck(ctx.params).evaluate(ctx)


def test_contract() -> None:
    operator = fmt007.RawPoseShapeTimelineCheck
    assert (operator.operator_id, operator.stage, operator.scope) == (
        "FMT-007",
        "post_convert",
        "episode",
    )
    testing.assert_valid_operator(operator, {"signals": ["pose"]})
    assert operator({"signals": ["a", "b"]}).requirements().signals == (
        "a",
        "b",
    )


@pytest.mark.parametrize(
    "layout,poses",
    [
        ("xyz_quat", _quat()),
        ("rot6d", _rot6d()),
        ("rotmat_xyz", _rotmat_xyz()),
        ("matrix_4x4", _mat44()),
    ],
)
def test_pass_each_layout(
    make_ctx: ContextFactory, layout: str, poses: np.ndarray
) -> None:
    ctx = make_ctx(
        {"signals": ["pose"], "layout": layout},
        tensors={"pose": poses},
        timelines={"state": list(range(T))},
        specs={"pose": {"timeline_id": "state", "frame": "world"}},
    )
    report = _run(ctx)
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    assert report.observed["signals"]["pose"]["frames"] == T
    assert report.masks == []
    assert report.validate() == []


def test_xyzw_order(make_ctx: ContextFactory) -> None:
    poses = np.zeros((T, 7))
    poses[:, 6] = 1.0
    ctx = make_ctx(
        {"signals": ["pose"], "quat_order": "xyzw"}, tensors={"pose": poses}
    )
    assert _run(ctx).masks == []


@pytest.mark.parametrize(
    "layout,poses",
    [
        ("xyz_quat", np.zeros((T, 9))),
        ("rot6d", np.zeros((T, 7))),
        ("rotmat_xyz", np.zeros((T, 9))),
        ("matrix_4x4", np.zeros((T, 16))),
        ("xyz_quat", np.zeros(7)),
        ("xyz_quat", np.zeros((0, 7))),
    ],
)
def test_shape_invalid(
    make_ctx: ContextFactory, layout: str, poses: np.ndarray
) -> None:
    ctx = make_ctx(
        {"signals": ["pose"], "layout": layout}, tensors={"pose": poses}
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ctx)
    assert excinfo.value.reason_code == "FMT_POSE_SHAPE_INVALID"
    assert excinfo.value.observed["problems"][0]["signal"] == "pose"


def test_layout_not_in_supported(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(
        {
            "signals": ["pose"],
            "layout": "rot6d",
            "supported_layouts": ["xyz_quat"],
        },
        tensors={"pose": _rot6d()},
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ctx)
    assert excinfo.value.reason_code == "FMT_POSE_SHAPE_INVALID"


def test_missing_signal(make_ctx: ContextFactory) -> None:
    ctx = make_ctx({"signals": ["nope"]})
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ctx)
    assert excinfo.value.reason_code == "MISSING_REQUIRED_ASSET"


def test_invalid_rotation_produces_gating_defect(
    make_ctx: ContextFactory,
) -> None:
    poses = _quat()
    # Zero quaternions.
    poses[2:4, 3:] = 0.0
    poses[6, 0] = np.nan
    report = _run(
        make_ctx(
            {"signals": ["pose"]},
            tensors={"pose": poses},
            timelines={"state": list(range(T))},
            specs={"pose": {"timeline_id": "state", "frame": "world"}},
        )
    )
    assert report.verdict == "fail"
    (mask,) = report.masks
    assert (mask.usage, mask.participates_in_gate) == ("defect", True)
    assert mask.rle == [[2, 3], [6, 6]]
    assert report.observed["signals"]["pose"]["invalid_rotation_frames"] == 3


def test_timeline_ok_from_signal_spec(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(
        {"signals": ["pose"]},
        tensors={"pose": _quat()},
        timelines={"tl": list(range(T))},
        specs={"pose": {"frame": "world", "timeline_id": "tl"}},
    )
    report = _run(ctx)
    assert report.observed["signals"]["pose"]["timeline_id"] == "tl"
    assert report.masks == [] or report.masks[0].timeline_id == "tl"


@pytest.mark.parametrize(
    "stamps",
    [list(range(T - 1)), [0, 1, 2, 3, 2, 5, 6, 7], "{broken", '{"no_ts": 1}'],
)
def test_timeline_mismatch(make_ctx: ContextFactory, stamps: Any) -> None:
    ctx = make_ctx(
        {"signals": ["pose"], "timeline_id": "tl"},
        tensors={"pose": _quat()},
        timelines={"tl": stamps},
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ctx)
    assert excinfo.value.reason_code == "FMT_POSE_TIMELINE_MISMATCH"


def test_timeline_missing(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(
        {"signals": ["pose"], "timeline_id": "absent"},
        tensors={"pose": _quat()},
    )
    report = _run(ctx)
    assert report.observed["signals"]["pose"]["timeline_checked"] is False
    assert report.verdict == "warn"
    assert report.evidence["verification_performed"] is False


@pytest.mark.parametrize(
    "layout,make_poses",
    [("rot6d", _rot6d), ("rotmat_xyz", _rotmat_xyz), ("matrix_4x4", _mat44)],
)
def test_invalid_rotation_other_layouts(
    make_ctx: ContextFactory,
    layout: str,
    make_poses: Callable[[], np.ndarray],
) -> None:
    poses = make_poses()
    if layout == "matrix_4x4":
        # Scaling makes the rotation block non-orthonormal.
        poses[1, :3, :3] *= 2.0
    elif layout == "rot6d":
        poses[1, 3:9] = 0.0
    else:
        poses[1, :9] = 0.0
    report = _run(
        make_ctx(
            {"signals": ["pose"], "layout": layout},
            tensors={"pose": poses},
            timelines={"state": list(range(T))},
            specs={"pose": {"timeline_id": "state", "frame": "world"}},
        )
    )
    assert report.verdict == "fail"
    assert report.masks[0].rle == [[1, 1]]
    assert report.validate() == []


def test_declared_state_timeline(make_ctx: ContextFactory) -> None:
    report = _run(
        make_ctx(
            {"signals": ["pose"]},
            tensors={"pose": _quat()},
            timelines={"state": list(range(T))},
            specs={"pose": {"timeline_id": "state", "frame": "world"}},
        )
    )
    assert report.observed["signals"]["pose"]["timeline_checked"] is True
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(
            make_ctx(
                {"signals": ["pose"]},
                tensors={"pose": _quat()},
                timelines={"state": list(range(T + 2))},
                specs={"pose": {"timeline_id": "state", "frame": "world"}},
            )
        )
    assert excinfo.value.observed["problems"][0]["kind"] == "length_mismatch"
