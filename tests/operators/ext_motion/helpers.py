# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Fixtures shared by the EXT-006 to EXT-009 tests."""

import json
import pathlib

import numpy as np
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as mbdf_view
from audition.tools import testing

_EPISODE_ID = "ep_x"
_DEFAULT_FRAMES = 10


def make_ctx(
    tmp_path: pathlib.Path,
    signals: dict[str, np.ndarray],
    *,
    timelines: dict[str, np.ndarray] | None = None,
    validity: dict[str, np.ndarray] | None = None,
) -> protocols.EvaluationContext:
    """Writes a minimal MBDF episode and returns a context that views it.

    Args:
        tmp_path: Directory in which the episode is created.
        signals: Mapping from signal name to its values.
        timelines: Mapping from timeline id to timestamps in seconds.
        validity: Mapping from signal name to per-frame validity flags.

    Returns:
        An evaluation context whose view reads the episode.
    """
    episode_dir = pathlib.Path(tmp_path) / "ep"
    if signals:
        n_frames = next(iter(signals.values())).shape[0]
    else:
        n_frames = _DEFAULT_FRAMES
    tensors = {
        name: torch.as_tensor(np.asarray(values), dtype=torch.float64)
        for name, values in signals.items()
    }
    for name, flags in (validity or {}).items():
        tensors[f"{name}__valid__"] = torch.as_tensor(
            np.asarray(flags, dtype=bool)
        )
    testing.make_mbdf_episode(
        episode_dir,
        episode_id=_EPISODE_ID,
        n_frames=n_frames,
        signals={name: {} for name in signals},
        cameras={},
        defects=tensors,
    )
    meta_path = episode_dir / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["signal_specs"] = {
        name: {"unit": None, "frame": None, "role": "state", "source": None}
        for name in signals
    }
    meta_path.write_text(json.dumps(meta), "utf-8")
    for timeline, seconds in (timelines or {}).items():
        _write_timeline(episode_dir, timeline, seconds)
    record = protocols.EpisodeRecord(
        input_id="inp",
        episode_id=_EPISODE_ID,
        uri=str(episode_dir),
        format="mbdf",
        input_digest="d",
    )
    return protocols.EvaluationContext(
        params={},
        view=mbdf_view.MbdfView(str(episode_dir), _EPISODE_ID),
        episode=record,
    )


def _write_timeline(
    episode_dir: pathlib.Path, timeline: str, seconds: np.ndarray
) -> None:
    """Writes one timeline file with the timestamps converted to ns."""
    stamps = [round(t * 1e9) for t in np.asarray(seconds, dtype=np.float64)]
    directory = episode_dir / "timestamps"
    directory.mkdir(exist_ok=True)
    payload = {
        "timeline_id": timeline,
        "clock_id": "test",
        "unit": "ns",
        "timestamp_ns": stamps,
        "source_index": list(range(len(stamps))),
        "is_sensor_timestamp": True,
    }
    (directory / f"{timeline}.json").write_text(json.dumps(payload), "utf-8")


def quat_z(angles: np.ndarray) -> np.ndarray:
    """Returns wxyz quaternions [T, 4] for rotations about the z axis."""
    half = np.asarray(angles, dtype=np.float64) / 2
    zeros = np.zeros_like(half)
    return np.stack([np.cos(half), zeros, zeros, np.sin(half)], axis=1)


def pose_wxyz(xyz: np.ndarray, yaw: np.ndarray | None = None) -> np.ndarray:
    """Returns poses [T, 7] as xyz followed by a wxyz quaternion.

    Args:
        xyz: Positions of shape [T, 3].
        yaw: Rotation about the z axis in radians; zero when omitted.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    yaw = np.zeros(xyz.shape[0]) if yaw is None else yaw
    return np.hstack([xyz, quat_z(yaw)])


def run(
    op_cls: type[protocols.Operator],
    params: dict,
    ctx: protocols.EvaluationContext,
) -> reporting.OperatorReport:
    """Evaluates an operator the way the framework does.

    Structured exceptions are mapped to a verdict, which is the minimal
    stand-in for what the operator chain does with them.

    Args:
        op_cls: Operator class under test.
        params: Plan parameters of the operator.
        ctx: Evaluation context.

    Returns:
        The report of the operator, validated, or a report built from the
        structured exception it raised.
    """
    operator = op_cls(params)
    try:
        report = operator.evaluate(ctx)
    except status.DataDefectError as exc:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="fail",
            reason_code=exc.reason_code,
            summary=str(exc) or "fail",
        )
    except status.EvidenceInsufficientError as exc:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="warn",
            reason_code=exc.reason_code,
            summary=str(exc) or "warn",
        )
    assert report.validate() == [], report.validate()
    return report
