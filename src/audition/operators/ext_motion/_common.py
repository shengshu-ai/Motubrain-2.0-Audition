# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers shared by the EXT-006 to EXT-009 motion checks.

The module covers signal loading, pose splitting, real-time resolution, spike
detection, frame masks and report assembly.

Two conventions hold for every check in the package:

* A signal that a parameter names but the data does not contain makes the
  check not applicable. It is not reported as a missing required asset.
* A signal that exists but holds non-finite values produces a warning.
  Deciding whether the values are legal is the job of EXT-030.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import rotations
from audition.mathutils import runs
from audition.mathutils import stats
from audition.operators.ext_motion import reasons

POSE_LAYOUTS = ("xyz_quat_wxyz", "xyz_quat_xyzw", "xyz_rot6d", "matrix_4x4")
DEFAULT_POSE_LAYOUT = "xyz_quat_wxyz"

_FALLBACK_TIMELINE = "state"
_ZERO_NORM = 1e-9
_MIN_AXIS_NORM = 1e-12


def pose_layout_spec() -> dict[str, Any]:
    """Returns the schema of the `pose_layout` plan parameter."""
    return {
        "type": "string",
        "enum": list(POSE_LAYOUTS),
        "default": DEFAULT_POSE_LAYOUT,
        "description": "Pose layout; xyz_quat_xyzw is ROS order",
    }


def timelines_spec() -> dict[str, Any]:
    """Returns the schema of the `timelines` plan parameter."""
    return {
        "type": "object",
        "default": {},
        "description": (
            "Explicit signal → timeline id map; if omitted, use "
            "signal_specs.frame, then the state timeline"
        ),
    }


def fps_spec() -> dict[str, Any]:
    """Returns the schema of the `fps` plan parameter."""
    return {
        "type": ["number", "null"],
        "exclusiveMinimum": 0,
        "default": None,
        "description": (
            "Derive time from fps when no timeline file exists "
            "(fallback only; noted in the result)"
        ),
    }


def not_applicable(summary: str, **details: Any) -> reporting.OperatorReport:
    """Builds a not-applicable report.

    Args:
        summary: User-facing reason why the check does not apply.
        **details: Entries stored in the report details.

    Returns:
        A report whose execution status is ``not_applicable``.
    """
    return reporting.OperatorReport.make(
        execution_status="not_applicable",
        reason_code=status.NOT_APPLICABLE,
        summary=summary,
        details=details or None,
    )


def require_view(ctx: protocols.EvaluationContext) -> protocols.EpisodeView:
    """Returns the episode view of the context.

    Args:
        ctx: Evaluation context of the operator.

    Returns:
        The converted episode view.

    Raises:
        status.DataDefectError: If the context carries no view. The reason
            code is ``MISSING_REQUIRED_ASSET``.
    """
    if ctx.view is None:
        raise status.DataDefectError(
            "context has no MBDF data view",
            reason_code=status.MISSING_REQUIRED_ASSET,
        )
    return ctx.view


def missing_signals(
    view: protocols.EpisodeView, names: Iterable[str]
) -> list[str]:
    """Returns the signal names that the view does not provide, in order."""
    available = set(view.list_signals())
    return [name for name in names if name not in available]


def failure(
    summary: str,
    detail: str,
    code: str,
    *,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    impact: dict[str, Any] | None = None,
    suggestion: str = "",
) -> reporting.FailureDescription:
    """Builds one failure description.

    Args:
        summary: One-sentence statement of the finding.
        detail: Longer explanation of the finding.
        code: Reason code of the finding.
        observed: Measured values.
        thresholds: Thresholds the values were compared with.
        evidence: Frames, runs or mask references that support the finding.
        impact: Affected frame count and ratio.
        suggestion: Recommended follow-up action.

    Returns:
        The failure description.
    """
    return reporting.FailureDescription(
        summary=summary,
        detail=detail,
        reason_code=code,
        observed=observed,
        thresholds=thresholds,
        evidence=evidence,
        impact=impact,
        suggestion=suggestion,
    )


def finish(
    *,
    failures: list[reporting.FailureDescription],
    verdict_when_failed: str,
    pass_summary: str,
    fail_summary: str,
    observed: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    masks: Sequence[reporting.MaskEvidence] = (),
    details: dict[str, Any] | None = None,
    verification_status: str | None = None,
) -> reporting.OperatorReport:
    """Builds the final report of a check.

    Args:
        failures: Findings of the check. An empty list means the check passed.
        verdict_when_failed: Verdict used when there are findings, either
            ``fail`` or ``warn``.
        pass_summary: Report summary when there are no findings.
        fail_summary: Report summary when there are findings.
        observed: Measured values.
        thresholds: Thresholds in effect.
        masks: Frame masks produced by the check.
        details: Per-signal diagnostic details.
        verification_status: Optional coverage status for incomplete checks.

    Returns:
        A completed report. With findings, its reason code is the reason code
        of the first finding.
    """
    if failures:
        failed = verdict_when_failed == "fail"
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict=verdict_when_failed,
            disposition="rework" if failed else "warn",
            reason_code=failures[0].reason_code,
            summary=fail_summary,
            failures=failures,
            observed=observed,
            thresholds=thresholds,
            masks=masks,
            details=details,
            verification_status=verification_status,
        )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=pass_summary,
        observed=observed,
        thresholds=thresholds,
        masks=masks,
        details=details,
        verification_status=verification_status,
    )


def load_array(view: protocols.EpisodeView, name: str) -> np.ndarray:
    """Loads a signal as a finite float64 time series.

    Args:
        view: Episode view to read from.
        name: Signal name.

    Returns:
        The signal with frames along the first axis.

    Raises:
        status.DataDefectError: If the signal cannot be read as a numeric
            tensor or is a scalar.
        status.EvidenceInsufficientError: If the signal holds NaN or Inf.
    """
    try:
        values = np.asarray(view.load_signal(name).numpy(), dtype=np.float64)
    except Exception as exc:
        # Any read or conversion error becomes a structured data defect so
        # that the framework can report it against the signal.
        raise status.DataDefectError(
            f"signal {name} cannot be read as a numeric tensor: "
            f"{type(exc).__name__}: {exc}",
            reason_code=reasons.EXT_MOTION_SIGNAL_INVALID,
            observed={"signal": name},
        ) from exc
    if values.ndim == 0:
        raise status.DataDefectError(
            f"signal {name} is a scalar, not a time series",
            reason_code=reasons.EXT_MOTION_SIGNAL_INVALID,
            observed={"signal": name},
        )
    if not np.all(np.isfinite(values)):
        per_frame = values.reshape(values.shape[0], -1)
        n_bad = int((~np.isfinite(per_frame)).any(axis=1).sum())
        raise status.EvidenceInsufficientError(
            f"signal {name} has {n_bad} frame(s) with NaN/Inf; "
            "this check does not judge non-finite data "
            "(see EXT-030 for numeric validity)",
            reason_code=reasons.EXT_MOTION_SIGNAL_NON_FINITE,
            observed={"signal": name, "non_finite_frames": n_bad},
            suggestion=(
                "Fix the non-finite values reported by EXT-030 first, "
                "or restrict supervision with a validity mask"
            ),
        )
    return values


def as_2d(
    values: np.ndarray, name: str, dims: Sequence[int] | None = None
) -> np.ndarray:
    """Reshapes a signal to [T, D] and optionally selects columns.

    Args:
        values: Signal with frames along the first axis.
        name: Signal name, used in error messages.
        dims: Column indices to keep. All columns are kept when empty.

    Returns:
        The two-dimensional signal.

    Raises:
        status.DataDefectError: If an index in `dims` is out of range.
    """
    table = values if values.ndim > 1 else values[:, None]
    table = table.reshape(table.shape[0], -1)
    if dims:
        width = table.shape[1]
        out_of_range = [dim for dim in dims if dim < 0 or dim >= width]
        if out_of_range:
            raise status.DataDefectError(
                f"signal {name} has width {width}; indices {out_of_range} "
                "out of range",
                reason_code=reasons.EXT_MOTION_SIGNAL_INVALID,
                observed={
                    "signal": name,
                    "width": width,
                    "dims": list(dims),
                },
            )
        table = table[:, list(dims)]
    return table


def _quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Converts wxyz quaternions [..., 4] to rotation matrices [..., 3, 3].

    The quaternions are normalised first.

    Raises:
        ValueError: If a quaternion has zero norm.
    """
    norm = np.linalg.norm(quat, axis=-1)
    if np.any(norm < _ZERO_NORM):
        raise ValueError("zero-norm quaternion found")
    quat = quat / norm[..., None]
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.stack(
        [
            np.stack(
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - w * z),
                    2 * (x * z + w * y),
                ],
                -1,
            ),
            np.stack(
                [
                    2 * (x * y + w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - w * x),
                ],
                -1,
            ),
            np.stack(
                [
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ],
                -1,
            ),
        ],
        axis=-2,
    )


def _rot6d_to_rotmat(rot6d: np.ndarray) -> np.ndarray:
    """Converts rot6d [T, 6] to rotation matrices after Gram-Schmidt."""
    first = rot6d[:, 0:3]
    first = first / np.maximum(
        np.linalg.norm(first, axis=1, keepdims=True), _MIN_AXIS_NORM
    )
    second = (
        rot6d[:, 3:6]
        - np.sum(first * rot6d[:, 3:6], axis=1, keepdims=True) * first
    )
    second = second / np.maximum(
        np.linalg.norm(second, axis=1, keepdims=True), _MIN_AXIS_NORM
    )
    return rotations.rot6d_to_rotmat(
        np.concatenate([first, second], axis=1), validate=False
    )


def _split_pose(pose: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray]:
    """Splits a pose array by layout.

    Raises:
        ValueError: If the array shape does not fit the layout, the layout is
            unknown or a quaternion has zero norm.
    """
    if layout == "matrix_4x4":
        if pose.ndim != 3 or pose.shape[1:] != (4, 4):
            raise ValueError(f"expected [T,4,4], got {pose.shape}")
        return pose[:, :3, 3], pose[:, :3, :3]
    if pose.ndim != 2:
        raise ValueError(f"expected [T,D], got {pose.shape}")
    if layout in ("xyz_quat_wxyz", "xyz_quat_xyzw"):
        if pose.shape[1] < 7:
            raise ValueError(f"expected [T,>=7], got {pose.shape}")
        if layout == "xyz_quat_wxyz":
            quat = pose[:, 3:7]
        else:
            quat = pose[:, [6, 3, 4, 5]]
        return pose[:, 0:3], _quat_to_rotmat(quat)
    if layout == "xyz_rot6d":
        if pose.shape[1] < 9:
            raise ValueError(f"expected [T,>=9], got {pose.shape}")
        return pose[:, 0:3], _rot6d_to_rotmat(pose[:, 3:9])
    raise ValueError(f"unknown layout {layout} (allowed: {POSE_LAYOUTS})")


def split_pose(
    values: np.ndarray, layout: str, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Splits a pose signal into positions and rotation matrices.

    Quaternions and rot6d columns are normalised before conversion.

    Args:
        values: Pose signal of shape [T, D] or [T, 4, 4].
        layout: One of `POSE_LAYOUTS`.
        name: Signal name, used in error messages.

    Returns:
        A tuple of positions [T, 3] and rotation matrices [T, 3, 3].

    Raises:
        status.DataDefectError: If the signal does not fit the layout.
    """
    pose = np.asarray(values, dtype=np.float64)
    try:
        return _split_pose(pose, layout)
    except ValueError as exc:
        raise status.DataDefectError(
            f"pose signal {name} does not match layout {layout}: {exc}",
            reason_code=reasons.EXT_MOTION_SIGNAL_INVALID,
            observed={
                "signal": name,
                "shape": list(pose.shape),
                "layout": layout,
            },
            suggestion=(
                "Check the pose_layout parameter and the signal dim layout"
            ),
        ) from exc


def rot_angle(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Returns the element-wise geodesic angle between rotations, in radians."""
    relative = np.einsum("...ji,...jk->...ik", rot_a, rot_b)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))


def robust_threshold(values: np.ndarray, tau: float) -> float:
    """Returns median + tau * MAD as a robust upper baseline.

    Args:
        values: Sample values.
        tau: Number of scaled median absolute deviations above the median.

    Returns:
        The threshold, or positive infinity for an empty sample.
    """
    if values.size == 0:
        return float("inf")
    median = float(np.median(values))
    mad = max(
        float(np.median(np.abs(values - median))) * stats.MAD_SCALE,
        stats.MAD_FLOOR,
    )
    return median + tau * mad


def spike_frames(
    step_size: np.ndarray,
    reversal: np.ndarray,
    two_step_size: np.ndarray,
    threshold: float,
    return_ratio: float,
) -> np.ndarray:
    """Flags the frames at the tip of an out-and-back spike.

    A frame is a spike when the step into it and the step out of it both
    exceed `threshold`, point in opposite directions, and the two steps
    together end up close to where they started.

    Args:
        step_size: Magnitude of every step, shape [n - 1].
        reversal: Product (or dot product) of consecutive steps, shape
            [n - 2]. Negative values mean the direction reversed.
        two_step_size: Magnitude of the displacement over two consecutive
            steps, shape [n - 2].
        threshold: Lower bound of both step magnitudes.
        return_ratio: Upper bound of `two_step_size` relative to the first of
            the two steps.

    Returns:
        A boolean array of shape [n]. The first and last frame are never
        flagged.
    """
    n_steps = step_size.size
    flags = np.zeros(n_steps + 1, dtype=bool)
    if n_steps < 2:
        return flags
    step_in, step_out = step_size[:-1], step_size[1:]
    flags[1:-1] = (
        (step_in > threshold)
        & (step_out > threshold)
        & (reversal < 0)
        & (two_step_size < return_ratio * step_in)
    )
    return flags


def _declared_timeline(view: protocols.EpisodeView, signal: str) -> str | None:
    """Returns the timeline the signal metadata declares, if any."""
    try:
        return view.signal_spec(signal).frame
    except Exception:  # noqa: BLE001
        # Incomplete metadata is not a finding of these checks; the caller
        # moves on to the next timeline candidate.
        return None


def _timeline_seconds(
    view: protocols.EpisodeView,
    timeline: str,
    signal: str,
    n_frames: int,
    *,
    explicit: bool,
) -> np.ndarray | None:
    """Reads one timeline as seconds.

    Args:
        view: Episode view to read from.
        timeline: Timeline id.
        signal: Signal the timeline is resolved for.
        n_frames: Number of frames of the signal.
        explicit: Whether the plan named this timeline for the signal.

    Returns:
        Timestamps in seconds, or None when the timeline is unusable and the
        next candidate should be tried.

    Raises:
        status.EvidenceInsufficientError: If an explicitly named timeline has
            the wrong length, or the timestamps are not strictly increasing.
    """
    try:
        payload = view.load_timestamps(timeline)
    except Exception:  # noqa: BLE001
        # A missing or corrupt timeline file only rules out this candidate.
        return None
    stamps = payload.get("timestamp_ns") if isinstance(payload, dict) else None
    if not isinstance(stamps, list) or len(stamps) != n_frames:
        if not explicit:
            return None
        raise status.EvidenceInsufficientError(
            f"timeline {timeline} assigned to signal {signal} does not "
            f"match the signal frame count {n_frames}",
            reason_code=reasons.EXT_MOTION_TIMELINE_UNAVAILABLE,
            observed={
                "signal": signal,
                "timeline": timeline,
                "timeline_length": len(stamps)
                if isinstance(stamps, list)
                else None,
            },
        )
    seconds = np.asarray(stamps, dtype=np.float64) / 1e9
    if n_frames > 1 and np.any(np.diff(seconds) <= 0):
        raise status.EvidenceInsufficientError(
            f"timeline {timeline} is not strictly increasing; cannot "
            "convert to real time (FMT-010 judges timestamp monotonicity)",
            reason_code=reasons.EXT_MOTION_TIMELINE_UNAVAILABLE,
            observed={"signal": signal, "timeline": timeline},
        )
    return seconds


def resolve_times(
    view: protocols.EpisodeView,
    signal: str,
    n_frames: int,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, str, str]:
    """Resolves the real time of every frame of a signal.

    Timelines are tried in this order: the one `params["timelines"]` names
    for the signal, the one the signal metadata declares, then ``state``. A
    timeline is usable when its length equals `n_frames`. Without a usable
    timeline the time is derived from `params["fps"]`.

    Args:
        view: Episode view to read from.
        signal: Signal name.
        n_frames: Number of frames of the signal.
        params: Plan parameters of the operator.

    Returns:
        A tuple of the times in seconds starting at zero, the timeline id and
        a description of where the times came from.

    Raises:
        status.EvidenceInsufficientError: If no timeline is usable and no fps
            is given, the explicitly named timeline has the wrong length, or
            the timestamps are not strictly increasing.
    """
    named = (params.get("timelines") or {}).get(signal)
    declared = _declared_timeline(view, signal)
    candidates: list[str] = [named] if named else []
    for timeline in (declared, _FALLBACK_TIMELINE):
        if timeline and timeline not in candidates:
            candidates.append(timeline)
    for timeline in candidates:
        seconds = _timeline_seconds(
            view, timeline, signal, n_frames, explicit=timeline == named
        )
        if seconds is not None:
            return (
                seconds - seconds[0],
                timeline,
                f"timestamps/{timeline}.json",
            )
    fps = params.get("fps")
    if fps:
        return (
            np.arange(n_frames, dtype=np.float64) / float(fps),
            declared or _FALLBACK_TIMELINE,
            f"fps={fps} (derived)",
        )
    raise status.EvidenceInsufficientError(
        f"signal {signal} has no usable timeline and no fps given; "
        "cannot check against real time",
        reason_code=reasons.EXT_MOTION_TIMELINE_UNAVAILABLE,
        observed={"signal": signal, "candidates": candidates},
        suggestion=(
            "Have the converter write timestamps/<timeline>.json and "
            "declare it in signal_specs.frame, or pass fps"
        ),
    )


def runs_with_time(mask: np.ndarray, times: np.ndarray) -> list[dict[str, Any]]:
    """Describes every run of True frames with its time span.

    Args:
        mask: Boolean frame mask.
        times: Time of every frame, in seconds.

    Returns:
        One dict per run with the inclusive frame range (`start`, `end`), the
        start and end time and the duration in seconds.
    """
    described = []
    for start, stop in runs.true_runs(mask):
        end = stop - 1
        described.append(
            {
                "start": int(start),
                "end": int(end),
                "t_start_s": float(times[start]),
                "t_end_s": float(times[end]),
                "duration_s": float(times[end] - times[start]),
            }
        )
    return described


def frame_mask(
    op_id: str,
    asset: str,
    timeline_id: str,
    mask: np.ndarray,
    *,
    usage: str = "audit",
    gate: bool = False,
) -> reporting.MaskEvidence:
    """Builds a frame mask that spans the whole timeline.

    Args:
        op_id: Operator id, used as the prefix of the mask id.
        asset: Asset the mask refers to.
        timeline_id: Timeline the frames are indexed on.
        mask: Boolean frame mask.
        usage: Mask usage, ``audit`` or ``defect``.
        gate: Whether a defect mask takes part in gating. Ignored for other
            usages.

    Returns:
        The mask evidence with inclusive run-length encoding.
    """
    return reporting.MaskEvidence(
        mask_id=f"{op_id}:{asset}",
        asset_id=asset,
        domain="state_frame",
        timeline_id=timeline_id,
        time_base="frame_index",
        length=int(mask.shape[0]),
        usage=usage,
        denominator_ref=reporting.full_axis_denominator(timeline_id),
        rle=runs.bool_to_rle(np.asarray(mask, dtype=bool)),
        participates_in_gate=bool(gate and usage == "defect"),
    )
