# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-007: pose shape, rotation validity and binding to a real timeline.

Poses are parsed only by the declared layout. Invalid rotations and an
existing but invalid timeline are defects. The timeline comes from an explicit
parameter or from the `timeline_id` of the signal's data description; when
there is none, the result is an unverified warning.
"""

import json
from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import rotations
from audition.mathutils import runs
from audition.operators.fmt_action import _common

FMT_POSE_SHAPE_INVALID = "FMT_POSE_SHAPE_INVALID"
FMT_POSE_TIMELINE_MISMATCH = "FMT_POSE_TIMELINE_MISMATCH"
FMT_POSE_ROTATION_INVALID = "FMT_POSE_ROTATION_INVALID"

LAYOUTS = ("xyz_quat", "rot6d", "rotmat_xyz", "matrix_4x4")
_EXPECTED_SHAPE = {
    "xyz_quat": "[T,7]",
    "rot6d": "[T,9]",
    "rotmat_xyz": "[T,12]",
    "matrix_4x4": "[T,4,4]",
}
_LAST_DIM = {"xyz_quat": 7, "rot6d": 9, "rotmat_xyz": 12}
_AFFECTED_TARGETS = ("pose_geometry", "action")


class RawPoseShapeTimelineCheck(protocols.Operator):
    """Checks raw pose tensors against their declared layout and timeline.

    Every signal must have the shape of the declared layout, hold a valid
    rotation and only finite values in every frame, and match its timeline:
    same length and timestamps that never decrease.

    The check fails when the layout is not supported or a shape does not fit
    it (``FMT_POSE_SHAPE_INVALID``), when an existing timeline is unreadable,
    has another length or goes backwards (``FMT_POSE_TIMELINE_MISMATCH``), or
    when any frame holds an invalid rotation (``FMT_POSE_ROTATION_INVALID``).
    Invalid frames are reported as a gating defect mask on the timeline of
    the signal. A missing signal is reported as ``MISSING_REQUIRED_ASSET``,
    which the framework downgrades to an unverified warning. When shapes and
    rotations are valid but a signal has no timeline, the verdict is an
    unverified warning because time consistency could not be checked.
    Otherwise the check passes.

    Plan parameters (see `params_spec`):
        signals: Pose signal keys in the state container.
        layout: Layout of every signal: `xyz_quat` ([T, 7]), `rot6d`
            ([T, 9], xyz then rot6d), `rotmat_xyz` ([T, 12], flattened
            rotation matrix then xyz) or `matrix_4x4` ([T, 4, 4]).
        supported_layouts: Layouts the plan accepts; `layout` must be one of
            them.
        quat_order: Quaternion component order of `xyz_quat`, `wxyz` or
            `xyzw`.
        timeline_id: Timeline to check every signal against. When empty, the
            timeline of each signal's data description is used.
        rotation_atol: Absolute tolerance of the rotation validity checks.
    """

    operator_id = "FMT-007"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["signals"],
            "properties": {
                "signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "default": ["endpose_left"],
                },
                "layout": {
                    "type": "string",
                    "enum": list(LAYOUTS),
                    "default": "xyz_quat",
                },
                "supported_layouts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(LAYOUTS),
                },
                "quat_order": {
                    "type": "string",
                    "enum": ["wxyz", "xyzw"],
                    "default": "wxyz",
                },
                "timeline_id": {"type": "string", "default": ""},
                "rotation_atol": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "default": 1e-3,
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the pose signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple(self.params.get("signals", ()))
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks shape, rotation validity and timeline of every signal.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, a failing report when frames hold invalid
            rotations, or an unverified warning when a timeline is absent.

        Raises:
            status.DataDefectError: If a signal is missing, a shape does not
                fit the layout, or an existing timeline is invalid.
        """
        params = self.params
        signals = list(params.get("signals", ["endpose_left"]))
        layout = params.get("layout", "xyz_quat")
        supported = list(params.get("supported_layouts", LAYOUTS))
        quat_order = params.get("quat_order", "wxyz")
        atol = float(params.get("rotation_atol", 1e-3))

        arrays = _common.load_required(ctx, signals, self.operator_id)
        _common.raise_problems(
            FMT_POSE_SHAPE_INVALID,
            "pose tensor shape does not match the declared layout",
            _shape_problems(signals, arrays, layout, supported),
            observed={"layout": layout},
            suggestion="check that the converter pose output layout matches "
            "the plan declaration",
        )

        per_signal: dict[str, dict[str, Any]] = {}
        timeline_problems: list[dict[str, Any]] = []
        masks: list[reporting.MaskEvidence] = []
        for signal in signals:
            poses = np.asarray(arrays[signal], dtype=np.float64)
            frames = int(poses.shape[0])
            timeline_id = self._resolve_timeline(ctx, signal)
            checked, problem = _check_timeline(
                ctx.view, signal, timeline_id, frames
            )
            if problem:
                timeline_problems.append(problem)
            invalid = _invalid_rotation_frames(poses, layout, quat_order, atol)
            n_invalid = int(invalid.sum())
            per_signal[signal] = {
                "frames": frames,
                "shape": _common.shape_of(poses),
                "layout": layout,
                "timeline_id": timeline_id,
                "timeline_checked": checked,
                "invalid_rotation_frames": n_invalid,
            }
            if n_invalid and timeline_id:
                masks.append(self._invalid_mask(signal, timeline_id, invalid))
        _common.raise_problems(
            FMT_POSE_TIMELINE_MISMATCH,
            "pose inconsistent with the time axis",
            [
                problem
                for problem in timeline_problems
                if problem["kind"] != "timeline_missing"
            ],
            observed={"signals": per_signal},
            suggestion="check timestamps/{id}.json against pose frame count "
            "and timestamp monotonicity",
        )
        return _build_report(len(signals), per_signal, masks, layout, atol)

    def _resolve_timeline(
        self, ctx: protocols.EvaluationContext, signal: str
    ) -> str:
        """Returns the timeline id of a signal, or "" when there is none.

        The `timeline_id` parameter takes precedence over the timeline of the
        signal's data description.
        """
        explicit = self.params.get("timeline_id") or ""
        if explicit:
            return explicit
        try:
            described = ctx.view.describe_data(
                dataview.DataRef("signal", signal)
            ).timeline_id
        except (status.InfrastructureError, AttributeError, TypeError):
            described = None
        return described if isinstance(described, str) and described else ""

    def _invalid_mask(
        self, signal: str, timeline_id: str, invalid: np.ndarray
    ) -> reporting.MaskEvidence:
        """Builds the gating defect mask of the invalid frames of a signal."""
        return reporting.MaskEvidence(
            mask_id=f"{self.operator_id}:{signal}:invalid_rotation",
            asset_id=signal,
            domain="state_frame",
            timeline_id=timeline_id,
            time_base="frame_index",
            length=int(invalid.shape[0]),
            usage="defect",
            denominator_ref=reporting.full_axis_denominator(timeline_id),
            rle=runs.bool_to_rle(invalid),
            participates_in_gate=True,
            affected_targets=list(_AFFECTED_TARGETS),
        )


def _shape_ok(poses: np.ndarray, layout: str) -> bool:
    """Returns whether a non-empty pose array has the shape of the layout."""
    if poses.ndim == 0 or poses.shape[0] < 1:
        return False
    if layout == "matrix_4x4":
        return poses.ndim == 3 and poses.shape[1:] == (4, 4)
    return poses.ndim == 2 and poses.shape[1] == _LAST_DIM[layout]


def _shape_problems(
    signals: list[str],
    arrays: dict[str, np.ndarray],
    layout: str,
    supported: list[str],
) -> list[dict[str, Any]]:
    """Describes the signals whose layout is unsupported or shape is wrong."""
    problems: list[dict[str, Any]] = []
    for signal in signals:
        poses = arrays[signal]
        if layout not in supported or layout not in LAYOUTS:
            problems.append(
                {
                    "signal": signal,
                    "kind": "layout_unsupported",
                    "layout": layout,
                    "supported_layouts": supported,
                }
            )
        elif not _shape_ok(poses, layout):
            problems.append(
                {
                    "signal": signal,
                    "kind": "shape",
                    "layout": layout,
                    "shape": _common.shape_of(poses),
                    "expected": _EXPECTED_SHAPE[layout],
                }
            )
    return problems


def _rotmat_valid(matrices: np.ndarray, atol: float) -> np.ndarray:
    """Flags the valid rotation matrices of a `[T, 3, 3]` array.

    A matrix is valid when all entries are finite, `R^T R` equals the identity
    and the determinant equals 1, both within `atol`.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        gram = np.einsum("tji,tjk->tik", matrices, matrices)
        orthonormal = np.all(np.abs(gram - np.eye(3)) <= atol, axis=(1, 2))
        det = np.linalg.det(np.nan_to_num(matrices))
    return (
        orthonormal
        & (np.abs(det - 1.0) <= atol)
        & np.all(np.isfinite(matrices), axis=(1, 2))
    )


def _invalid_rotation_frames(
    poses: np.ndarray, layout: str, quat_order: str, atol: float
) -> np.ndarray:
    """Flags the frames with a non-finite entry or an invalid rotation.

    Args:
        poses: Pose array whose shape already fits `layout`.
        layout: One of `LAYOUTS`.
        quat_order: Quaternion component order, `wxyz` or `xyzw`.
        atol: Absolute tolerance of the rotation validity checks.

    Returns:
        A boolean array of shape `[T]`; True marks an invalid frame.
    """
    frames = poses.shape[0]
    non_finite = ~np.all(np.isfinite(poses.reshape(frames, -1)), axis=1)
    if layout == "xyz_quat":
        quats = poses[:, 3:7]
        if quat_order == "xyzw":
            quats = quats[:, [3, 0, 1, 2]]
        with np.errstate(invalid="ignore", over="ignore"):
            norms = np.linalg.norm(quats, axis=1)
        valid = np.isfinite(norms) & (np.abs(norms - 1.0) <= atol)
    elif layout == "rot6d":
        matrices = rotations.rot6d_to_rotmat(
            np.nan_to_num(poses[:, 3:9]), validate=False
        )
        valid = _rotmat_valid(matrices, atol)
    elif layout == "rotmat_xyz":
        valid = _rotmat_valid(poses[:, :9].reshape(frames, 3, 3), atol)
    else:  # matrix_4x4
        bottom_row = np.all(
            np.abs(poses[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])) <= atol,
            axis=1,
        )
        valid = _rotmat_valid(poses[:, :3, :3], atol) & bottom_row
    return non_finite | ~valid


def _check_timeline(
    view: protocols.EpisodeView, signal: str, timeline_id: str, frames: int
) -> tuple[bool, dict[str, Any] | None]:
    """Compares the length and order of a timeline with a pose signal.

    Args:
        view: Episode view that loads the timeline.
        signal: Pose signal key, used in the problem description.
        timeline_id: Timeline to load; "" when the signal has none.
        frames: Number of pose frames.

    Returns:
        A `(checked, problem)` pair. `checked` is False when the timeline is
        absent. `problem` describes what is wrong, or is None when the
        timeline is consistent with the signal.
    """
    if not timeline_id:
        return False, {"signal": signal, "kind": "timeline_missing"}
    base = {"signal": signal, "timeline_id": timeline_id}
    try:
        payload = view.load_timestamps(timeline_id)
    except status.InfrastructureError:
        return False, {**base, "kind": "timeline_missing"}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return True, {
            **base,
            "kind": "timeline_unreadable",
            "error": str(exc),
        }
    stamps = payload.get("timestamp_ns") if isinstance(payload, dict) else None
    if not isinstance(stamps, list) or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in stamps
    ):
        return True, {
            **base,
            "kind": "timeline_unreadable",
            "error": "missing numeric list timestamp_ns",
        }
    if len(stamps) != frames:
        return True, {
            **base,
            "kind": "length_mismatch",
            "frames": frames,
            "timeline_length": len(stamps),
        }
    steps = np.diff(np.asarray(stamps, dtype=np.float64))
    if not np.isfinite(stamps).all() or np.any(steps < 0):
        return True, {
            **base,
            "kind": "non_monotonic",
            "first_index": int(np.argmax(steps < 0)) + 1,
            "n_decreasing": int(np.sum(steps < 0)),
        }
    return True, None


def _build_report(
    n_signals: int,
    per_signal: dict[str, dict[str, Any]],
    masks: list[reporting.MaskEvidence],
    layout: str,
    atol: float,
) -> reporting.OperatorReport:
    """Builds the final report from the per-signal measurements.

    Args:
        n_signals: Number of configured signals.
        per_signal: Measurements of every signal, by signal key.
        masks: Defect masks of the invalid frames.
        layout: Declared pose layout.
        atol: Absolute tolerance of the rotation validity checks.

    Returns:
        A failing report when any frame is invalid, an unverified warning
        when a timeline was not checked, and a passing report otherwise.
    """
    n_invalid = sum(
        entry["invalid_rotation_frames"] for entry in per_signal.values()
    )
    observed = {"signals": per_signal}
    timeline_unchecked = any(
        not entry["timeline_checked"] for entry in per_signal.values()
    )
    common = {
        "observed": observed,
        "thresholds": {"rotation_atol": atol},
        "masks": masks,
        "details": {"layout": layout},
        "affected_targets": list(_AFFECTED_TARGETS),
    }
    if n_invalid:
        summary = (
            f"{n_invalid} frames contain invalid rotations or non-finite values"
        )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="fail",
            disposition="rework",
            reason_code=FMT_POSE_ROTATION_INVALID,
            summary=summary,
            evidence={
                "coverage_complete": not timeline_unchecked,
                "verification_performed": not timeline_unchecked,
            },
            failures=[
                reporting.FailureDescription(
                    summary=summary,
                    detail="rotation violates the validity condition of the "
                    "declared representation",
                    reason_code=FMT_POSE_ROTATION_INVALID,
                    observed=observed,
                    suggestion="fix the pose values; do not mask the raw "
                    "anomaly with normalization alone",
                )
            ],
            **common,
        )
    if timeline_unchecked:
        return reporting.unverified_report(
            "pose shape and rotation valid, but no time-axis "
            "evidence; temporal consistency not verified",
            **common,
        )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=f"{n_signals} pose signals meet shape, rotation and "
        "time-axis requirements",
        **common,
    )
