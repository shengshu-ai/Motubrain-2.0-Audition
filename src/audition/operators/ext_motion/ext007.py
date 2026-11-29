# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-007: speed and acceleration anomalies and spikes in motion signals.

The check derives the speed and acceleration of translations, rotations and
joints over real time, reports the unfiltered jerk, wraps the angle steps of
the joint columns the plan marks as periodic, reports raw magnitudes
separately from how long a limit was exceeded, and recognises single-frame
out-and-back spikes.
"""

from collections.abc import Sequence
import dataclasses
import math
import numbers
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_motion import _common
from audition.operators.ext_motion import reasons

KINDS = ("pose", "joint", "scalar")

_OPERATOR_ID = "EXT-007"
_DEFAULT_KIND = "scalar"
_DEFAULT_ROBUST_TAU = 8.0
_DEFAULT_SPIKE_RETURN_RATIO = 0.5
# Shorter signals are reported as too short and are not evaluated.
_MIN_FRAMES = 4
# Jerk is reported only when at least two samples of it exist.
_MIN_JERK_FRAMES = 5
_MAX_REPORTED_ITEMS = 50
_MAX_EVIDENCE_RUNS = 10
_MAX_EVIDENCE_FRAMES = 20
_LIMIT_KEYS = (
    "max_speed",
    "max_accel",
    "max_angular_speed_deg",
    "max_angular_accel_deg",
)
_ANGULAR_LIMIT_KEYS = ("max_angular_speed_deg", "max_angular_accel_deg")


class _DeclaredLimits:
    """Compares derivatives with the limits a channel declares.

    Args:
        spec: Channel declaration that may hold the limits.

    Attributes:
        hits: Mapping from limit key to the declared limit, the largest
            observed value and the number of samples above the limit. Only
            exceeded limits are listed, in the order they were checked.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self._spec = spec
        self.checked: dict[str, float] = {}
        self.hits: dict[str, dict[str, Any]] = {}

    def exceeded(self, key: str, values: np.ndarray) -> np.ndarray:
        """Returns which samples exceed the limit declared under `key`.

        Args:
            key: Limit key in the channel declaration.
            values: One-dimensional derivative samples.

        Returns:
            A boolean array shaped like `values`. It is all False when the
            channel does not declare the limit.
        """
        limit = self._spec.get(key)
        if limit is None:
            return np.zeros(values.shape[0], dtype=bool)
        limit = float(limit)
        self.checked[key] = limit
        over = values > limit
        if over.any():
            self.hits[key] = {
                "limit": limit,
                "max": float(values.max()),
                "n_over": int(over.sum()),
            }
        return over


@dataclasses.dataclass
class _Derivatives:
    """Derivative analysis of one channel with n frames.

    Attributes:
        metrics: Peak values and spike thresholds for the report details.
        over_steps: Steps whose speed exceeds a declared limit, shape [n - 1].
        over_accels: Interior frames whose acceleration exceeds a declared
            limit, shape [n - 2].
        spikes: Frames at the tip of an out-and-back spike, shape [n].
    """

    metrics: dict[str, Any]
    over_steps: np.ndarray
    over_accels: np.ndarray
    spikes: np.ndarray


@dataclasses.dataclass
class _ChannelResult:
    """Outcome of checking one channel.

    Attributes:
        record: Diagnostic entry for the report details.
        mask: Audit mask of limit violations and spikes. None when the signal
            is too short to be evaluated.
        findings: Failure descriptions, limit violations before spikes.
    """

    record: dict[str, Any]
    mask: reporting.MaskEvidence | None = None
    findings: list[reporting.FailureDescription] = dataclasses.field(
        default_factory=list
    )


class MotionDerivativeCheck(protocols.Operator):
    """Checks real-time derivatives of motion signals for limits and spikes.

    Verdict:

    * A channel exceeds one of the limits it declares (`max_speed`,
      `max_accel`, `max_angular_speed_deg`, `max_angular_accel_deg`): warn
      with ``EXT_MOTION_DERIVATIVE_LIMIT_EXCEEDED``. Whether the motion
      leaves the device envelope is judged by EXT-009.
    * A spike, meaning two consecutive steps that point in opposite
      directions, both exceed the spike threshold and together return close
      to where they started: warn with ``EXT_MOTION_SPIKE_DETECTED``.
    * Missing or too-short channels leave verification incomplete. The
      check is inapplicable when none of the declared signals exists.
      Otherwise it passes when all evaluated checks have no findings.

    The `role` of a channel (command, measured or contact) is copied to the
    report unchanged, and channels are never combined into one decision. All
    masks are audit masks.

    Plan parameters (see `params_spec`):
        channels: Channel declarations. Each one has `signal` and `kind`
            (pose, joint or scalar) and may have `layout`, `dims`,
            `wrap_dims`, `role`, `max_speed`, `max_accel`,
            `max_angular_speed_deg`, `max_angular_accel_deg` and
            `spike_step`.
        pose_layout: Pose layout of pose channels that declare none.
        robust_tau: Number of scaled median absolute deviations above the
            median step that defines the automatic spike threshold.
        spike_return_ratio: Largest two-step displacement, relative to the
            first step, that still counts as returning.
        timelines: Explicit mapping from signal to timeline id.
        fps: Frame rate used to derive time when no timeline is available.
    """

    operator_id = _OPERATOR_ID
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
            "properties": {
                "channels": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "object"},
                    "description": (
                        "[{signal, kind: pose|joint|scalar, layout?, dims?, "
                        "wrap_dims?, role: command|measured|contact|unknown, "
                        "max_speed?, max_accel?, max_angular_speed_deg?, "
                        "max_angular_accel_deg?, spike_step?}]"
                    ),
                },
                "pose_layout": _common.pose_layout_spec(),
                "robust_tau": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_ROBUST_TAU,
                },
                "spike_return_ratio": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": _DEFAULT_SPIKE_RETURN_RATIO,
                },
                "timelines": _common.timelines_spec(),
                "fps": _common.fps_spec(),
            },
            "required": ["channels"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the signals of all well-formed channel declarations."""
        return protocols.AssetRequirements(
            signals=tuple(
                spec["signal"]
                for spec in self.params.get("channels") or []
                if isinstance(spec, dict) and spec.get("signal")
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks every declared channel whose signal exists in the episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass or warn report with one audit mask per evaluated channel,
            or a not-applicable report when no declared signal exists.

        Raises:
            status.DataDefectError: If the context has no view or a signal
                does not match its declaration.
            status.EvidenceInsufficientError: If a signal holds non-finite
                values or its real time cannot be resolved.
        """
        params = self.params
        specs = list(params["channels"])
        try:
            _validate_channels(specs)
        except ValueError as exc:
            message = str(exc)
            return reporting.OperatorReport.make(
                execution_status="error",
                reason_code=reasons.EXT_MOTION_CHANNEL_CONFIG_INVALID,
                summary=f"Invalid motion channel configuration: {message}",
                error={
                    "type": "ValueError",
                    "kind": "configuration",
                    "message": message,
                },
            )
        view = _common.require_view(ctx)
        tau = float(params.get("robust_tau", _DEFAULT_ROBUST_TAU))
        return_ratio = float(
            params.get("spike_return_ratio", _DEFAULT_SPIKE_RETURN_RATIO)
        )
        missing = _common.missing_signals(view, [s["signal"] for s in specs])
        present = [spec for spec in specs if spec["signal"] not in missing]
        if not present:
            return _common.not_applicable(
                "none of the declared motion signals exist; "
                "velocity/acceleration check not applicable",
                missing_signals=missing,
            )
        results = [
            _check_channel(view, spec, params, tau, return_ratio)
            for spec in present
        ]
        records = [result.record for result in results]
        findings = [
            finding for result in results for finding in result.findings
        ]
        evaluated = [
            record for record in records if record["status"] == "evaluated"
        ]
        short = [
            record["signal"]
            for record in records
            if record["status"] == "too_short"
        ]
        verification = None
        summary = (
            f"{len(findings)} velocity/acceleration limit violation(s) "
            "or spike finding(s)."
        )
        if missing or short:
            verification = "partial" if evaluated else "unverified"
            coverage_gap = (
                f"{len(missing)} declared signal(s) missing and "
                f"{len(short)} channel(s) shorter than {_MIN_FRAMES} frames."
            )
            findings.append(
                _common.failure(
                    "Motion check coverage incomplete",
                    coverage_gap,
                    status.EVIDENCE_INSUFFICIENT,
                    observed={
                        "missing_signals": missing,
                        "too_short_signals": short,
                    },
                )
            )
            summary += f" {coverage_gap}"
        limits_coverage = _limits_summary(evaluated)
        return _common.finish(
            failures=findings,
            verdict_when_failed="warn",
            pass_summary=(
                f"No spikes detected in {len(evaluated)} motion signal(s). "
                f"{limits_coverage}"
            ),
            fail_summary=f"{summary} {limits_coverage}",
            observed={
                record["signal"]: {
                    "n_spikes": record.get("n_spikes"),
                    "limit_hits": sorted(record.get("limit_hits") or {}),
                }
                for record in records
            },
            thresholds={"robust_tau": tau, "spike_return_ratio": return_ratio},
            masks=[
                result.mask for result in results if result.mask is not None
            ],
            details={"per_signal": records, "missing_signals": missing},
            verification_status=verification,
        )


def _limits_summary(records: list[dict[str, Any]]) -> str:
    """Describes limit coverage from channels evaluated in this episode."""
    if not records:
        return "Velocity/acceleration limits were not evaluated."
    limited = sum(bool(record["limits_checked"]) for record in records)
    if not limited:
        return "There were no velocity/acceleration limits declared."
    return (
        f"Declared velocity/acceleration limits were checked on {limited} "
        f"of {len(records)} evaluated signal(s)."
    )


def _validate_channels(specs: list[Any]) -> None:
    """Rejects missing channel bindings and invalid or unsupported limits."""
    for index, spec in enumerate(specs):
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("signal"), str)
            or not spec["signal"].strip()
            or spec.get("kind", _DEFAULT_KIND) not in KINDS
        ):
            raise ValueError(
                f"channels[{index}] must contain signal and kind ∈ {KINDS}: "
                f"{spec!r}"
            )
        for key in _LIMIT_KEYS:
            limit = spec.get(key)
            if limit is None:
                continue
            if key in _ANGULAR_LIMIT_KEYS and spec.get("kind") != "pose":
                raise ValueError(f"channels[{index}].{key} requires kind=pose")
            if (
                isinstance(limit, bool)
                or not isinstance(limit, numbers.Real)
                or not math.isfinite(limit)
                or limit < 0
            ):
                raise ValueError(
                    f"channels[{index}].{key} must be finite and nonnegative"
                )


def _check_channel(
    view: protocols.EpisodeView,
    spec: dict[str, Any],
    params: dict[str, Any],
    tau: float,
    return_ratio: float,
) -> _ChannelResult:
    """Checks the derivatives and spikes of one channel.

    Args:
        view: Episode view to read from.
        spec: Channel declaration.
        params: Plan parameters of the operator.
        tau: Multiplier of the automatic spike threshold.
        return_ratio: Largest relative two-step displacement of a spike.

    Returns:
        The diagnostic record, the audit mask and the findings of the channel.
    """
    name = spec["signal"]
    kind = spec.get("kind", _DEFAULT_KIND)
    values = _common.load_array(view, name)
    n_frames = values.shape[0]
    record = {
        "signal": name,
        "kind": kind,
        "role": spec.get("role", "unknown"),
        "n_frames": n_frames,
    }
    if n_frames < _MIN_FRAMES:
        record["status"] = "too_short"
        return _ChannelResult(record=record)
    times, timeline, time_source = _common.resolve_times(
        view, name, n_frames, params
    )
    record.update(timeline=timeline, time_source=time_source)
    dt = np.diff(times)
    limits = _DeclaredLimits(spec)
    if kind == "pose":
        layout = spec.get("layout") or params.get(
            "pose_layout", _common.DEFAULT_POSE_LAYOUT
        )
        xyz, rot = _common.split_pose(values, layout, name)
        derivatives = _pose_derivatives(
            xyz, rot, dt, spec, limits, tau, return_ratio
        )
    else:
        table = _common.as_2d(values, name, spec.get("dims"))
        derivatives = _column_derivatives(
            table, dt, spec, limits, tau, return_ratio
        )
    record.update(derivatives.metrics)

    over_frames = _frames_of_steps(n_frames, derivatives.over_steps)
    over_frames[1:-1] |= derivatives.over_accels
    over_runs = _common.runs_with_time(over_frames, times)
    spikes = derivatives.spikes
    spike_indices = np.where(spikes)[0]
    n_spikes = int(spikes.sum())
    record.update(
        status="evaluated",
        limits_checked=limits.checked,
        limit_hits=limits.hits,
        limit_runs=over_runs[:_MAX_REPORTED_ITEMS],
        spike_frames=spike_indices[:_MAX_REPORTED_ITEMS].tolist(),
        n_spikes=n_spikes,
        jerk_note=(
            "Jerk is an unfiltered third-order difference amplified "
            "by noise; for reference only"
        ),
    )
    result = _ChannelResult(
        record=record,
        mask=_common.frame_mask(
            _OPERATOR_ID, name, timeline, over_frames | spikes
        ),
    )
    if limits.hits:
        longest = max(run["duration_s"] for run in over_runs)
        result.findings.append(
            _common.failure(
                f"{name} velocity/acceleration exceeds declared limits: "
                f"{sorted(limits.hits)}",
                f"real-time derivatives exceed limits in {len(over_runs)} "
                "run(s), longest "
                f"{longest:.3f}s(role={record['role']})",
                reasons.EXT_MOTION_DERIVATIVE_LIMIT_EXCEEDED,
                observed=limits.hits,
                evidence={"runs": over_runs[:_MAX_EVIDENCE_RUNS]},
                suggestion=(
                    "Review separately for command/measured/contact events; "
                    "see EXT-009 for device envelope checks"
                ),
            )
        )
    if spikes.any():
        result.findings.append(
            _common.failure(
                f"{name}: {n_spikes} out-and-back spike(s) detected",
                "two adjacent steps in opposite directions, both above "
                "threshold, returning to the start after two steps; "
                "likely a single-frame outlier; "
                "interpret together with the sampling interval",
                reasons.EXT_MOTION_SPIKE_DETECTED,
                observed={"n_spikes": n_spikes},
                evidence={
                    "frames": spike_indices[:_MAX_EVIDENCE_FRAMES].tolist()
                },
                suggestion=(
                    "Check the raw records and timestamps of the "
                    "affected frames"
                ),
            )
        )
    return result


def _pose_derivatives(
    xyz: np.ndarray,
    rot: np.ndarray,
    dt: np.ndarray,
    spec: dict[str, Any],
    limits: _DeclaredLimits,
    tau: float,
    return_ratio: float,
) -> _Derivatives:
    """Analyses the translation and rotation of a pose channel.

    Args:
        xyz: Positions of shape [n, 3].
        rot: Rotation matrices of shape [n, 3, 3].
        dt: Time between consecutive frames in seconds, shape [n - 1].
        spec: Channel declaration.
        limits: Limit tracker of the channel; exceeded limits are recorded.
        tau: Multiplier of the automatic spike threshold.
        return_ratio: Largest relative two-step displacement of a spike.

    Returns:
        Limit violations, spikes and peak values. Angular quantities are in
        degrees.
    """
    n_frames = xyz.shape[0]
    dt_mid = (dt[:-1] + dt[1:]) / 2
    step = np.diff(xyz, axis=0)
    velocity = step / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    accel = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / dt_mid
    rotation_steps = _rotation_steps_deg(rot)
    angle_deg = np.linalg.norm(rotation_steps, axis=1)
    angular_velocity = rotation_steps / dt[:, None]
    angular_speed = angle_deg / dt
    angular_accel = (
        np.linalg.norm(np.diff(angular_velocity, axis=0), axis=1) / dt_mid
    )
    over_steps = limits.exceeded("max_speed", speed) | limits.exceeded(
        "max_angular_speed_deg", angular_speed
    )
    over_accels = limits.exceeded("max_accel", accel) | limits.exceeded(
        "max_angular_accel_deg", angular_accel
    )

    step_size = np.linalg.norm(step, axis=1)
    threshold = float(
        spec.get("spike_step") or _common.robust_threshold(step_size, tau)
    )
    spikes = _common.spike_frames(
        step_size,
        np.sum(step[:-1] * step[1:], axis=1),
        np.linalg.norm(xyz[2:] - xyz[:-2], axis=1),
        threshold,
        return_ratio,
    )
    # A rotation angle has no sign, so every pair of rotation steps counts as
    # a reversal and only the two-step angle decides whether it came back.
    rotation_threshold = _common.robust_threshold(angle_deg, tau)
    spikes |= _common.spike_frames(
        angle_deg,
        -np.ones(n_frames - 2),
        np.rad2deg(_common.rot_angle(rot[:-2], rot[2:])),
        rotation_threshold,
        return_ratio,
    )
    if n_frames >= _MIN_JERK_FRAMES:
        jerk = (
            np.linalg.norm(
                np.diff(np.diff(velocity, axis=0) / dt_mid[:, None], axis=0),
                axis=1,
            )
            / dt[1:-1]
        )
    else:
        jerk = np.zeros(0)
    metrics = {
        "max_speed": float(speed.max()),
        "max_accel": float(accel.max()),
        "max_angular_speed_deg": float(angular_speed.max()),
        "max_angular_accel_deg": float(angular_accel.max()),
        "max_jerk": float(jerk.max()) if jerk.size else None,
        "spike_threshold": threshold,
        "spike_threshold_rotation_deg": rotation_threshold,
    }
    return _Derivatives(
        metrics=metrics,
        over_steps=over_steps,
        over_accels=over_accels,
        spikes=spikes,
    )


def _rotation_steps_deg(rot: np.ndarray) -> np.ndarray:
    """Returns shortest rotation vectors on a common coordinate frame."""
    relative = rot[1:] @ np.swapaxes(rot[:-1], 1, 2)
    skew = 0.5 * np.column_stack(
        (
            relative[:, 2, 1] - relative[:, 1, 2],
            relative[:, 0, 2] - relative[:, 2, 0],
            relative[:, 1, 0] - relative[:, 0, 1],
        )
    )
    sine = np.linalg.norm(skew, axis=1)
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
    angle = np.arctan2(sine, cosine)
    factor = np.divide(angle, sine, out=np.ones_like(angle), where=sine > 1e-12)
    steps = skew * factor[:, None]
    # Near pi the skew part loses precision. The eigenvector of the
    # symmetric part with eigenvalue one is the rotation axis.
    near_pi = (cosine < 0) & (sine < 1e-6)
    if near_pi.any():
        matrices = relative[near_pi]
        _, vectors = np.linalg.eigh(
            (matrices + np.swapaxes(matrices, 1, 2)) / 2
        )
        axes = vectors[:, :, -1]
        direction = np.where(np.sum(axes * skew[near_pi], axis=1) < 0, -1, 1)
        steps[near_pi] = axes * (angle[near_pi] * direction)[:, None]
    return np.rad2deg(steps)


def _column_derivatives(
    table: np.ndarray,
    dt: np.ndarray,
    spec: dict[str, Any],
    limits: _DeclaredLimits,
    tau: float,
    return_ratio: float,
) -> _Derivatives:
    """Analyses a joint or scalar channel column by column.

    Args:
        table: Signal of shape [n, D].
        dt: Time between consecutive frames in seconds, shape [n - 1].
        spec: Channel declaration.
        limits: Limit tracker of the channel; exceeded limits are recorded.
        tau: Multiplier of the automatic spike threshold.
        return_ratio: Largest relative two-step displacement of a spike.

    Returns:
        Limit violations, spikes and per-column peak values. A limit applies
        to the largest column of each sample.
    """
    n_frames = table.shape[0]
    dt_mid = (dt[:-1] + dt[1:]) / 2
    step = _wrapped_steps(table, spec.get("wrap_dims"))
    velocity = step / dt[:, None]
    accel = np.abs(np.diff(velocity, axis=0)) / dt_mid[:, None]
    over_steps = limits.exceeded("max_speed", np.abs(velocity).max(axis=1))
    over_accels = limits.exceeded("max_accel", accel.max(axis=1))

    spikes = np.zeros(n_frames, dtype=bool)
    thresholds = []
    for column in range(table.shape[1]):
        column_step = step[:, column]
        step_size = np.abs(column_step)
        threshold = float(
            spec.get("spike_step") or _common.robust_threshold(step_size, tau)
        )
        thresholds.append(threshold)
        spikes |= _common.spike_frames(
            step_size,
            column_step[:-1] * column_step[1:],
            np.abs(column_step[:-1] + column_step[1:]),
            threshold,
            return_ratio,
        )
    if n_frames >= _MIN_JERK_FRAMES:
        jerk = (
            np.abs(np.diff(np.diff(velocity, axis=0) / dt_mid[:, None], axis=0))
            / dt[1:-1, None]
        )
    else:
        jerk = np.zeros((0, 1))
    metrics = {
        "max_speed_per_dim": np.abs(velocity).max(axis=0).tolist(),
        "max_accel_per_dim": accel.max(axis=0).tolist(),
        "max_jerk_per_dim": jerk.max(axis=0).tolist() if jerk.size else None,
        "spike_threshold_per_dim": thresholds,
        "wrap_dims": list(spec.get("wrap_dims") or []),
    }
    return _Derivatives(
        metrics=metrics,
        over_steps=over_steps,
        over_accels=over_accels,
        spikes=spikes,
    )


def _wrapped_steps(
    table: np.ndarray, wrap_dims: Sequence[int] | None
) -> np.ndarray:
    """Returns frame-to-frame steps, wrapping periodic columns to [-pi, pi]."""
    step = np.diff(table, axis=0)
    if wrap_dims:
        columns = list(wrap_dims)
        step[:, columns] = np.arctan2(
            np.sin(step[:, columns]), np.cos(step[:, columns])
        )
    return step


def _frames_of_steps(n_frames: int, step_mask: np.ndarray) -> np.ndarray:
    """Marks both end frames of every flagged step."""
    frames = np.zeros(n_frames, dtype=bool)
    frames[:-1] |= step_mask
    frames[1:] |= step_mask
    return frames
