# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-009: end-effector motion outside the declared envelope.

The position, motion range, speed and angular speed of an end effector are
compared with an envelope that is declared for the device, the collection
method or the intended use. The envelope must be given explicitly in the
`envelope` parameter, with `envelope_id` for traceability. No robot arm limits
are built in: egocentric, UMI and real-robot data each need their own
baseline.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_motion import _common
from audition.operators.ext_motion import reasons

ENVELOPE_KEYS = (
    "position_min",
    "position_max",
    "max_range",
    "max_speed",
    "max_angular_speed_deg",
)

_OPERATOR_ID = "EXT-009"
_DEFAULT_MIN_VIOLATION_DURATION_S = 0.0
_MAX_REPORTED_RUNS = 50
_MAX_EVIDENCE_RUNS = 10
_OBSERVED_KEYS = (
    "position_min",
    "position_max",
    "range",
    "max_speed",
    "max_angular_speed_deg",
)


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Envelope and thresholds taken from the plan parameters.

    Attributes:
        envelope: Declared position, motion range and speed bounds.
        envelope_name: Envelope id for messages, or a placeholder.
        min_duration_s: Shortest violation that counts as a defect.
        gate: Whether the defect mask takes part in gating.
        layout: Pose layout of the signals.
    """

    envelope: dict[str, Any]
    envelope_name: str
    min_duration_s: float
    gate: bool
    layout: str


@dataclasses.dataclass
class _SignalResult:
    """Outcome of checking one pose signal.

    Attributes:
        record: Diagnostic entry for the report details.
        masks: The defect mask followed by the audit mask of short
            violations.
        finding: Failure description, or None when the signal stays inside
            the envelope.
    """

    record: dict[str, Any]
    masks: list[reporting.MaskEvidence]
    finding: reporting.FailureDescription | None = None


class EndEffectorEnvelopeCheck(protocols.Operator):
    """Checks end-effector poses against a declared motion envelope.

    The position box, the speed and the angular speed are checked per frame.
    The motion range, the peak-to-peak extent along each axis, is checked for
    the episode as a whole.

    Verdict per signal:

    * Frames leave the envelope for at least `min_violation_duration_s` in
      a row, or the motion range exceeds `max_range` on an axis: fail with
      ``EXT_MOTION_ENVELOPE_EXCEEDED``. The frames enter a defect mask that
      takes part in gating.
    * Shorter violations only enter an audit mask.
    * A speed bound with no adjacent samples remains unverified. The report
      records partial coverage if other bounds were evaluated.

    The check passes when no signal fails and is not applicable when none of
    the declared pose signals exists.

    Plan parameters (see `params_spec`):
        pose_signals: End-effector pose signals to check.
        pose_layout: Pose layout of the signals.
        envelope: Declared envelope with at least one of `position_min`,
            `position_max` and `max_range` (three values each), `max_speed`
            and `max_angular_speed_deg`.
        envelope_id: Where the envelope comes from: device, collection
            method or intended use.
        The envelope may include `scope: sanity` to label a broad numeric
        check separately from an explicitly declared device envelope.
        min_violation_duration_s: Shortest violation that counts as a
            defect, in seconds.
        gate: Whether the defect mask takes part in gating.
        timelines: Explicit mapping from signal to timeline id.
        fps: Frame rate used to derive time when no timeline is available.
    """

    operator_id = _OPERATOR_ID
    variant_id = "mbdf"
    version = "0.4.1"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        vector = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        }
        rate = {"type": "number", "minimum": 0}
        return {
            "type": "object",
            "properties": {
                "pose_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "pose_layout": _common.pose_layout_spec(),
                "envelope": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": False,
                    "properties": {
                        "position_min": vector,
                        "position_max": vector,
                        "max_speed": rate,
                        "max_angular_speed_deg": rate,
                        "max_range": {
                            **vector,
                            "type": ["number", "array"],
                            "minimum": 0,
                            "items": rate,
                        },
                        "scope": {"enum": ["declared", "sanity"]},
                    },
                    "description": (
                        "{position_min:[3], position_max:[3], max_range:[3], "
                        "max_speed, max_angular_speed_deg} "
                        "(at least one bound, optional scope: sanity)"
                    ),
                },
                "envelope_id": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "Envelope source label (device/capture method/purpose)"
                    ),
                },
                "min_violation_duration_s": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_MIN_VIOLATION_DURATION_S,
                },
                "gate": {"type": "boolean", "default": True},
                "timelines": _common.timelines_spec(),
                "fps": _common.fps_spec(),
            },
            "required": ["pose_signals", "envelope"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the pose signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple(self.params.get("pose_signals") or ())
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks every declared pose signal that exists in the episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass or fail report with a defect mask and an audit mask per
            signal, or a not-applicable report when no declared signal
            exists.

        Raises:
            ValueError: If the envelope is empty or has an unknown key.
            status.DataDefectError: If the context has no view or a signal
                does not match the pose layout.
            status.EvidenceInsufficientError: If a signal holds non-finite
                values or its real time cannot be resolved.
        """
        params = self.params
        view = _common.require_view(ctx)
        errors = protocols.validate_params_against_spec(
            params, self.params_spec()
        )
        if errors:
            raise ValueError("; ".join(errors))
        envelope = dict(params["envelope"])
        envelope_scope = envelope.pop("scope", "declared")
        if not envelope:
            raise ValueError(
                f"envelope requires at least one numeric bound: {ENVELOPE_KEYS}"
            )
        settings = _Settings(
            envelope=envelope,
            envelope_name=params.get("envelope_id") or "(unnamed)",
            min_duration_s=float(
                params.get(
                    "min_violation_duration_s",
                    _DEFAULT_MIN_VIOLATION_DURATION_S,
                )
            ),
            gate=bool(params.get("gate", True)),
            layout=params.get("pose_layout", _common.DEFAULT_POSE_LAYOUT),
        )
        present = [
            name
            for name in params["pose_signals"]
            if not _common.missing_signals(view, [name])
        ]
        if not present:
            return _common.not_applicable(
                "none of the declared end-effector pose signals exist; "
                "envelope check not applicable",
                missing_signals=list(params["pose_signals"]),
            )
        results = [
            _check_signal(view, name, params, settings) for name in present
        ]
        records = [result.record for result in results]
        findings = [
            result.finding for result in results if result.finding is not None
        ]
        counts = [n for row in records for n in row["sample_counts"].values()]
        verification = None
        has_violation = bool(findings)
        summary = (
            (
                f"{len(findings)} end-effector pose(s) exceeded the "
                f"envelope {settings.envelope_name}."
            )
            if has_violation
            else ""
        )
        if 0 in counts:
            verification = "partial" if any(counts) else "unverified"
            message = (
                "Speed bounds require two pose samples. See sample_counts "
                "for coverage of each bound."
            )
            findings.append(
                _common.failure(
                    "Envelope coverage incomplete",
                    message,
                    status.EVIDENCE_INSUFFICIENT,
                    observed={"bounds_without_samples": counts.count(0)},
                )
            )
            summary = f"{summary} {message}".strip()
        scope_note = (
            " The device workspace was not evaluated."
            if envelope_scope == "sanity"
            else ""
        )
        return _common.finish(
            failures=findings,
            verdict_when_failed="fail" if has_violation else "warn",
            verification_status=verification,
            pass_summary=(
                f"{len(records)} end-effector pose(s) did not "
                f"persistently exceed the envelope {settings.envelope_name}."
                f"{scope_note}"
            ),
            fail_summary=summary + scope_note,
            observed={
                record["signal"]: {
                    "n_defect_frames": record["n_defect_frames"],
                    "range_exceeded_axes": record["range_exceeded_axes"],
                }
                for record in records
            },
            thresholds={
                "envelope_id": params.get("envelope_id", ""),
                "envelope": envelope,
                "min_violation_duration_s": settings.min_duration_s,
            },
            masks=[mask for result in results for mask in result.masks],
            details={
                "per_signal": records,
                "envelope_scope": envelope_scope,
                "configured_bounds": sorted(envelope),
            },
        )


def _check_signal(
    view: protocols.EpisodeView,
    name: str,
    params: dict[str, Any],
    settings: _Settings,
) -> _SignalResult:
    """Compares one pose signal with the envelope.

    Args:
        view: Episode view to read from.
        name: Pose signal name.
        params: Plan parameters of the operator.
        settings: Envelope and thresholds.

    Returns:
        The diagnostic record, both masks and the finding of the signal.
    """
    envelope = settings.envelope
    values = _common.load_array(view, name)
    n_frames = values.shape[0]
    times, timeline, _ = _common.resolve_times(view, name, n_frames, params)
    xyz, rot = _common.split_pose(values, settings.layout, name)
    violating, counts = _position_violations(xyz, envelope)
    record = {
        "signal": name,
        "timeline": timeline,
        "sample_counts": {
            key: n_frames - 1
            if key in ("max_speed", "max_angular_speed_deg")
            else n_frames
            for key in envelope
        },
        "position_min": xyz.min(axis=0).tolist(),
        "position_max": xyz.max(axis=0).tolist(),
        "range": np.ptp(xyz, axis=0).tolist(),
    }
    if n_frames > 1:
        too_fast, rate_counts, peaks = _rate_violations(
            xyz, rot, times, envelope
        )
        record.update(peaks)
        counts.update(rate_counts)
        violating |= too_fast
    exceeded_axes = _range_exceeded_axes(xyz, envelope)

    violation_runs = _common.runs_with_time(violating, times)
    long_runs = [
        run
        for run in violation_runs
        if run["duration_s"] >= settings.min_duration_s
    ]
    defect = np.zeros(n_frames, dtype=bool)
    for run in long_runs:
        defect[run["start"] : run["end"] + 1] = True
    n_defect_frames = int(defect.sum())
    record.update(
        violation_kinds=counts,
        violation_runs=violation_runs[:_MAX_REPORTED_RUNS],
        n_defect_frames=n_defect_frames,
        range_exceeded_axes=exceeded_axes,
    )
    result = _SignalResult(
        record=record,
        masks=[
            _common.frame_mask(
                _OPERATOR_ID,
                f"{name}:defect",
                timeline,
                defect,
                usage="defect",
                gate=settings.gate and any(record["sample_counts"].values()),
            ),
            _common.frame_mask(
                _OPERATOR_ID, f"{name}:short", timeline, violating & ~defect
            ),
        ],
    )
    if long_runs or exceeded_axes:
        result.finding = _common.failure(
            f"{name} exceeds envelope {settings.envelope_name}",
            f"{len(long_runs)} violation run(s) lasting "
            f"≥{settings.min_duration_s}s ({n_defect_frames} frames); "
            f"violation frames by type {counts}; "
            f"axes exceeding motion range {exceeded_axes}",
            reasons.EXT_MOTION_ENVELOPE_EXCEEDED,
            observed={key: record.get(key) for key in _OBSERVED_KEYS},
            thresholds={
                "envelope": envelope,
                "min_violation_duration_s": settings.min_duration_s,
            },
            evidence={
                "runs": long_runs[:_MAX_EVIDENCE_RUNS],
                "mask_ref": f"{_OPERATOR_ID}:{name}:defect",
            },
            impact={
                "affected_frames": n_defect_frames,
                "ratio": float(defect.mean()) if n_frames else 0.0,
            },
            suggestion=(
                "Check that the envelope matches the device/capture method; "
                "exclude the affected windows once violations are confirmed"
            ),
        )
    return result


def _position_violations(
    xyz: np.ndarray, envelope: dict[str, Any]
) -> tuple[np.ndarray, dict[str, int]]:
    """Flags the frames whose position lies outside the declared box.

    Args:
        xyz: Positions of shape [T, 3].
        envelope: Declared envelope.

    Returns:
        A tuple of the violating frames and the number of violating frames
        per declared bound.
    """
    violating = np.zeros(xyz.shape[0], dtype=bool)
    counts: dict[str, int] = {}
    if "position_min" in envelope:
        lower = np.asarray(envelope["position_min"], dtype=float)
        below = np.any(xyz < lower, axis=1)
        counts["position_min"] = int(below.sum())
        violating |= below
    if "position_max" in envelope:
        upper = np.asarray(envelope["position_max"], dtype=float)
        above = np.any(xyz > upper, axis=1)
        counts["position_max"] = int(above.sum())
        violating |= above
    return violating, counts


def _rate_violations(
    xyz: np.ndarray,
    rot: np.ndarray,
    times: np.ndarray,
    envelope: dict[str, Any],
) -> tuple[np.ndarray, dict[str, int], dict[str, float]]:
    """Flags the frames next to a step that is faster than declared.

    Args:
        xyz: Positions of shape [T, 3] with T > 1.
        rot: Rotation matrices of shape [T, 3, 3].
        times: Time of every frame in seconds.
        envelope: Declared envelope.

    Returns:
        A tuple of the violating frames (both ends of every step that is too
        fast), the number of such steps per declared limit, and the peak
        speed and angular speed in degrees per second.
    """
    dt = np.diff(times)
    rates = {
        "max_speed": np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt,
        "max_angular_speed_deg": (
            np.rad2deg(_common.rot_angle(rot[:-1], rot[1:])) / dt
        ),
    }
    peaks = {key: float(rate.max()) for key, rate in rates.items()}
    violating = np.zeros(xyz.shape[0], dtype=bool)
    counts: dict[str, int] = {}
    for key, rate in rates.items():
        if key in envelope:
            over = rate > float(envelope[key])
            counts[key] = int(over.sum())
            violating[:-1] |= over
            violating[1:] |= over
    return violating, counts, peaks


def _range_exceeded_axes(
    xyz: np.ndarray, envelope: dict[str, Any]
) -> list[int]:
    """Returns the axes whose peak-to-peak extent exceeds `max_range`."""
    if "max_range" not in envelope:
        return []
    limit = np.broadcast_to(
        np.asarray(envelope["max_range"], dtype=float), (3,)
    )
    return [int(axis) for axis in np.where(np.ptp(xyz, axis=0) > limit)[0]]
