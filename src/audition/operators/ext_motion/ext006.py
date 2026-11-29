# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-006: missing gripper open/close records.

Each gripper side is checked on its own. The check looks at the dynamic range
over the whole episode and over fixed time windows, and at the encoder
validity flags (the ``<signal>__valid__`` companion signal). The result is
compared with the sides the task expects to actuate, which the plan declares
in `expected_active_sides` from the task semantics.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.mathutils import runs
from audition.operators.ext_motion import _common
from audition.operators.ext_motion import reasons

_OPERATOR_ID = "EXT-006"
_DEFAULT_MIN_RANGE = 0.01
_DEFAULT_WINDOW_S = 2.0
_DEFAULT_MAX_INACTIVE_S = 10.0
_MAX_REPORTED_SEGMENTS = 50


def window_ranges(
    values: np.ndarray, times: np.ndarray, window_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the dynamic range of non-overlapping time windows.

    Args:
        values: Signal of shape [T, D].
        times: Time of every frame in seconds, shape [T].
        window_s: Window length in seconds.

    Returns:
        A tuple of the range of every window, shape [W], and the window index
        of every frame, shape [T]. The range of a window is the largest
        peak-to-peak value over the columns.
    """
    window_index = np.floor((times - times[0]) / window_s).astype(int)
    n_windows = int(window_index.max()) + 1 if window_index.size else 0
    ranges = np.zeros(n_windows)
    for window in range(n_windows):
        segment = values[window_index == window]
        if segment.shape[0]:
            ranges[window] = float(np.max(np.ptp(segment, axis=0)))
    return ranges, window_index


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Thresholds and expectations taken from the plan parameters.

    Attributes:
        expected_sides: Sides the task expects to actuate, or None when no
            expectation is declared.
        min_range: Lower bound of the dynamic range, in gripper units.
        window_s: Length of the time windows, in seconds.
        max_inactive_s: Shortest inactive stretch that is reported, in
            seconds.
    """

    expected_sides: list[str] | None
    min_range: float
    window_s: float
    max_inactive_s: float


@dataclasses.dataclass
class _SideResult:
    """Outcome of checking one gripper side.

    Attributes:
        record: Diagnostic entry for the report details.
        mask: Audit mask of invalid and inactive frames.
        finding: Failure description, or None when the side is acceptable.
        verdict: Verdict the finding calls for, ``fail`` or ``warn``.
    """

    record: dict[str, Any]
    mask: reporting.MaskEvidence
    finding: reporting.FailureDescription | None = None
    verdict: str | None = None


class GripperRecordingMissingCheck(protocols.Operator):
    """Checks that the open/close motion of each gripper was recorded.

    Verdict, decided per side:

    * No valid sample in the whole episode: fail when the task expects the
      side to actuate, warn otherwise. Both use
      ``EXT_MOTION_GRIPPER_RECORD_INVALID``.
    * An expected side whose dynamic range over the whole episode is below
      `min_range`: warn with ``EXT_MOTION_GRIPPER_NO_ACTUATION``. A constant
      signal can mean a missing record, but also a legitimate case such as
      holding an object throughout, so it is never a fail.
    * A constant side that is not expected to actuate, or any constant side
      when no expectation is declared: recorded only, because single-hand
      tasks and continuous holding cannot be ruled out.
    * Stretches whose windowed range stays below `min_range` for at least
      `max_inactive_s`: marked in an audit mask.

    The check passes when no side produces a finding and is not applicable
    when none of the declared gripper signals exists.

    Plan parameters (see `params_spec`):
        grippers: Mapping from side to gripper signal name.
        dims: Mapping from side to the signal columns to use. All columns
            are used by default.
        expected_active_sides: Sides the task expects to open and close.
            None means no expectation is declared.
        min_range: Lower bound of the dynamic range, in gripper units.
        window_s: Length of the non-overlapping time windows, in seconds.
        max_inactive_s: Shortest inactive stretch that enters the audit
            mask, in seconds.
        timelines: Explicit mapping from signal to timeline id.
        fps: Frame rate used to derive time when no timeline is available.
    """

    operator_id = _OPERATOR_ID
    data_kinds = ("robot", "umi")
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "grippers": {
                    "type": "object",
                    "minProperties": 1,
                    "description": (
                        "side → gripper signal name, "
                        "e.g. {left: gripper_left/joint_position}"
                    ),
                },
                "dims": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "side → list of dims to use; defaults to all dims"
                    ),
                },
                "expected_active_sides": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "default": None,
                    "description": (
                        "Sides expected to open/close for the task "
                        "or None when unspecified"
                    ),
                },
                "min_range": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_MIN_RANGE,
                    "description": "Minimum dynamic range (gripper units)",
                },
                "window_s": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "default": _DEFAULT_WINDOW_S,
                },
                "max_inactive_s": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_MAX_INACTIVE_S,
                },
                "timelines": _common.timelines_spec(),
                "fps": _common.fps_spec(),
            },
            "required": ["grippers"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the gripper signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple((self.params.get("grippers") or {}).values())
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks every declared gripper side that exists in the episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass, warn or fail report with one audit mask per side, or a
            not-applicable report when no declared signal exists.

        Raises:
            status.DataDefectError: If the context has no view or a signal
                does not match its declaration.
            status.EvidenceInsufficientError: If a signal holds non-finite
                values or its real time cannot be resolved.
        """
        params = self.params
        view = _common.require_view(ctx)
        grippers = dict(params["grippers"])
        settings = _Settings(
            expected_sides=params.get("expected_active_sides"),
            min_range=float(params.get("min_range", _DEFAULT_MIN_RANGE)),
            window_s=float(params.get("window_s", _DEFAULT_WINDOW_S)),
            max_inactive_s=float(
                params.get("max_inactive_s", _DEFAULT_MAX_INACTIVE_S)
            ),
        )
        present = {
            side: name
            for side, name in grippers.items()
            if not _common.missing_signals(view, [name])
        }
        if not present:
            return _common.not_applicable(
                "none of the declared gripper signals exist; "
                "gripper record check not applicable",
                missing_signals=list(grippers.values()),
            )
        results = [
            _check_side(view, side, name, params, settings)
            for side, name in present.items()
        ]
        records = [result.record for result in results]
        findings = [
            result.finding for result in results if result.finding is not None
        ]
        failed = any(result.verdict == "fail" for result in results)
        if failed:
            # The report takes its reason code from the first finding, so the
            # confirmed defects go ahead of the findings that need review.
            findings.sort(
                key=lambda finding: (
                    finding.reason_code
                    != reasons.EXT_MOTION_GRIPPER_RECORD_INVALID
                )
            )
        return _common.finish(
            failures=findings,
            verdict_when_failed="fail" if failed else "warn",
            pass_summary=(
                f"{len(records)} gripper side(s) show no missing records "
                "(constant sides are not expected to open/close, "
                "or no expectation declared)"
            ),
            fail_summary=(
                f"{len(findings)} gripper open/close record(s) missing or "
                "without actuation; "
                + (
                    "expected side has no valid samples over the entire episode"
                    if failed
                    else "needs review"
                )
            ),
            observed={
                record["side"]: {
                    "status": record["status"],
                    "full_range": record.get("full_range"),
                    "valid_ratio": record["valid_ratio"],
                }
                for record in records
            },
            thresholds={
                "min_range": settings.min_range,
                "window_s": settings.window_s,
                "max_inactive_s": settings.max_inactive_s,
            },
            masks=[result.mask for result in results],
            details={
                "per_side": records,
                "expected_active_sides": settings.expected_sides,
                "missing_sides": [
                    side for side in grippers if side not in present
                ],
            },
        )


def _check_side(
    view: protocols.EpisodeView,
    side: str,
    name: str,
    params: dict[str, Any],
    settings: _Settings,
) -> _SideResult:
    """Checks the validity flags and the dynamic range of one gripper side.

    Args:
        view: Episode view to read from.
        side: Side label from the `grippers` parameter.
        name: Gripper signal name.
        params: Plan parameters of the operator.
        settings: Thresholds and expectations.

    Returns:
        The diagnostic record, the audit mask and the finding of the side.
    """
    values = _common.as_2d(
        _common.load_array(view, name),
        name,
        (params.get("dims") or {}).get(side),
    )
    n_frames = values.shape[0]
    times, timeline, _ = _common.resolve_times(view, name, n_frames, params)
    validity = view.load_validity(name)
    if validity is not None:
        valid = runs.rle_to_bool(validity.rle, n_frames)
    else:
        valid = np.ones(n_frames, dtype=bool)
    expected = settings.expected_sides
    is_expected = None if expected is None else side in expected
    record = {
        "side": side,
        "signal": name,
        "expected_active": is_expected,
        "valid_ratio": float(valid.mean()) if n_frames else 0.0,
        "validity_declared": validity is not None,
    }
    flagged = ~valid
    finding = None
    verdict = None
    if not valid.any():
        record["status"] = "all_invalid"
        finding = _common.failure(
            f"{side}-side gripper {name} has no valid samples over the "
            "entire episode",
            "all encoder validity flags are invalid"
            + (
                " and the task declares this side must open/close"
                if is_expected
                else ""
            ),
            reasons.EXT_MOTION_GRIPPER_RECORD_INVALID,
            observed={"valid_ratio": 0.0},
            suggestion="Check the gripper encoder and capture pipeline",
        )
        verdict = "fail" if is_expected else "warn"
    else:
        full_range = float(np.max(np.ptp(values[valid], axis=0)))
        segments = _inactive_segments(values, times, valid, settings)
        for segment in segments:
            flagged[segment["start"] : segment["end"] + 1] = True
        constant = full_range < settings.min_range
        record.update(
            full_range=full_range,
            inactive_segments=segments[:_MAX_REPORTED_SEGMENTS],
            status="constant" if constant else "active",
        )
        if constant and is_expected:
            finding = _common.failure(
                f"{side}-side gripper dynamic range over the entire episode "
                f"{full_range:.4g} is below {settings.min_range}, "
                "but the task expects this side to open/close",
                "constant over the episode: may be missing records or a "
                "sustained grasp; review against visible open/close "
                "events",
                reasons.EXT_MOTION_GRIPPER_NO_ACTUATION,
                observed={"full_range": full_range},
                thresholds={"min_range": settings.min_range},
                suggestion=(
                    "Compare with open/close events visible in the "
                    "video to confirm whether records are missing"
                ),
            )
            verdict = "warn"
    mask = _common.frame_mask(_OPERATOR_ID, f"{side}:{name}", timeline, flagged)
    return _SideResult(
        record=record, mask=mask, finding=finding, verdict=verdict
    )


def _inactive_segments(
    values: np.ndarray,
    times: np.ndarray,
    valid: np.ndarray,
    settings: _Settings,
) -> list[dict[str, Any]]:
    """Finds the stretches in which the gripper stays inactive for too long.

    Windows are formed over the valid frames only. A window is inactive when
    its dynamic range is below `settings.min_range`.

    Args:
        values: Gripper signal of shape [T, D].
        times: Time of every frame in seconds.
        valid: Validity flag of every frame; at least one must be set.
        settings: Thresholds and expectations.

    Returns:
        The runs of inactive frames that last at least
        `settings.max_inactive_s`, with frame range and time span.
    """
    ranges, window_index = window_ranges(
        values[valid], times[valid], settings.window_s
    )
    inactive_windows = ranges < settings.min_range
    inactive_frames = np.zeros(values.shape[0], dtype=bool)
    inactive_frames[np.where(valid)[0]] = inactive_windows[window_index]
    return [
        segment
        for segment in _common.runs_with_time(inactive_frames, times)
        if segment["duration_s"] >= settings.max_inactive_s
    ]
