# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-022: long idle head and tail of an episode.

Locates the idle frames before the first and after the last manipulation
event of the selected motion signals and reports them as a suggested
exclusion window. Nothing is trimmed automatically.
FLT-004 covers static segments in the middle of an episode.

Two idle modes are available:

*   `step` (default): a transition between adjacent frames is a
    manipulation event when any dimension changes by at least
    `static_threshold`. Frames outside the first and last event are idle.
    Frames covered by a hold signal (value >= 0.5) count as a stable grasp
    and are not idle. The idle frames are reported as an audit mask.
*   `endpoint_delta`: the leading frames whose largest per-dimension offset
    from the first frame stays within `static_threshold` are waiting frames,
    and likewise the trailing frames relative to the last frame. The counts
    include the first and last frame themselves. Waiting frames are reported
    as a sampling-exclusion mask, and the report passes with a warning when
    waiting extends beyond the two endpoint frames.

Streams recorded independently, such as the joint states of the left and
right arm, may differ slightly in length. They are accepted when the
difference from the reference axis is at most `length_tolerance_ratio` (3%
by default). In `endpoint_delta` mode each stream is judged on its own
timeline and the results are merged onto the reference axis by timestamp, or
by frame count when a stream has no timeline. In `step` mode the streams are
cut to their common length first.

When the configured timeline is absent and `fps` is set, time is derived
from the nominal frame rate. Idle durations are then estimates, which
`details.time_source` records.
"""

import copy
import dataclasses
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.operators.ext_task import common
from audition.operators.ext_task import reasons

_STRING_LIST = {"type": "array", "items": {"type": "string"}}
# A hold signal at or above this value means the object is being held.
_HOLD_LEVEL = 0.5
_NS_PER_SECOND = 1e9


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Resolved plan parameters shared by both idle modes.

    Attributes:
        signals: Names of the motion signals.
        timeline_id: Identifier of the reference timeline.
        static_threshold: Largest change that still counts as no motion.
        max_idle_ratio: Largest accepted share of idle frames.
        length_tolerance_ratio: Largest accepted relative length difference
            between a stream and the reference axis.
        thresholds: The thresholds as they appear in the report.
    """

    signals: list[str]
    timeline_id: str
    static_threshold: float
    max_idle_ratio: float
    length_tolerance_ratio: float
    thresholds: dict[str, Any]

    @property
    def asset_id(self) -> str:
        """Returns the asset identifier used by the masks."""
        return "+".join(self.signals)


@dataclasses.dataclass(frozen=True)
class _EndpointWaiting:
    """Waiting frames of one signal at the two ends of its own axis.

    Attributes:
        head_frames: Number of leading frames near the first frame.
        tail_frames: Number of trailing frames near the last frame.
        head_end_ns: Time at which the signal leaves the first frame, or
            None when the signal has no usable timeline.
        tail_start_ns: Time from which the signal stays near the last frame,
            or None when the signal has no usable timeline.
    """

    head_frames: int
    tail_frames: int
    head_end_ns: int | None
    tail_start_ns: int | None


class IdleBoundaryCheck(protocols.Operator):
    """Checks how much of an episode is idle at its head and tail.

    Verdict:
        warn: The idle share exceeds `max_idle_ratio`, no manipulation event
            is found at all, or the evidence is unusable (absent signal or
            timeline, incompatible lengths, non-finite values).
        pass: Otherwise. In `endpoint_delta` mode a passing report carries a
            warning when waiting frames were excluded.

    The check never fails an episode and always attaches the idle or waiting
    frames as a mask that does not take part in the gate.

    Plan parameters (see `params_spec`):
        signals: Motion signals in which manipulation events are searched.
        timeline_id: Reference timeline.
        fps: Nominal frame rate used when the timeline is absent.
        static_threshold: Largest change that still counts as no motion.
        length_tolerance_ratio: Accepted relative length difference between
            independently recorded streams.
        idle_mode: Either `step` or `endpoint_delta`.
        hold_signals: Signals that mark a stable grasp (`step` mode only).
        max_idle_ratio: Largest accepted share of idle frames.
    """

    operator_id = "EXT-022"
    variant_id = "mbdf"
    version = "0.4.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "signals": {**_STRING_LIST, "minItems": 1},
                "timeline_id": {"type": "string", "default": "state"},
                "fps": copy.deepcopy(common.FPS_SPEC),
                "static_threshold": {
                    "type": "number",
                    "minimum": 0,
                    "default": 1e-3,
                },
                "length_tolerance_ratio": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.03,
                    "description": (
                        "Allowed length difference ratio of independent "
                        "capture streams relative to the reference axis "
                        "(default 3%)"
                    ),
                },
                "idle_mode": {
                    "type": "string",
                    "enum": ["step", "endpoint_delta"],
                    "default": "step",
                    "description": (
                        "step = locate the first/last manipulation event from "
                        "frame-to-frame change; endpoint_delta = legacy "
                        "EndpointWaitingCheck (offset from the first/last "
                        "frame)"
                    ),
                },
                "hold_signals": {**_STRING_LIST, "default": []},
                "max_idle_ratio": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.3,
                },
            },
            "required": ["signals"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the signals and the timeline that are read.

        The timeline is not declared when a frame rate allows the fallback
        to a frame axis.
        """
        params = self.params
        return protocols.AssetRequirements(
            signals=tuple(params.get("signals") or ())
            + tuple(params.get("hold_signals") or ()),
            timelines=common.timeline_requirements(
                params.get("timeline_id", "state"), params.get("fps")
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the idle head and tail of an episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass or warn report with the idle frames attached as a mask.

        Raises:
            status.EvidenceInsufficientError: If the context has no view, or
                a signal or the time base is absent or unusable.
        """
        params = self.params
        view = common.require_view(ctx)
        signals = list(params["signals"])
        timeline_id = params.get("timeline_id", "state")
        static_threshold = float(params.get("static_threshold", 1e-3))
        max_idle_ratio = float(params.get("max_idle_ratio", 0.3))

        timestamps, details = common.load_time_base(
            view, timeline_id, fps=params.get("fps"), signal=signals[0]
        )
        tolerance = float(params.get("length_tolerance_ratio", 0.03))
        mode = str(params.get("idle_mode") or "step")
        settings = _Settings(
            signals=signals,
            timeline_id=timeline_id,
            static_threshold=static_threshold,
            max_idle_ratio=max_idle_ratio,
            length_tolerance_ratio=tolerance,
            thresholds={
                "static_threshold": static_threshold,
                "max_idle_ratio": max_idle_ratio,
                "idle_mode": mode,
                "length_tolerance_ratio": tolerance,
            },
        )
        if mode == "endpoint_delta":
            return _evaluate_endpoint_delta(view, settings, timestamps, details)
        return _evaluate_step(
            view,
            settings,
            list(params.get("hold_signals") or []),
            timestamps,
            details,
        )


def _evaluate_step(
    view: protocols.EpisodeView,
    settings: _Settings,
    hold_names: list[str],
    timestamps: np.ndarray,
    details: dict[str, Any],
) -> reporting.OperatorReport:
    """Evaluates the `step` idle mode.

    Args:
        view: Episode view.
        settings: Resolved plan parameters.
        hold_names: Names of the hold signals.
        timestamps: Time base in nanoseconds.
        details: Description of the time base, attached to the report.

    Returns:
        A pass or warn report carrying the idle frames as an audit mask.
    """
    signals = settings.signals
    # Motion and hold signals are independent streams, so both are checked
    # against the tolerance and cut to the common length, whichever is
    # shorter.
    n_frames = common.check_lengths(
        view,
        signals + hold_names,
        int(timestamps.shape[0]),
        settings.length_tolerance_ratio,
    )
    timestamps = timestamps[:n_frames]
    motion = common.load_motion(
        view, signals, expected_len=n_frames, truncate=True
    )
    holding = _holding_frames(view, hold_names, n_frames)
    active = np.flatnonzero(
        ~common.static_transitions(motion, settings.static_threshold)
    )
    if active.size == 0:
        idle = ~holding
        return common.judged(
            "warn",
            reasons.EXT_TASK_NO_ACTIVE_EVENT,
            "selected signals are static throughout; no credible "
            "manipulation event found",
            detail=(
                "Cannot locate first/last manipulation events; this may be a "
                "genuinely static task or a stalled recording; review with "
                "video"
            ),
            observed={"n_frames": n_frames, "signals": signals},
            thresholds=settings.thresholds,
            impact={"ratio": float(idle.mean()) if n_frames else 0.0},
            masks=[_idle_mask(settings, idle)],
            details=details,
        )

    first, last = int(active[0]), int(active[-1])
    head, tail = _boundary_idle(first, last, holding)
    idle = head | tail
    ratio = float(idle.mean())
    bounds = common.task_bounds_ns(common.task_context(common.load_meta(view)))
    observed = {
        "n_frames": n_frames,
        "first_active_frame": first,
        "last_active_frame": last + 1,
        "head_idle_frames": int(head.sum()),
        "tail_idle_frames": int(tail.sum()),
        "head_idle_s": _span_seconds(head, timestamps),
        "tail_idle_s": _span_seconds(tail, timestamps),
        "idle_ratio": ratio,
        "hold_protected_frames": int(holding.sum()),
        "task_bounds_ns": list(bounds) if bounds else None,
    }
    mask = _idle_mask(settings, idle)
    max_ratio = settings.max_idle_ratio
    if ratio > max_ratio:
        return common.judged(
            "warn",
            reasons.EXT_TASK_IDLE_BOUNDARY_LONG,
            f"head/tail idle ratio {ratio:.1%} exceeds {max_ratio:.0%}; "
            "suggested exclusion windows are in the audit mask",
            detail=(
                f"head idle {observed['head_idle_frames']} frames"
                f" ({observed['head_idle_s']:.2f}s), "
                f"tail idle {observed['tail_idle_frames']} frames"
                f" ({observed['tail_idle_s']:.2f}s). Not trimmed "
                "automatically: waiting, steady grasping or observation time "
                "required by the task need review before deciding."
            ),
            observed=observed,
            thresholds=settings.thresholds,
            impact={"ratio": ratio},
            masks=[mask],
            details=details,
            suggestion=(
                "After review, exclude the masked intervals from training "
                "sampling as needed"
            ),
        )
    return common.passed(
        f"head/tail idle ratio {ratio:.1%}, within {max_ratio:.0%}",
        observed=observed,
        thresholds=settings.thresholds,
        masks=[mask],
        details=details,
    )


def _holding_frames(
    view: protocols.EpisodeView, hold_names: list[str], n_frames: int
) -> np.ndarray:
    """Returns a `bool[T]` array of the frames in which an object is held."""
    if not hold_names:
        return np.zeros(n_frames, dtype=bool)
    hold = common.load_motion(
        view, hold_names, expected_len=n_frames, truncate=True
    )
    return np.any(hold >= _HOLD_LEVEL, axis=1)


def _boundary_idle(
    first: int, last: int, holding: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Marks the idle frames before the first and after the last event.

    Args:
        first: Index of the first active transition. Motion starts at this
            frame.
        last: Index of the last active transition. Motion ends at frame
            `last + 1`.
        holding: `bool[T]` array of the frames in which an object is held.

    Returns:
        The head and tail idle frames as two `bool[T]` arrays. The head
        stops at the first held frame and the tail starts after the last
        held frame, so a stable grasp is not counted as idle.
    """
    n_frames = holding.shape[0]
    head = np.zeros(n_frames, dtype=bool)
    head[:first] = True
    tail = np.zeros(n_frames, dtype=bool)
    tail[last + 2 :] = True
    head_hold = np.flatnonzero(head & holding)
    if head_hold.size:
        head[head_hold[0] :] = False
    tail_hold = np.flatnonzero(tail & holding)
    if tail_hold.size:
        tail[: tail_hold[-1] + 1] = False
    return head, tail


def _span_seconds(flags: np.ndarray, timestamps: np.ndarray) -> float:
    """Returns the time in seconds spanned by the flagged frames.

    The span runs from the first flagged frame to the frame after the last
    flagged one, or to the last frame of the axis if there is none.
    """
    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return 0.0
    end = min(indices[-1] + 1, timestamps.shape[0] - 1)
    return float(timestamps[end] - timestamps[indices[0]]) / _NS_PER_SECOND


def _idle_mask(settings: _Settings, idle: np.ndarray) -> reporting.MaskEvidence:
    """Builds the audit mask of the idle frames."""
    return common.audit_mask(
        "EXT-022:idle_boundary", settings.asset_id, settings.timeline_id, idle
    )


def _evaluate_endpoint_delta(
    view: protocols.EpisodeView,
    settings: _Settings,
    timestamps: np.ndarray,
    details: dict[str, Any],
) -> reporting.OperatorReport:
    """Evaluates the `endpoint_delta` idle mode.

    Every signal is judged on its own axis. On the reference axis the
    leading wait ends when the first signal leaves its first frame, and the
    trailing wait starts when the last signal settles near its last frame,
    so all signals are waiting inside both ranges.

    Args:
        view: Episode view.
        settings: Resolved plan parameters.
        timestamps: Time base in nanoseconds on the reference axis.
        details: Description of the time base, attached to the report.

    Returns:
        A pass or warn report. Unless no signal moves, it carries the
        waiting frames as a sampling-exclusion mask.
    """
    signals = settings.signals
    threshold = settings.static_threshold
    n_frames = int(timestamps.shape[0])
    common.check_lengths(
        view, signals, n_frames, settings.length_tolerance_ratio
    )
    native = details.get("time_source", "").startswith("timeline:")
    per_signal = []
    moving = []
    for name in signals:
        stats, waiting = _signal_endpoint_waiting(view, name, threshold, native)
        per_signal.append(stats)
        if waiting is not None:
            moving.append(waiting)
    if not moving:
        return common.judged(
            "warn",
            reasons.EXT_TASK_NO_ACTIVE_EVENT,
            "selected signals never leave the first frame; no credible "
            "manipulation event found",
            detail=(
                "Stays within the first-frame waiting threshold throughout; "
                "this may be a genuinely static task or a stalled recording; "
                "review with video"
            ),
            observed={
                "n_frames": n_frames,
                "signals": signals,
                "per_signal": per_signal,
            },
            thresholds=settings.thresholds,
            details=details,
        )

    if all(waiting.head_end_ns is not None for waiting in moving):
        head_end_ns = min(waiting.head_end_ns for waiting in moving)
        tail_start_ns = max(waiting.tail_start_ns for waiting in moving)
        n_head = int(np.sum(timestamps < head_end_ns))
        n_tail = int(np.sum(timestamps >= tail_start_ns))
        merge = "timestamp"
    else:
        # Equal lengths or no native timeline: merge on the frame axis.
        n_head = min(waiting.head_frames for waiting in moving)
        n_tail = min(waiting.tail_frames for waiting in moving)
        merge = "frame_index"
    waiting_flags = np.zeros(n_frames, dtype=bool)
    waiting_flags[:n_head] = True
    if n_tail:
        waiting_flags[n_frames - n_tail :] = True
    n_waiting = int(waiting_flags.sum())
    ratio = float(waiting_flags.mean())
    observed = {
        "n_frames": n_frames,
        "head_idle_frames": n_head,
        "tail_idle_frames": n_tail,
        "leading_end_frame": n_head - 1,
        "trailing_start_frame": n_frames - n_tail,
        "n_invalid": n_waiting,
        "idle_ratio": ratio,
        "merge": merge,
        "per_signal": per_signal,
    }
    mask = dataclasses.replace(
        common.audit_mask(
            "EXT-022:endpoint_waiting",
            settings.asset_id,
            settings.timeline_id,
            waiting_flags,
        ),
        usage="sampling_exclusion",
    )
    max_ratio = settings.max_idle_ratio
    if ratio > max_ratio:
        return common.judged(
            "warn",
            reasons.EXT_TASK_IDLE_BOUNDARY_LONG,
            f"head/tail waiting ratio {ratio:.1%} exceeds {max_ratio:.0%}",
            detail=(
                f"head waiting {n_head} frames, tail waiting {n_tail} frames "
                f"(offset from first/last frame <= {threshold:g})"
            ),
            observed=observed,
            thresholds=settings.thresholds,
            impact={"ratio": ratio},
            masks=[mask],
            details=details,
            suggestion=(
                "After review, exclude the masked intervals from training "
                "sampling as needed"
            ),
        )
    report = common.passed(
        f"head/tail waiting {n_waiting} frames (head {n_head}, tail "
        f"{n_tail}), ratio {ratio:.1%}; sampling exclusion mask emitted",
        observed=observed,
        thresholds=settings.thresholds,
        masks=[mask],
        details=details,
    )
    # The first and last frame are at distance zero from themselves, so the
    # counts always include them. Warn only when waiting extends beyond
    # these two endpoint frames.
    if n_head > 1 or n_tail > 1:
        report.warnings = [
            {
                "code": reasons.EXT_TASK_ENDPOINT_WAITING,
                "message": (
                    f"excluded {n_waiting} head/tail waiting steps (head "
                    f"{n_head}, tail {n_tail})"
                ),
            }
        ]
    return report


def _signal_endpoint_waiting(
    view: protocols.EpisodeView, name: str, threshold: float, native: bool
) -> tuple[dict[str, Any], _EndpointWaiting | None]:
    """Measures the waiting frames of one signal on its own axis.

    Args:
        view: Episode view.
        name: Signal name.
        threshold: Largest offset from an endpoint frame that still counts
            as waiting.
        native: Whether the reference time base is a native timeline. Only
            then is the timeline of the signal looked up.

    Returns:
        A pair of the per-signal statistics for the report and the waiting
        frames. The latter is None when the signal never leaves its first
        frame and therefore constrains neither end.
    """
    values = common.load_motion(view, [name])
    length = values.shape[0]
    offset_from_first = np.max(np.abs(values - values[0]), axis=1)
    offset_from_last = np.max(np.abs(values - values[-1]), axis=1)
    near_first = offset_from_first <= threshold
    near_last = offset_from_last <= threshold
    stats = {
        "signal": name,
        "length": length,
        "max_joint_delta_from_first": float(offset_from_first.max()),
        "max_joint_delta_from_last": float(offset_from_last.max()),
    }
    if near_first.all():
        return stats, None
    # Index of the first frame that leaves the first-frame threshold.
    head_frames = int(np.argmin(near_first))
    # A signal that stays near its last frame throughout is waiting for its
    # whole length; argmin would report zero frames for it.
    if near_last.all():
        tail_frames = length
    else:
        tail_frames = int(np.argmin(near_last[::-1]))
    head_end_ns = None
    tail_start_ns = None
    own_timeline = common.signal_timeline(view, name) if native else None
    if own_timeline is not None and own_timeline.shape[0] == length:
        head_end_ns = int(own_timeline[head_frames])
        if tail_frames:
            tail_start_ns = int(own_timeline[length - tail_frames])
        else:
            tail_start_ns = int(own_timeline[-1]) + 1
    return stats, _EndpointWaiting(
        head_frames=head_frames,
        tail_frames=tail_frames,
        head_end_ns=head_end_ns,
        tail_start_ns=tail_start_ns,
    )
