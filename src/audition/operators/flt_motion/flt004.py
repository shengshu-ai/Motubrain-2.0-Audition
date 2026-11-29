# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FLT-004: prolonged stillness shared by all selected signals.

The selected signals are concatenated channel-wise. A transition between two
consecutive frames is still when every channel changes by less than
`static_threshold`. Runs of still transitions that last longer than
`max_static_seconds` are marked in a frame mask.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.mathutils import lengths
from audition.mathutils import runs
from audition.operators.flt_motion import _align
from audition.tools import motion_time

DEFAULT_SIGNALS = ("qpos_left", "qpos_right")

_STRING_LIST = {"type": "array", "items": {"type": "string"}}

# Slack on the duration comparison so that a run lasting exactly
# `max_static_seconds` is not flagged because of floating-point rounding.
_DURATION_EPSILON = 1e-9


@dataclasses.dataclass(frozen=True)
class _Stillness:
    """Stillness found in one episode.

    Attributes:
        static: Per-transition flags; True where every channel is still.
        static_runs: Runs of still transitions as `(start, end)` frame
            indices; the run covers the frames `start` to `end` inclusive.
        long_runs: The runs that last longer than the allowed duration.
        frame_mask: Per-frame flags; True for the frames inside a long run.
        static_ratio: Share of the transitions that are still.
    """

    static: np.ndarray
    static_runs: list[tuple[int, int]]
    long_runs: list[tuple[int, int]]
    frame_mask: np.ndarray
    static_ratio: float


class StaticFramesCheck(protocols.Operator):
    """Marks the frames in which all selected signals stay still for too long.

    The selected signals are aligned to one axis and concatenated. A
    transition is still when the absolute change of every channel is below
    `static_threshold` and the two frames are not separated by an acquisition
    gap. In `timestamp` mode the change is divided by the elapsed time, so the
    threshold is a rate. Runs of still transitions whose duration exceeds
    `max_static_seconds` are written to a frame mask.

    Verdict:
        pass: Always, when the check is not gated. The mask has the usage
            ``sampling_exclusion`` with a declared scale or ``audit`` with
            an observed scale. Neither mask takes part in gating.
        measurement: When `gate` is true and both a complete
            `quality_constraint` (source, version and description) and
            `affected_targets` are declared, the report carries no verdict;
            the mask has the usage ``defect`` and is judged per target later.
        fail: A selected signal is missing, the signal lengths differ by more
            than `length_tolerance_ratio`, or the sequence is empty.
        warn: The time base or the units needed to compare the signals are
            not declared.

    Plan parameters (see `params_spec`):
        signals: Signal keys that are checked together.
        discrete_signals: Signals among `signals` that are excluded from the
            comparison because they are not continuous.
        static_threshold: Largest per-channel change that counts as still.
        max_static_seconds: Longest stillness that is not marked.
        fps_nominal: Frame rate assumed in `nominal` time mode.
        time_mode, gap_factor, signal_scales: Time base and per-signal
            scales; see `motion_time.TIME_SPEC`.
        infer_signal_scales: When no fixed scales are given, estimate
            per-channel scales from the episode and produce an audit mask.
            This option is disabled when `gate` is requested.
        length_tolerance_ratio: Largest accepted relative difference between
            the signal lengths.
        gate: Whether the mask may take part in gating.
        quality_constraint: Declared requirement that justifies gating.
        affected_targets: Usage targets the mask applies to.
    """

    operator_id = "FLT-004"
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
                "quality_constraint": {"type": "object", "default": {}},
                "affected_targets": {**_STRING_LIST, "default": []},
                **motion_time.TIME_SPEC,
                "infer_signal_scales": {"type": "boolean", "default": False},
                "discrete_signals": {**_STRING_LIST, "default": []},
                "signals": {
                    **_STRING_LIST,
                    "default": list(DEFAULT_SIGNALS),
                },
                "fps_nominal": {
                    "type": "number",
                    "minimum": 0,
                    "default": 30.0,
                },
                "static_threshold": {
                    "type": "number",
                    "minimum": 0,
                    "default": 1e-3,
                },
                "max_static_seconds": {
                    "type": "number",
                    "minimum": 0,
                    "default": 1.5,
                },
                "length_tolerance_ratio": lengths.LENGTH_TOLERANCE_PARAM_SPEC,
                "gate": {
                    "type": "boolean",
                    "default": False,
                },
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Finds long runs of stillness and reports them as a frame mask.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or a measurement report when the check is
            gated. Both carry one mask over the reference axis.

        Raises:
            status.DataDefectError: If a signal is missing, the signal
                lengths cannot be aligned or the sequence is empty.
            status.EvidenceInsufficientError: If the time base or the units
                of the signals are not declared.
        """
        params = self.params
        signals = list(params.get("signals") or DEFAULT_SIGNALS)
        fps_nominal = float(params.get("fps_nominal", 30.0))
        static_threshold = float(params.get("static_threshold", 1e-3))
        max_static_seconds = float(params.get("max_static_seconds", 1.5))
        gate = bool(params.get("gate", False))
        constraint = params.get("quality_constraint") or {}
        targets = list(params.get("affected_targets") or [])
        gate = gate and bool(
            constraint.get("source")
            and constraint.get("version")
            and constraint.get("description")
            and targets
        )

        samples = _align.load_motion_samples(
            ctx.view,
            signals,
            params,
            infer_scales=bool(params.get("infer_signal_scales"))
            and not params.get("gate"),
        )
        aligned = samples.aligned
        threshold_frames = max(
            1, int(np.ceil(max_static_seconds * fps_nominal))
        )
        stillness = _find_stillness(
            samples,
            static_threshold,
            max_static_seconds,
            use_rate=params.get("time_mode", "timestamp") == "timestamp",
        )
        n_long_runs = len(stillness.long_runs)
        n_static_steps = int(stillness.static.sum())

        signal_name = "+".join(signals)
        usage = "defect" if gate else "sampling_exclusion"
        if samples.inferred_scales:
            usage = "audit"
        mask = reporting.MaskEvidence(
            mask_id=f"FLT-004:{signal_name}",
            asset_id=signal_name,
            domain="state_frame",
            timeline_id=aligned.timeline_id,
            time_base="frame_index",
            length=aligned.axis_len,
            usage=usage,
            denominator_ref=reporting.full_axis_denominator(
                aligned.timeline_id
            ),
            rle=runs.bool_to_rle(aligned.full_mask(stillness.frame_mask)),
            participates_in_gate=gate,
            affected_targets=targets,
        )

        details = {
            "timing": samples.timing,
            "signal_scales": samples.inferred_scales
            or params.get("signal_scales")
            or {},
            "signals": list(signals),
            "threshold": static_threshold,
            "max_static_seconds": max_static_seconds,
            "long_run_threshold_frames": int(threshold_frames),
            "n_static_steps": n_static_steps,
            "static_ratio": stillness.static_ratio,
            "n_runs": len(stillness.static_runs),
            "n_long_runs": n_long_runs,
            "max_run_len_frames": max(
                (end - start + 1 for start, end in stillness.static_runs),
                default=0,
            ),
            "long_runs_first10": [
                {
                    "start_frame": start,
                    "end_frame": end,
                    "len_frames": end - start + 1,
                    "len_steps": end - start,
                    "len_seconds": float(samples.dt[start:end].sum()),
                }
                for start, end in stillness.long_runs[:10]
            ],
        }
        if samples.inferred_scales:
            details["scale_source"] = "episode_observed"
        if aligned.record is not None:
            details["length_alignment"] = aligned.record

        if n_long_runs == 0:
            summary = "no long joint stillness detected"
        else:
            summary = (
                f"{n_long_runs} long joint-stillness segment(s) detected, "
                f"{int(stillness.frame_mask.sum())} frames in total"
            )

        if gate:
            return reporting.measurement_report(
                summary + "; quality constraint declared, pending "
                "per-purpose aggregation",
                masks=[mask],
                details=details,
                affected_targets=targets,
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=summary,
            affected_targets=targets,
            observed={
                "n_long_runs": n_long_runs,
                "n_static_steps": n_static_steps,
                "static_ratio": stillness.static_ratio,
            },
            thresholds={
                "static_threshold": static_threshold,
                "max_static_seconds": max_static_seconds,
                "threshold_frames": threshold_frames,
            },
            details=details,
            masks=[mask],
        )


def _find_stillness(
    samples: _align.MotionSamples,
    static_threshold: float,
    max_static_seconds: float,
    *,
    use_rate: bool,
) -> _Stillness:
    """Finds the still transitions and the runs that last too long.

    Args:
        samples: Aligned motion samples and their time base.
        static_threshold: Largest per-channel change that counts as still.
        max_static_seconds: Longest duration of a run that is not marked.
        use_rate: Whether to divide the change by the elapsed time before
            comparing it with the threshold.

    Returns:
        The stillness statistics. A sequence with fewer than two samples has
        no transitions and therefore no stillness.
    """
    n_steps = samples.n_steps
    frame_mask = np.zeros(n_steps, dtype=bool)
    if n_steps < 2:
        return _Stillness(
            static=np.zeros(0, dtype=bool),
            static_runs=[],
            long_runs=[],
            frame_mask=frame_mask,
            static_ratio=0.0,
        )
    change = np.abs(np.diff(samples.values, axis=0))
    if use_rate:
        change = change / samples.dt[:, None]
    static = np.all(change < static_threshold, axis=1) & samples.connected
    static_runs = runs.true_runs(static)
    long_runs = [
        (start, end)
        for start, end in static_runs
        if float(samples.dt[start:end].sum())
        > max_static_seconds + _DURATION_EPSILON
    ]
    # A run of transitions [start, end) spans the frames start..end.
    for start, end in long_runs:
        frame_mask[start : end + 1] = True
    return _Stillness(
        static=static,
        static_runs=static_runs,
        long_runs=long_runs,
        frame_mask=frame_mask,
        static_ratio=float(static.sum()) / float(static.shape[0]),
    )
