# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-015: nominal frame rate versus actual visual cadence.

Three kinds of evidence are combined for each camera:

*   Timestamp cadence. The median interval of the ``video_<camera>`` timeline
    gives the actual frame rate, which is compared with the nominal rate of
    the container. An interval longer than ``jump_factor`` times the median
    counts as a jump.
*   Visual cadence. A frame whose mean luma difference to its predecessor is
    at most ``repeat_diff_max`` counts as a repeated frame. Repeats whose
    spacing has a dominant period, which is typical of frame interpolation or
    upsampling, are reported as periodic repeats.
*   Without a timeline only the visual evidence is available, and the
    observed values note that the true sampling rate is unknown.

A normal exposure change cannot prove a frame-rate anomaly on its own, and
the uncertainty is kept when the true rate is unknown. Every finding is
therefore a warning that calls for an audit.
"""

from collections.abc import Mapping
import types
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.operators.ext_video import common
from audition.operators.ext_video import exposure
from audition.operators.ext_video import reasons

DEFAULTS: Mapping[str, float] = types.MappingProxyType(
    {
        "repeat_diff_max": 0.5,
        "fps_tolerance": 0.05,
        "jump_factor": 1.8,
        "periodic_repeat_ratio_min": 0.1,
        "periodic_dominance_min": 0.6,
    }
)

_MAX_REPORTED_FRAMES = 20


class FrameCadenceCheck(common.VideoOperator):
    """Checks that the visual cadence of a video matches its nominal rate.

    The verdict is ``warn`` when repeated frames recur with a dominant
    period, when the timeline contains interval jumps, when the frame rate
    derived from the timeline deviates from the nominal rate of the
    container by more than the tolerance, or when only a prefix of the video
    was decoded. Otherwise the verdict is ``pass``. The check never fails an
    episode, and it applies to every episode with the configured videos.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose videos are checked. Required.
        max_frames: Maximum number of frames to decode; 0 decodes all.
        pixel_stride: Spatial subsampling step applied to each frame.
        repeat_diff_max: Largest mean luma difference to the previous frame
            for which a frame counts as repeated.
        fps_tolerance: Allowed relative deviation of the timeline frame rate
            from the nominal rate.
        jump_factor: An interval longer than this multiple of the median
            interval counts as a jump.
        periodic_repeat_ratio_min: Smallest share of repeated frames for
            which periodic repeats are reported.
        periodic_dominance_min: Smallest share of repeat spacings equal to
            the most common spacing for which the repeats count as periodic.
    """

    operator_id = "EXT-015"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return common.make_spec(
            {
                "repeat_diff_max": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": DEFAULTS["repeat_diff_max"],
                },
                "fps_tolerance": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": DEFAULTS["fps_tolerance"],
                },
                "jump_factor": {
                    "type": "number",
                    "minimum": 1.0,
                    "default": DEFAULTS["jump_factor"],
                },
                "periodic_repeat_ratio_min": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": DEFAULTS["periodic_repeat_ratio_min"],
                },
                "periodic_dominance_min": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": DEFAULTS["periodic_dominance_min"],
                },
            }
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the visual and timestamp cadence of each camera video.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A report with one audit mask of repeated frames per camera, one
            of timestamp jumps per camera with a timeline, and a warning for
            each cadence anomaly.

        Raises:
            status.DependencyMissingError: If the video decoder is not
                installed.
            status.EvidenceInsufficientError: If the view or the cameras are
                missing, or a video cannot be decoded.
        """
        view = common.require_view(ctx)
        config = {
            key: float(self.param(key, default))
            for key, default in DEFAULTS.items()
        }
        max_frames, stride = self.decode_limits()
        outcome = common.Outcome()
        for camera in self.cameras():
            diffs = exposure.frame_diffs(
                view,
                camera,
                max_frames,
                stride,
                full_scan=exposure.full_scan_planned(ctx, camera, max_frames),
            )
            timestamps = common.video_timestamps(view, camera)
            axis_frames = common.axis_length(
                timestamps, diffs.size, view, camera
            )
            nominal_fps = common.video_info(view, camera).get("fps")
            observed: dict[str, Any] = {
                "decoded_frames": int(diffs.size),
                "axis_frames": axis_frames,
                "nominal_fps": float(nominal_fps) if nominal_fps else None,
                "timestamps_available": timestamps is not None,
            }
            self._check_repeats(
                camera, diffs, nominal_fps, config, observed, outcome
            )
            if timestamps is None or timestamps.size < 2:
                observed["uncertainty"] = (
                    "no video timeline; true sampling rate unknown, "
                    "visual evidence only"
                )
            else:
                self._check_timestamps(
                    camera, timestamps, nominal_fps, config, observed, outcome
                )
            outcome.per_camera[camera] = observed
        return common.build_report(
            self.operator_id,
            outcome,
            thresholds=config,
            pass_summary="no mismatch between fps and visual cadence",
        )

    def _check_repeats(
        self,
        camera: str,
        diffs: np.ndarray,
        nominal_fps: float | None,
        config: dict[str, float],
        observed: dict[str, Any],
        outcome: common.Outcome,
    ) -> None:
        """Records repeated frames and reports them when they are periodic.

        Args:
            camera: Camera being checked.
            diffs: Luma difference of each decoded frame to its predecessor.
            nominal_fps: Nominal frame rate of the container, if known.
            config: Effective thresholds.
            observed: Observed values of the camera, updated in place.
            outcome: Receives the repeat mask and the finding.
        """
        repeated = diffs <= config["repeat_diff_max"]
        repeat_frames = np.flatnonzero(repeated)
        repeat_ratio = float(repeated[1:].mean()) if diffs.size > 1 else 0.0
        period, dominance = _dominant_period(repeat_frames)
        observed["repeat_ratio"] = repeat_ratio
        observed["repeat_frames"] = int(repeat_frames.size)
        observed["repeat_period_frames"] = period
        observed["repeat_period_dominance"] = dominance
        if nominal_fps:
            observed["visual_fps_estimate"] = float(nominal_fps) * (
                1.0 - repeat_ratio
            )
        outcome.masks.append(
            common.video_mask(
                self.operator_id,
                camera,
                common.pad(repeated, observed["axis_frames"]),
                "repeat",
            )
        )
        if (
            period is not None
            and period > 1
            and repeat_ratio >= config["periodic_repeat_ratio_min"]
            and dominance >= config["periodic_dominance_min"]
        ):
            outcome.findings.append(
                common.Finding(
                    "warn",
                    reasons.EXT_CADENCE_PERIODIC_REPEAT,
                    f"camera {camera} repeats a frame every {period} frames "
                    f"(ratio {repeat_ratio:.1%})",
                    detail="repeated frames follow a dominant period; "
                    "suspected frame interpolation/upsampling or capture "
                    "cadence below nominal fps; static scenes can also "
                    "produce "
                    "identical frames, needs review",
                    observed=observed,
                    thresholds=config,
                    evidence={
                        "camera": camera,
                        "first_repeat_frames": repeat_frames[
                            :_MAX_REPORTED_FRAMES
                        ].tolist(),
                    },
                    impact={
                        "affected_frames": int(repeat_frames.size),
                        "ratio": repeat_ratio,
                    },
                    suggestion=(
                        "Check the true capture fps and "
                        "transcoding/interpolation settings"
                    ),
                )
            )

    def _check_timestamps(
        self,
        camera: str,
        timestamps: np.ndarray,
        nominal_fps: float | None,
        config: dict[str, float],
        observed: dict[str, Any],
        outcome: common.Outcome,
    ) -> None:
        """Checks the timeline for interval jumps and a frame-rate mismatch.

        Args:
            camera: Camera being checked.
            timestamps: Timeline of the video in nanoseconds, at least two
                entries long.
            nominal_fps: Nominal frame rate of the container, if known.
            config: Effective thresholds.
            observed: Observed values of the camera, updated in place.
            outcome: Receives the jump mask and the findings.
        """
        intervals = np.diff(timestamps)
        positive = intervals[intervals > 0]
        observed["non_positive_intervals"] = int((intervals <= 0).sum())
        if not positive.size:
            return
        median_ns = float(np.median(positive))
        timestamp_fps = 1e9 / median_ns
        observed["timestamp_fps"] = timestamp_fps
        observed["median_interval_ms"] = median_ns / 1e6
        jump_threshold = config["jump_factor"] * median_ns
        # A jump is attributed to the frame that ends the long interval.
        jumps = np.flatnonzero(intervals > jump_threshold) + 1
        observed["timestamp_jumps"] = int(jumps.size)
        axis_frames = observed["axis_frames"]
        jump_mask = np.zeros(axis_frames, dtype=bool)
        jump_mask[jumps[jumps < axis_frames]] = True
        outcome.masks.append(
            common.video_mask(self.operator_id, camera, jump_mask, "jump")
        )
        if jumps.size:
            outcome.findings.append(
                common.Finding(
                    "warn",
                    reasons.EXT_CADENCE_TIMESTAMP_JUMP,
                    f"camera {camera} timestamps have {jumps.size} jump(s)",
                    detail="frame interval exceeds "
                    f"{config['jump_factor']}x the median interval; "
                    "suspected dropped frames or cadence jump",
                    observed={
                        "jump_frames": jumps[:_MAX_REPORTED_FRAMES].tolist(),
                        "max_interval_ms": float(intervals.max() / 1e6),
                        "median_interval_ms": median_ns / 1e6,
                    },
                    thresholds={"jump_factor": config["jump_factor"]},
                    evidence={
                        "camera": camera,
                        "timeline_id": f"video_{camera}",
                    },
                    impact={"affected_frames": int(jumps.size)},
                    suggestion=(
                        "Check dropped-frame records in the capture logs"
                    ),
                )
            )
        if not nominal_fps:
            return
        deviation = abs(timestamp_fps - float(nominal_fps)) / float(nominal_fps)
        observed["fps_relative_deviation"] = deviation
        if deviation > config["fps_tolerance"]:
            outcome.findings.append(
                common.Finding(
                    "warn",
                    reasons.EXT_CADENCE_FPS_MISMATCH,
                    f"camera {camera} timestamp fps {timestamp_fps:.2f} does "
                    f"not match nominal {float(nominal_fps):.2f}",
                    detail="deviation between container nominal fps and "
                    "native timestamp cadence exceeds tolerance",
                    observed={
                        "timestamp_fps": timestamp_fps,
                        "nominal_fps": float(nominal_fps),
                        "relative_deviation": deviation,
                    },
                    thresholds={"fps_tolerance": config["fps_tolerance"]},
                    evidence={
                        "camera": camera,
                        "timeline_id": f"video_{camera}",
                    },
                    suggestion=(
                        "Check the fps written at encoding against "
                        "the true capture fps"
                    ),
                )
            )


def _dominant_period(repeat_frames: np.ndarray) -> tuple[int | None, float]:
    """Finds the most common spacing between repeated frames.

    Args:
        repeat_frames: Sorted indices of the repeated frames.

    Returns:
        The most common spacing in frames and the share of spacings equal to
        it. With fewer than three repeated frames there is no period and the
        result is ``(None, 0.0)``.
    """
    if repeat_frames.size < 3:
        return None, 0.0
    gaps = np.diff(repeat_frames)
    values, counts = np.unique(gaps, return_counts=True)
    most_common = int(np.argmax(counts))
    return int(values[most_common]), float(counts[most_common] / gaps.size)
