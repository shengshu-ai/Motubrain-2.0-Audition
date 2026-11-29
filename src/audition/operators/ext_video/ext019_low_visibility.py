# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-019 checks consecutive low-visibility frames and key task intervals."""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs
from audition.operators.ext_video import common
from audition.operators.ext_video import exposure
from audition.operators.ext_video import reasons

_PIXEL_DEFAULTS = {
    "black_p99_max": 10.0,
    "dark_level": 16.0,
    "bright_level": 240.0,
    "underexposed_fraction": 0.9,
    "overexposed_fraction": 0.9,
}


class LowVisibilityRunCheck(common.VideoOperator):
    """Audits sustained exposure loss and overlap with declared key events."""

    operator_id = "EXT-019"

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        ports: protocols.PortBinding | None = None,
    ) -> None:
        super().__init__(params, ports)
        for start, end in self.params.get("key_intervals", []):
            if start > end:
                raise status.PlanResolutionError(
                    "EXT-019 key_intervals must have start <= end"
                )

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted parameters and their defaults."""
        pixel_params = {
            key: {
                "type": "number",
                "minimum": 0,
                "maximum": 1 if key.endswith("fraction") else 255,
                "default": value,
            }
            for key, value in _PIXEL_DEFAULTS.items()
        }
        return common.make_spec(
            {
                **pixel_params,
                "max_run_seconds": {
                    "type": "number",
                    "minimum": 0,
                    "default": 1.0,
                },
                "exceed_verdict": {
                    "type": "string",
                    "enum": ["warn", "fail"],
                    "default": "warn",
                },
                "window_frames": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 30,
                },
                "window_stride": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 15,
                },
                "key_intervals": {
                    "type": "array",
                    "default": [],
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "integer", "minimum": 0},
                    },
                },
            }
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the duration and task coverage of low-visibility runs."""
        view = common.require_view(ctx)
        pixels = {
            key: self.param(key, value)
            for key, value in _PIXEL_DEFAULTS.items()
        }
        seconds_limit = self.param("max_run_seconds", 1.0)
        verdict = self.param("exceed_verdict", "warn")
        window = self.param("window_frames", 30)
        stride = self.param("window_stride", 15)
        events = self.param("key_intervals", [])
        thresholds = {
            **pixels,
            "max_run_seconds": seconds_limit,
            "window_frames": window,
            "window_stride": stride,
        }
        outcome = common.Outcome()
        max_frames, pixel_stride = self.decode_limits()
        for camera in self.cameras():
            low = exposure.flags(
                view,
                camera,
                max_frames,
                pixel_stride,
                full_scan=exposure.full_scan_planned(ctx, camera, max_frames),
                **pixels,
            ).any(axis=1)
            ts = common.video_timestamps(view, camera)
            fps = common.estimate_fps(view, camera, ts)
            length = common.axis_length(ts, low.size, view, camera)
            spans = runs.true_runs(low)
            longest = max((end - start for start, end in spans), default=0)
            duration = (
                longest / fps if fps and np.isfinite(fps) and fps > 0 else None
            )
            starts = range(0, max(low.size - window, 0) + 1, stride)
            affected = sum(
                bool(low[start : start + window].any()) for start in starts
            )
            hits = [[a, b] for a, b in events if low[a : b + 1].any()]
            obs = {
                "decoded_frames": int(low.size),
                "axis_frames": length,
                "low_visibility_frames": int(low.sum()),
                "longest_run_frames": longest,
                "longest_run_seconds": duration,
                "runs": len(spans),
                "run_intervals": common.flagged_intervals(low),
                "windows_total": len(starts),
                "windows_affected": affected,
                "window_coverage": affected / len(starts),
                "key_intervals_affected": hits,
                "fps": fps,
            }
            outcome.per_camera[camera] = obs
            outcome.masks.append(
                common.video_mask(
                    self.operator_id,
                    camera,
                    common.pad(low, length),
                    "low_visibility",
                )
            )
            if duration is None and longest:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_LOWVIS_DURATION_UNKNOWN,
                        f"{camera}: low-visibility duration unknown",
                        observed=obs,
                    )
                )
            if duration is not None and duration > seconds_limit:
                outcome.findings.append(
                    common.Finding(
                        verdict,
                        reasons.EXT_LOWVIS_LONG_RUN,
                        f"{camera} has a {duration:.3f} s low-visibility run",
                        observed=obs,
                        thresholds=thresholds,
                    )
                )
            if hits:
                outcome.findings.append(
                    common.Finding(
                        verdict,
                        reasons.EXT_LOWVIS_KEY_EVENT_AFFECTED,
                        f"{camera}: {len(hits)} affected key intervals",
                        observed=obs,
                        evidence={"camera": camera, "key_intervals": hits},
                    )
                )
        report = common.build_report(
            self.operator_id,
            outcome,
            thresholds=thresholds,
            pass_summary="Low-visibility intervals meet the configured limits",
        )
        if any(
            item.reason_code == reasons.EXT_LOWVIS_DURATION_UNKNOWN
            for item in outcome.findings
        ):
            report.verification_status = (
                "partial" if report.verdict == "fail" else "unverified"
            )
        return report
