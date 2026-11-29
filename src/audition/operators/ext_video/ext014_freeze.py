# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-014 detects sustained runs of repeated frames in decoded video."""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.mathutils import runs
from audition.operators.ext_video import common
from audition.operators.ext_video import exposure
from audition.operators.ext_video import reasons


class VideoFreezeCheck(common.VideoOperator):
    """Flags consecutive low-change transitions for visual review."""

    operator_id = "EXT-014"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted parameters and their defaults."""
        return common.make_spec(
            {
                "repeat_diff_max": {
                    "type": "number",
                    "minimum": 0,
                    "default": 0.5,
                },
                "min_freeze_frames": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 5,
                },
            }
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Finds runs of low-change transitions in each configured video."""
        view = common.require_view(ctx)
        limit = self.param("repeat_diff_max", 0.5)
        minimum = self.param("min_freeze_frames", 5)
        thresholds = {"repeat_diff_max": limit, "min_freeze_frames": minimum}
        outcome = common.Outcome()
        max_frames, stride = self.decode_limits()
        for camera in self.cameras():
            diff = exposure.frame_diffs(
                view,
                camera,
                max_frames,
                stride,
                full_scan=exposure.full_scan_planned(ctx, camera, max_frames),
            )
            repeats = diff <= limit
            mask = runs.drop_short_runs(repeats, minimum)
            spans = runs.true_runs(mask)
            ts = common.video_timestamps(view, camera)
            length = common.axis_length(ts, diff.size, view, camera)
            seconds = None
            if (
                ts is not None
                and ts.size >= diff.size
                and np.isfinite(ts).all()
                and (np.diff(ts) > 0).all()
            ):
                seconds = max(
                    (
                        float(ts[end - 1] - ts[start - 1]) / 1e9
                        for start, end in spans
                    ),
                    default=0.0,
                )
            observed = {
                "decoded_frames": int(diff.size),
                "axis_frames": length,
                "truncated": length > diff.size,
                "repeat_frames": int(repeats.sum()),
                "repeat_ratio": float(repeats.mean()),
                "freeze_runs": len(spans),
                "freeze_frames": int(mask.sum()),
                "longest_freeze_frames": max(
                    (end - start for start, end in spans), default=0
                ),
                "longest_freeze_seconds": seconds,
                "freeze_intervals": common.flagged_intervals(mask),
            }
            outcome.per_camera[camera] = observed
            outcome.masks.append(
                common.video_mask(
                    self.operator_id, camera, common.pad(mask, length), "freeze"
                )
            )
            if spans:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_FREEZE_SUSPECTED,
                        f"{camera} has {len(spans)} suspected freeze intervals",
                        detail="Static scenes can produce repeated frames.",
                        observed=observed,
                        thresholds=thresholds,
                        evidence={
                            "camera": camera,
                            "intervals": observed["freeze_intervals"],
                        },
                    )
                )
        return common.build_report(
            self.operator_id,
            outcome,
            thresholds=thresholds,
            pass_summary="No repeated-frame run reached the configured length",
        )
