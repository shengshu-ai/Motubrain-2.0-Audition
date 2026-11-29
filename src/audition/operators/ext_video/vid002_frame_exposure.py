# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""VID-002 checks each camera's black and poorly exposed frame fractions."""

from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.operators.ext_video import common
from audition.operators.ext_video import exposure
from audition.operators.ext_video import reasons


class FrameExposureCheck(common.VideoOperator):
    """Applies exposure limits independently to each complete video."""

    operator_id = "VID-002"
    version = "0.3.0"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted parameters and their defaults."""
        ratios = {
            "underexposed_fraction": 0.90,
            "overexposed_fraction": 0.90,
            "black_ratio_max": 0.01,
            "exposure_ratio_max": 0.01,
        }
        return common.make_spec(
            {
                **{
                    name: {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "default": value,
                    }
                    for name, value in ratios.items()
                },
                "black_p99_max": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 255,
                    "default": 10.0,
                },
                "gate": {"type": "boolean", "default": True},
                "max_frames": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "default": None,
                },
            },
            decode=False,
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares decoded exposure fractions with the camera limits."""
        view = common.require_view(ctx)
        thresholds = {
            name: self.param(name, spec["default"])
            for name, spec in self.params_spec()["properties"].items()
            if name not in ("cameras", "gate", "max_frames")
        }
        outcome = common.Outcome()
        for camera in self.cameras():
            black, under, over = exposure.flags(
                view,
                camera,
                self.params.get("max_frames") or 0,
                1,
                black_p99_max=thresholds["black_p99_max"],
                dark_level=16,
                bright_level=240,
                underexposed_fraction=thresholds["underexposed_fraction"],
                overexposed_fraction=thresholds["overexposed_fraction"],
            ).T
            poor = under | over
            length = common.axis_length(
                common.video_timestamps(view, camera), black.size, view, camera
            )
            obs = {
                "decoded_frames": int(black.size),
                "axis_frames": length,
                "black_frames": int(black.sum()),
                "underexposed_frames": int(under.sum()),
                "overexposed_frames": int(over.sum()),
                "black_ratio": float(black.mean()),
                "exposure_ratio": float(poor.mean()),
            }
            outcome.per_camera[camera] = obs
            mask = common.video_mask(
                self.operator_id,
                camera,
                common.pad(black | poor, length),
                "exposure",
            )
            mask.usage = "defect"
            mask.participates_in_gate = self.param("gate", True)
            outcome.masks.append(mask)
            if black.size < length:
                unchecked = np.arange(length) >= black.size
                outcome.masks.append(
                    common.video_mask(
                        self.operator_id, camera, unchecked, "unchecked"
                    )
                )
            elif (
                obs["black_ratio"] > thresholds["black_ratio_max"]
                or obs["exposure_ratio"] > thresholds["exposure_ratio_max"]
            ):
                outcome.findings.append(
                    common.Finding(
                        "fail",
                        reasons.EXPOSURE_THRESHOLDS_EXCEEDED,
                        f"Exposure limits exceeded in {camera}",
                        observed=obs,
                        thresholds=thresholds,
                    )
                )
        report = common.build_report(
            self.operator_id,
            outcome,
            thresholds=thresholds,
            pass_summary="All cameras meet the exposure limits",
        )
        if report.evidence and not report.evidence["coverage_complete"]:
            report.verification_status = (
                "partial" if report.verdict == "fail" else "unverified"
            )
        return report
