# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-040: brightness range of camera videos.

For every frame the check measures the mean luma of the full frame (and of
the region of interest, when one is configured), the 5th and 95th luma
percentiles and the dynamic range, defined as P95 minus P5. Frames are
decoded as 8-bit RGB and luma follows BT.601. The task baseline is set with
the ``luma_min``, ``luma_max`` and ``min_dynamic_range`` parameters.

The mean is only an auxiliary indicator, so too many out-of-range or
low-contrast frames produce a warning and the masks are audit masks.
"""

from collections.abc import Mapping
import types
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition.operators.ext_video import common
from audition.operators.ext_video import photometry
from audition.operators.ext_video import reasons

DEFAULTS: Mapping[str, float] = types.MappingProxyType(
    {
        "luma_min": 40.0,
        "luma_max": 220.0,
        "min_dynamic_range": 20.0,
        "out_of_range_ratio_max": 0.1,
        "low_contrast_ratio_max": 0.1,
    }
)


class BrightnessRangeCheck(common.VideoOperator):
    """Checks that frame brightness stays within the task baseline.

    The verdict is ``warn`` when the share of frames whose mean luma lies
    outside ``[luma_min, luma_max]`` exceeds ``out_of_range_ratio_max``, when
    the share of frames whose dynamic range is below ``min_dynamic_range``
    exceeds ``low_contrast_ratio_max``, or when only a prefix of the video
    was decoded. Otherwise the verdict is ``pass``. The check never fails an
    episode, and it applies to every episode with the configured videos.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose videos are checked. Required.
        max_frames: Maximum number of frames to decode; 0 decodes all.
        pixel_stride: Spatial subsampling step applied to each frame.
        rois: Optional mapping from camera to a normalised
            ``[x0, y0, x1, y1]`` box. The mean luma of the box replaces the
            full-frame mean in the range test.
        luma_min: Lower bound of the mean luma.
        luma_max: Upper bound of the mean luma.
        min_dynamic_range: Smallest acceptable P95 minus P5 luma.
        out_of_range_ratio_max: Largest tolerated share of out-of-range
            frames.
        low_contrast_ratio_max: Largest tolerated share of low-contrast
            frames.
    """

    operator_id = "EXT-040"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        number = {"type": "number", "minimum": 0.0}
        return common.make_spec(
            {
                "rois": common.rois_spec(),
                "luma_min": {
                    **number,
                    "maximum": 255.0,
                    "default": DEFAULTS["luma_min"],
                },
                "luma_max": {
                    **number,
                    "maximum": 255.0,
                    "default": DEFAULTS["luma_max"],
                },
                "min_dynamic_range": {
                    **number,
                    "default": DEFAULTS["min_dynamic_range"],
                },
                "out_of_range_ratio_max": {
                    **number,
                    "maximum": 1.0,
                    "default": DEFAULTS["out_of_range_ratio_max"],
                },
                "low_contrast_ratio_max": {
                    **number,
                    "maximum": 1.0,
                    "default": DEFAULTS["low_contrast_ratio_max"],
                },
            }
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the luma statistics of each camera video.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A report with an out-of-range and a low-contrast audit mask per
            camera, and a warning for each exceeded ratio.

        Raises:
            ValueError: If ``luma_min`` is not below ``luma_max`` or a region
                of interest is malformed.
            TypeError: If ``rois`` is not a mapping.
            status.DependencyMissingError: If the video decoder is not
                installed.
            status.EvidenceInsufficientError: If the view or the cameras are
                missing, or a video cannot be decoded or has no frames.
        """
        view = common.require_view(ctx)
        config = {
            key: float(self.param(key, default))
            for key, default in DEFAULTS.items()
        }
        if config["luma_min"] >= config["luma_max"]:
            raise ValueError("luma_min must be less than luma_max")
        max_frames, stride = self.decode_limits()
        outcome = common.Outcome()
        for camera in self.cameras():
            roi = common.parse_roi(self.params.get("rois"), camera)
            frame_means, roi_means, dynamic_range = photometry.luma_statistics(
                view, camera, roi, max_frames, stride
            )
            reference = roi_means if roi is not None else frame_means
            out_of_range = (reference < config["luma_min"]) | (
                reference > config["luma_max"]
            )
            low_contrast = dynamic_range < config["min_dynamic_range"]
            timestamps = common.video_timestamps(view, camera)
            axis_frames = common.axis_length(
                timestamps, frame_means.size, view, camera
            )
            observed = {
                "bit_depth": 8,
                "color_space": "BT.601 luma of rgb24",
                "roi": list(roi) if roi else None,
                "decoded_frames": int(frame_means.size),
                "full_frame_mean": _spread(frame_means),
                "roi_mean": _spread(reference) if roi is not None else None,
                "dynamic_range_median": float(np.median(dynamic_range)),
                "out_of_range_frames": int(out_of_range.sum()),
                "out_of_range_ratio": float(out_of_range.mean()),
                "low_contrast_frames": int(low_contrast.sum()),
                "low_contrast_ratio": float(low_contrast.mean()),
                "axis_frames": axis_frames,
            }
            outcome.per_camera[camera] = observed
            outcome.masks.append(
                common.video_mask(
                    self.operator_id,
                    camera,
                    common.pad(out_of_range, axis_frames),
                    "out_of_range",
                )
            )
            outcome.masks.append(
                common.video_mask(
                    self.operator_id,
                    camera,
                    common.pad(low_contrast, axis_frames),
                    "low_contrast",
                )
            )
            if out_of_range.mean() > config["out_of_range_ratio_max"]:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_BRIGHTNESS_OUT_OF_RANGE,
                        f"camera {camera}: {out_of_range.mean():.1%} of frames "
                        "have mean brightness outside the baseline range",
                        detail="the mean is an auxiliary metric only; review "
                        "together with legibility and exposure anomaly "
                        "intervals",
                        observed=observed,
                        thresholds=config,
                        evidence={
                            "camera": camera,
                            "intervals": common.flagged_intervals(out_of_range),
                        },
                        impact={
                            "affected_frames": int(out_of_range.sum()),
                            "ratio": float(out_of_range.mean()),
                        },
                        suggestion=(
                            "Check the task brightness baseline and "
                            "camera exposure settings"
                        ),
                    )
                )
            if low_contrast.mean() > config["low_contrast_ratio_max"]:
                outcome.findings.append(
                    common.Finding(
                        "warn",
                        reasons.EXT_BRIGHTNESS_LOW_CONTRAST,
                        f"camera {camera}: {low_contrast.mean():.1%} of frames "
                        "have low dynamic range",
                        detail="brightness P95-P5 is below baseline; image may "
                        "look washed out or details may be illegible",
                        observed=observed,
                        thresholds=config,
                        evidence={
                            "camera": camera,
                            "intervals": common.flagged_intervals(low_contrast),
                        },
                        impact={
                            "affected_frames": int(low_contrast.sum()),
                            "ratio": float(low_contrast.mean()),
                        },
                        suggestion=(
                            "Spot-check legibility of the manipulation "
                            "area in low-contrast frames"
                        ),
                    )
                )
        return common.build_report(
            self.operator_id,
            outcome,
            thresholds=config,
            pass_summary="brightness distribution is within the baseline range",
        )


def _spread(values: np.ndarray) -> dict[str, float]:
    """Returns the minimum, median and maximum of the values."""
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }
