# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-043: flicker and colour cast of camera videos.

Flicker. The per-frame mean luma of the region of interest (or of the full
frame) is detrended with a moving average and transformed with an FFT. A
periodic brightness fluctuation is reported when the relative amplitude of
the main peak is at least ``flicker_amplitude_min`` and the peak holds at
least ``flicker_peak_ratio_min`` of the spectral power. Only frequencies in
``(0, fps / 2]`` can be resolved. For the second harmonic of each mains
frequency in ``mains_hz`` the check reports the frequency it aliases to at
the current frame rate and whether the main peak matches it, because a
low-frame-rate video cannot resolve mains harmonics directly. Flicker is not
assessed for fewer than ``min_frames_for_flicker`` frames.

Colour cast. A frame has a cast when the log deviation of its R/G or B/G
ratio from the reference gains (``reference_rgb``, grey world ``[1, 1, 1]``
by default) exceeds ``cast_log_max``. The colour of an object and the
lighting differ from a white-balance error, so a cast is only a warning.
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
        "flicker_amplitude_min": 0.02,
        "flicker_peak_ratio_min": 0.25,
        # ln(1.25), a channel ratio that is off by a factor of 1.25.
        "cast_log_max": 0.223,
        "cast_ratio_max": 0.5,
    }
)

_DEFAULT_DETREND_WINDOW = 9
_DEFAULT_MIN_FRAMES_FOR_FLICKER = 32
_DEFAULT_MAINS_HZ = (50, 60)
_NEUTRAL_RGB = (1.0, 1.0, 1.0)


class FlickerColorCastCheck(common.VideoOperator):
    """Checks camera videos for periodic flicker and for a colour cast.

    The verdict is ``warn`` when the detrended brightness has a dominant
    spectral peak, when the share of frames with a colour cast exceeds
    ``cast_ratio_max``, or when only a prefix of the video was decoded.
    Otherwise the verdict is ``pass``. The check never fails an episode, and
    it applies to every episode with the configured videos.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose videos are checked. Required.
        max_frames: Maximum number of frames to decode; 0 decodes all.
        pixel_stride: Spatial subsampling step applied to each frame.
        rois: Optional mapping from camera to a normalised
            ``[x0, y0, x1, y1]`` box that restricts both measurements.
        flicker_amplitude_min: Smallest amplitude of the main spectral peak,
            relative to the mean luma, that counts as flicker.
        flicker_peak_ratio_min: Smallest share of the spectral power the
            main peak must hold.
        detrend_window: Length in frames of the moving average removed from
            the brightness series.
        min_frames_for_flicker: Fewest frames for which flicker is assessed.
        mains_hz: Mains frequencies whose second harmonic is matched against
            the main peak.
        reference_rgb: Reference channel gains ``[r, g, b]``; null assumes a
            grey world.
        cast_log_max: Largest tolerated log deviation of R/G or B/G from the
            reference.
        cast_ratio_max: Largest tolerated share of frames with a cast.
    """

    operator_id = "EXT-043"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        number = {"type": "number", "minimum": 0.0}
        return common.make_spec(
            {
                "rois": common.rois_spec(),
                "flicker_amplitude_min": {
                    **number,
                    "default": DEFAULTS["flicker_amplitude_min"],
                },
                "flicker_peak_ratio_min": {
                    **number,
                    "maximum": 1.0,
                    "default": DEFAULTS["flicker_peak_ratio_min"],
                },
                "detrend_window": {
                    "type": "integer",
                    "minimum": 1,
                    "default": _DEFAULT_DETREND_WINDOW,
                },
                "min_frames_for_flicker": {
                    "type": "integer",
                    "minimum": 4,
                    "default": _DEFAULT_MIN_FRAMES_FOR_FLICKER,
                },
                "mains_hz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "default": list(_DEFAULT_MAINS_HZ),
                },
                "reference_rgb": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "default": None,
                },
                "cast_log_max": {
                    **number,
                    "default": DEFAULTS["cast_log_max"],
                },
                "cast_ratio_max": {
                    **number,
                    "maximum": 1.0,
                    "default": DEFAULTS["cast_ratio_max"],
                },
            }
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures flicker and colour cast of each camera video.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A report with a colour-cast audit mask per camera, a flicker
            audit mask per camera with detected flicker, and a warning for
            each detected condition.

        Raises:
            ValueError: If ``reference_rgb`` is not three positive numbers or
                a region of interest is malformed.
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
        window = int(self.param("detrend_window", _DEFAULT_DETREND_WINDOW))
        min_frames = int(
            self.param(
                "min_frames_for_flicker", _DEFAULT_MIN_FRAMES_FOR_FLICKER
            )
        )
        mains_hz = [
            float(value)
            for value in (self.params.get("mains_hz") or _DEFAULT_MAINS_HZ)
        ]
        reference = self.params.get("reference_rgb")
        if reference is not None and (
            len(reference) != 3 or min(reference) <= 0
        ):
            raise ValueError(
                "reference_rgb must be 3 positive numbers [r, g, b]"
            )
        max_frames, stride = self.decode_limits()
        thresholds = {
            **config,
            "detrend_window": window,
            "min_frames_for_flicker": min_frames,
            "reference_rgb": reference or list(_NEUTRAL_RGB),
        }
        outcome = common.Outcome()
        for camera in self.cameras():
            roi = common.parse_roi(self.params.get("rois"), camera)
            brightness, mean_rgb = photometry.frame_colors(
                view, camera, roi, max_frames, stride
            )
            timestamps = common.video_timestamps(view, camera)
            fps = common.estimate_fps(view, camera, timestamps)
            axis_frames = common.axis_length(
                timestamps, brightness.size, view, camera
            )
            observed: dict[str, Any] = {
                "roi": list(roi) if roi else None,
                "decoded_frames": int(brightness.size),
                "fps": fps,
                "nyquist_hz": fps / 2 if fps else None,
            }
            if brightness.size < min_frames or not fps:
                observed["flicker"] = {
                    "assessed": False,
                    "note": (
                        "too few frames or unknown fps; cannot "
                        "resolve periodic brightness fluctuation"
                    ),
                }
            else:
                self._check_flicker(
                    camera,
                    brightness,
                    fps,
                    axis_frames,
                    window,
                    mains_hz,
                    thresholds,
                    observed,
                    outcome,
                )
            self._check_color_cast(
                camera,
                mean_rgb,
                reference,
                axis_frames,
                thresholds,
                observed,
                outcome,
            )
            observed["axis_frames"] = axis_frames
            outcome.per_camera[camera] = observed
        return common.build_report(
            self.operator_id,
            outcome,
            thresholds=thresholds,
            pass_summary="no flicker or color cast found",
        )

    def _check_flicker(
        self,
        camera: str,
        brightness: np.ndarray,
        fps: float,
        axis_frames: int,
        window: int,
        mains_hz: list[float],
        thresholds: dict[str, Any],
        observed: dict[str, Any],
        outcome: common.Outcome,
    ) -> None:
        """Looks for a dominant spectral peak in the brightness series.

        Args:
            camera: Camera being checked.
            brightness: Mean luma of each decoded frame.
            fps: Frame rate of the video in Hz.
            axis_frames: Length of the mask axis.
            window: Length in frames of the detrending moving average.
            mains_hz: Mains frequencies whose second harmonic is matched.
            thresholds: Effective thresholds.
            observed: Observed values of the camera; receives the
                ``flicker`` entry.
            outcome: Receives the flicker mask and the finding.
        """
        frames = brightness.size
        mean_brightness = max(brightness.mean(), 1e-6)
        residual = _detrend(brightness, window)
        spectrum = np.abs(np.fft.rfft(residual))
        power = spectrum**2
        # The constant component is not a fluctuation.
        power[0] = 0.0
        peak = int(np.argmax(power))
        total_power = float(power.sum())
        peak_ratio = (
            float(power[peak] / total_power) if total_power > 0 else 0.0
        )
        amplitude = float(2 * spectrum[peak] / frames / mean_brightness)
        peak_hz = peak * fps / frames
        resolution_hz = fps / frames
        aliases = {
            f"{2 * mains:g}Hz": _alias_frequency(2 * mains, fps)
            for mains in mains_hz
        }
        matched = [
            name
            for name, alias_hz in aliases.items()
            if abs(alias_hz - peak_hz) <= resolution_hz
        ]
        detected = (
            amplitude >= thresholds["flicker_amplitude_min"]
            and peak_ratio >= thresholds["flicker_peak_ratio_min"]
        )
        deviating = (
            np.abs(residual) / mean_brightness
            >= thresholds["flicker_amplitude_min"]
        )
        observed["flicker"] = {
            "assessed": True,
            "peak_hz": peak_hz,
            "relative_amplitude": amplitude,
            "peak_power_ratio": peak_ratio,
            "mains_harmonic_aliases_hz": aliases,
            "matched_mains_alias": matched,
            "detected": detected,
            "frequency_resolution_hz": resolution_hz,
        }
        if not detected:
            return
        outcome.masks.append(
            common.video_mask(
                self.operator_id,
                camera,
                common.pad(deviating, axis_frames),
                "flicker",
            )
        )
        outcome.findings.append(
            common.Finding(
                "warn",
                reasons.EXT_FLICKER_SUSPECTED,
                f"camera {camera} brightness has a {peak_hz:.2f}Hz periodic "
                f"fluctuation (relative amplitude {amplitude:.1%})",
                detail="detrended brightness series has a significant "
                "dominant peak; mains harmonics alias at low fps; "
                f"matched mains aliases: {matched or 'none'}",
                observed=observed["flicker"],
                thresholds=thresholds,
                evidence={"camera": camera, "roi": observed["roi"]},
                impact={
                    "affected_frames": int(deviating.sum()),
                    "ratio": float(deviating.mean()),
                },
                suggestion=(
                    "Check whether lighting and exposure time are "
                    "synchronized with the mains frequency"
                ),
            )
        )

    def _check_color_cast(
        self,
        camera: str,
        mean_rgb: np.ndarray,
        reference: list[float] | None,
        axis_frames: int,
        thresholds: dict[str, Any],
        observed: dict[str, Any],
        outcome: common.Outcome,
    ) -> None:
        """Flags frames whose channel ratios deviate from the reference.

        Args:
            camera: Camera being checked.
            mean_rgb: Mean RGB of each decoded frame, shape ``[frames, 3]``.
            reference: Reference channel gains, or None for a grey world.
            axis_frames: Length of the mask axis.
            thresholds: Effective thresholds.
            observed: Observed values of the camera; receives the ``color``
                entry.
            outcome: Receives the colour-cast mask and the finding.
        """
        reference_red = (
            float(np.log(reference[0] / reference[1])) if reference else 0.0
        )
        reference_blue = (
            float(np.log(reference[2] / reference[1])) if reference else 0.0
        )
        deviation = np.maximum(
            np.abs(np.log(mean_rgb[:, 0] / mean_rgb[:, 1]) - reference_red),
            np.abs(np.log(mean_rgb[:, 2] / mean_rgb[:, 1]) - reference_blue),
        )
        cast = deviation > thresholds["cast_log_max"]
        episode_rgb = mean_rgb.mean(axis=0)
        observed["color"] = {
            "mean_rgb": episode_rgb.tolist(),
            "median_log_deviation": float(np.median(deviation)),
            "cast_frames": int(cast.sum()),
            "cast_ratio": float(cast.mean()),
        }
        outcome.masks.append(
            common.video_mask(
                self.operator_id,
                camera,
                common.pad(cast, axis_frames),
                "color_cast",
            )
        )
        if cast.mean() > thresholds["cast_ratio_max"]:
            outcome.findings.append(
                common.Finding(
                    "warn",
                    reasons.EXT_COLOR_CAST_SUSPECTED,
                    f"camera {camera}: {cast.mean():.1%} of frames have a "
                    "color cast (mean RGB "
                    f"{[round(value, 1) for value in episode_rgb.tolist()]})",
                    detail="channel gains deviate from the reference baseline; "
                    "object color and lighting differences are not "
                    "the same as white-balance errors",
                    observed=observed["color"],
                    thresholds=thresholds,
                    evidence={
                        "camera": camera,
                        "intervals": common.flagged_intervals(cast),
                    },
                    impact={
                        "affected_frames": int(cast.sum()),
                        "ratio": float(cast.mean()),
                    },
                    suggestion=(
                        "Review white balance against a color chart "
                        "or calibration baseline"
                    ),
                )
            )


def _detrend(values: np.ndarray, window: int) -> np.ndarray:
    """Removes a centred moving-average trend from a series.

    The window is clamped to the series length and reduced to an odd length.
    A window of one sample removes only the mean.
    """
    width = max(1, min(window, values.size))
    if width % 2 == 0:
        width -= 1
    if width <= 1:
        return values - values.mean()
    padded = np.pad(values, (width // 2, width // 2), mode="edge")
    trend = np.convolve(padded, np.ones(width) / width, mode="valid")
    return values - trend


def _alias_frequency(frequency: float, fps: float) -> float:
    """Returns the frequency a signal aliases to when sampled at `fps`."""
    return abs(frequency - round(frequency / fps) * fps)
