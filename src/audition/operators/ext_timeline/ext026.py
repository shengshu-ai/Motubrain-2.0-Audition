# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-026: actual sampling frequency.

Compares every stream with the frequency its device protocol declares
(`expected_hz`). The frequency is declared per stream; modalities are not
assumed to share a rate.

- Frequency error = |mean frequency - protocol frequency| / protocol
  frequency, where mean frequency = (N - 1) / duration. Gaps lower the mean
  frequency.
- Period error = |median interval - protocol period| / protocol period. It
  reflects a deviation of the nominal period and is robust against a few
  gaps.
- Jitter (quantiles of the interval deviation from the protocol period) and
  gaps (intervals longer than `gap_factor` times the protocol period) are
  only reported, the gaps also as an audit mask.
- The sampling relation between modalities is reported as the measured and
  the protocol frequency ratio of every stream to the first one.
"""

from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition.operators.ext_timeline import _common
from audition.operators.ext_timeline import reasons


class ActualSamplingFrequencyCheck(protocols.Operator):
    """Checks the measured sampling frequency against the device protocol.

    Verdict:
        pass: The frequency error and the period error of every stream are
            within their tolerances.
        fail: A frequency error or a period error exceeds its tolerance,
            which violates the declared device protocol. The two errors are
            judged separately.

    The check never warns by itself. A missing or damaged timeline raises a
    data defect; a timeline with fewer than two samples or with timestamps
    that go backwards raises an insufficient-evidence error.

    Plan parameters (see `params_spec`):
        expected_hz: Stream id to protocol frequency in Hz. Required; every
            frequency must be positive.
        frequency_tolerance_ratio: Largest tolerated frequency error.
        period_tolerance_ratio: Largest tolerated period error.
        gap_factor: Multiple of the protocol period above which an interval
            is reported as a gap.
    """

    operator_id = "EXT-026"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("*",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "expected_hz": {
                    "type": "object",
                    "minProperties": 1,
                },
                "frequency_tolerance_ratio": {
                    "type": "number",
                    "default": 0.05,
                    "minimum": 0,
                },
                "period_tolerance_ratio": {
                    "type": "number",
                    "default": 0.05,
                    "minimum": 0,
                },
                "gap_factor": {
                    "type": "number",
                    "default": 1.5,
                    "exclusiveMinimum": 1,
                },
            },
            "required": ["expected_hz"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the timelines of the streams with a protocol frequency."""
        return protocols.AssetRequirements(
            objects=tuple(
                dataview.DataRef("timeline", stream)
                for stream in self.params.get("expected_hz") or ()
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Measures the frequency and the period of every declared stream.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass or fail report as described in the class docstring.

        Raises:
            ValueError: If a declared protocol frequency is not positive.
            status.DataDefectError: If a timeline is missing or damaged.
            status.EvidenceInsufficientError: If a timeline has fewer than
                two samples or its timestamps go backwards.
        """
        view = ctx.view
        expected = {
            stream: float(rate)
            for stream, rate in self.params["expected_hz"].items()
        }
        non_positive = [
            stream for stream, rate in expected.items() if rate <= 0
        ]
        if non_positive:
            raise ValueError(f"expected_hz must be positive: {non_positive}")
        frequency_tolerance = float(
            self.params.get("frequency_tolerance_ratio", 0.05)
        )
        period_tolerance = float(
            self.params.get("period_tolerance_ratio", 0.05)
        )
        gap_factor = float(self.params.get("gap_factor", 1.5))
        manifest = _common.load_manifest(view)
        violations: list[_common.Violation] = []
        per_stream: dict[str, dict[str, Any]] = {}
        masks: list[reporting.MaskEvidence] = []
        for stream, expected_hz in expected.items():
            timeline = _common.load_timeline(view, stream, manifest)
            _common.require_samples(timeline)
            _common.require_non_decreasing(timeline)
            measured, gaps = _measure_stream(timeline, expected_hz, gap_factor)
            per_stream[stream] = measured
            if gaps.any():
                gap_after = np.zeros(timeline.size, dtype=bool)
                gap_after[1:] = gaps
                masks.append(
                    _common.frame_mask(
                        f"ext026_gap_{stream}", stream, gap_after
                    )
                )
            violations.extend(
                _tolerance_violations(
                    stream, measured, frequency_tolerance, period_tolerance
                )
            )
        streams = list(expected)
        reference = streams[0]
        rate_ratios = {
            stream: {
                "actual": per_stream[stream]["mean_hz"]
                / per_stream[reference]["mean_hz"]
                if per_stream[reference]["mean_hz"]
                else None,
                "expected": expected[stream] / expected[reference],
            }
            for stream in streams[1:]
        }
        return _common.finish(
            violations,
            pass_summary=(
                f"{len(streams)} streams match the protocol frequency"
            ),
            observed={
                "streams": per_stream,
                "rate_ratios_vs": reference,
                "rate_ratios": rate_ratios,
            },
            thresholds={
                "expected_hz": expected,
                "frequency_tolerance_ratio": frequency_tolerance,
                "period_tolerance_ratio": period_tolerance,
                "gap_factor": gap_factor,
            },
            masks=masks,
        )


def _quantiles_ms(values_ns: np.ndarray) -> dict[str, float]:
    """Returns the p50, p95, p99 and maximum of nanosecond values in ms."""
    if values_ns.size == 0:
        return {}
    quantiles = np.percentile(values_ns, [50, 95, 99]) / _common.NS_PER_MS
    return {
        "p50_ms": float(quantiles[0]),
        "p95_ms": float(quantiles[1]),
        "p99_ms": float(quantiles[2]),
        "max_ms": float(values_ns.max() / _common.NS_PER_MS),
    }


def _measure_stream(
    timeline: _common.Timeline, expected_hz: float, gap_factor: float
) -> tuple[dict[str, Any], np.ndarray]:
    """Measures the sampling of one stream against its protocol frequency.

    Args:
        timeline: Timeline with at least two non-decreasing timestamps.
        expected_hz: Protocol frequency of the stream in Hz.
        gap_factor: Multiple of the protocol period above which an interval
            is a gap.

    Returns:
        The observed values of the stream, and a boolean array with one
        entry per interval that is true where the interval is a gap.
    """
    expected_period_ns = _common.NS_PER_S / expected_hz
    intervals = np.diff(timeline.timestamps_ns).astype(np.float64)
    duration_ns = float(timeline.timestamps_ns[-1] - timeline.timestamps_ns[0])
    mean_hz = (
        (timeline.size - 1) * _common.NS_PER_S / duration_ns
        if duration_ns > 0
        else float("inf")
    )
    median_period_ns = float(np.median(intervals))
    gaps = intervals > gap_factor * expected_period_ns
    measured = {
        "expected_hz": expected_hz,
        "mean_hz": mean_hz,
        "frequency_error_ratio": abs(mean_hz - expected_hz) / expected_hz,
        "median_period_ms": median_period_ns / _common.NS_PER_MS,
        "expected_period_ms": expected_period_ns / _common.NS_PER_MS,
        "period_error_ratio": abs(median_period_ns - expected_period_ns)
        / expected_period_ns,
        "jitter_abs": _quantiles_ms(np.abs(intervals - expected_period_ns)),
        "jitter_std_ms": float(np.std(intervals)) / _common.NS_PER_MS,
        "gap_count": int(gaps.sum()),
        "samples": timeline.size,
        "derived_axis": _common.is_derived_clock(timeline),
        "clock_id": timeline.clock_id,
    }
    return measured, gaps


def _tolerance_violations(
    stream: str,
    measured: dict[str, Any],
    frequency_tolerance: float,
    period_tolerance: float,
) -> list[_common.Violation]:
    """Judges the frequency error and the period error of one stream.

    Args:
        stream: Id of the stream.
        measured: Observed values from `_measure_stream`.
        frequency_tolerance: Largest tolerated frequency error.
        period_tolerance: Largest tolerated period error.

    Returns:
        The frequency violation, the period violation, both or neither, in
        that order.
    """
    expected_hz = measured["expected_hz"]
    frequency_error = measured["frequency_error_ratio"]
    period_error = measured["period_error_ratio"]
    violations = []
    if frequency_error > frequency_tolerance:
        violations.append(
            _common.Violation(
                level="fail",
                reason_code=reasons.EXT_FREQUENCY_MISMATCH,
                summary=(
                    f"{stream} mean frequency {measured['mean_hz']:.3f} Hz "
                    f"deviates from protocol {expected_hz} Hz "
                    f"({frequency_error:.2%})"
                ),
                detail=(
                    "mean frequency = (N−1)/duration; gaps and "
                    "duration anomalies both lower it"
                ),
                observed={"timeline": stream, **measured},
                thresholds={
                    "frequency_tolerance_ratio": frequency_tolerance,
                    "expected_hz": expected_hz,
                },
                suggestion=(
                    "Check the device's actual output rate and dropped frames"
                ),
            )
        )
    if period_error > period_tolerance:
        violations.append(
            _common.Violation(
                level="fail",
                reason_code=reasons.EXT_PERIOD_MISMATCH,
                summary=(
                    f"{stream} median interval "
                    f"{measured['median_period_ms']:.3f} ms deviates "
                    "from protocol period "
                    f"{measured['expected_period_ms']:.3f} ms "
                    f"({period_error:.2%})"
                ),
                detail=(
                    "period error uses the median interval and is "
                    "judged separately from mean frequency error"
                ),
                observed={"timeline": stream, **measured},
                thresholds={
                    "period_tolerance_ratio": period_tolerance,
                    "expected_hz": expected_hz,
                },
                suggestion="Check the sampling rate configured on the device",
            )
        )
    return violations
