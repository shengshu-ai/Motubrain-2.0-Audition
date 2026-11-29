# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-012 checks frame alignment errors inside the common temporal range."""

import math
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.mathutils import runs
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons


def _distances_ms(
    source: np.ndarray, frames: np.ndarray, interpolate: bool
) -> np.ndarray:
    """Returns the enclosing bracket width or nearest timestamp distance."""
    if interpolate:
        right = np.clip(
            np.searchsorted(source, frames, side="right"), 1, source.size - 1
        )
        return (source[right] - source[right - 1]) / _common.NS_PER_MS
    right = np.searchsorted(source, frames).clip(0, source.size - 1)
    left = (right - 1).clip(0)
    return (
        np.minimum(
            np.abs(source[right] - frames), np.abs(frames - source[left])
        )
        / _common.NS_PER_MS
    )


class AlignmentToleranceInteriorGapCheck(protocols.Operator):
    """Checks each master frame against the declared follower tolerances."""

    operator_id = "FMT-012"
    variant_id = "mbdf"
    version = "0.1.0"
    scope = "episode"
    stage = "post_convert"
    supported_formats = ("mbdf",)

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        ports: protocols.PortBinding | None = None,
    ) -> None:
        super().__init__(params, ports)
        master = self.params.get("master_stream")
        limits = self.params.get("tolerance_ms")
        if (
            not isinstance(master, str)
            or not master
            or not isinstance(limits, dict)
            or not limits
            or master in limits
            or any(
                not stream
                or not isinstance(stream, str)
                or isinstance(limit, bool)
                or not isinstance(limit, (float, int))
                or not math.isfinite(limit)
                or limit < 0
                for stream, limit in limits.items()
            )
        ):
            raise status.PlanResolutionError(
                "FMT-012 tolerance_ms requires distinct follower names "
                "and finite nonnegative limits"
            )
        if set(self.params.get("interpolate_streams", [])).difference(limits):
            raise status.PlanResolutionError(
                "FMT-012 interpolate_streams must be declared in tolerance_ms"
            )

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted parameters and their defaults."""
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["master_stream", "tolerance_ms"],
            "properties": {
                "master_stream": {"type": "string"},
                "tolerance_ms": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": {"type": "number", "minimum": 0},
                },
                "interpolate_streams": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "allow_tail_drop": {"type": "boolean", "default": True},
            },
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the master and follower time axes."""
        return protocols.AssetRequirements(
            timelines=(
                self.params["master_stream"],
                *self.params["tolerance_ms"],
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the alignment distance of each master frame in the overlap."""
        if ctx.view is None:
            raise status.EvidenceInsufficientError(
                "Alignment requires timestamp streams"
            )
        axes = {
            name: _common.require_timeline(ctx.view, name)
            for name in self.requirements().timelines
        }
        for name, ts in axes.items():
            _common.require_strictly_increasing(name, ts)
        master = self.params["master_stream"]
        limits = self.params["tolerance_ms"]
        interp = self.params.get("interpolate_streams", [])
        for stream in interp:
            if axes[stream].size < 2:
                raise status.DataDefectError(
                    f"Interpolation needs two samples in {stream}",
                    reason_code=reasons.FMT_TIMESTAMP_INSUFFICIENT_POINTS,
                    observed={
                        "stream": stream,
                        "samples": int(axes[stream].size),
                    },
                )
        start = max(int(ts[0]) for ts in axes.values())
        end = min(int(ts[-1]) for ts in axes.values())
        ref = axes[master]
        positions = np.flatnonzero((ref >= start) & (ref <= end))
        observed = {
            "master_stream": master,
            "overlap_start_ns": start,
            "overlap_end_ns": end,
            "candidate_frames": int(positions.size),
        }
        if start >= end or not positions.size:
            raise status.DataDefectError(
                "No usable common time range",
                reason_code=reasons.FMT_TIMELINE_NO_OVERLAP,
                observed=observed,
            )
        frames = ref[positions]
        distances = {
            name: _distances_ms(axes[name], frames, name in interp)
            for name in limits
        }
        bad = np.logical_or.reduce(
            [values > limits[name] for name, values in distances.items()]
        )
        good = np.flatnonzero(~bad)
        interior = (
            positions[bad]
            if not good.size
            else positions[
                bad
                & (positions >= positions[good[0]])
                & (positions <= positions[good[-1]])
            ]
        )
        if interior.size:
            raise status.DataDefectError(
                "Master frames inside the interval exceed alignment limits",
                reason_code=reasons.FMT_ALIGNMENT_INTERIOR_GAP,
                observed={
                    **observed,
                    "interior_bad_count": int(interior.size),
                    "interior_bad_positions": interior[
                        : _common.MAX_LISTED
                    ].tolist(),
                },
                thresholds={"tolerance_ms": limits},
            )
        lo, hi = int(good[0]), int(good[-1])
        if not self.params.get("allow_tail_drop", True) and (
            lo or hi + 1 < frames.size
        ):
            raise status.DataDefectError(
                "Edge frames exceed the limit and trimming is disabled",
                reason_code=reasons.FMT_ALIGNMENT_EDGE_TRIM_DISALLOWED,
                observed={
                    **observed,
                    "trim_head": lo,
                    "trim_tail": int(frames.size - hi - 1),
                },
            )
        first, last = int(positions[lo]), int(positions[hi])
        masks = []
        if first or last + 1 < ref.size:
            dropped = np.ones(ref.size, dtype=bool)
            dropped[first : last + 1] = False
            masks.append(
                reporting.MaskEvidence(
                    mask_id="fmt012_alignment_trimmed",
                    asset_id=f"timestamps/{master}.json",
                    domain="video_frame"
                    if master.startswith("video_")
                    else "state_frame",
                    timeline_id=master,
                    time_base="frame_index",
                    length=int(ref.size),
                    usage="defect",
                    denominator_ref=reporting.full_axis_denominator(master),
                    rle=runs.bool_to_rle(dropped),
                    participates_in_gate=True,
                )
            )
        observed["frames"] = {
            "kept_master_range": [first, last],
            "kept": last - first + 1,
            "trim_head": first,
            "trim_tail": int(ref.size - last - 1),
        }
        observed["per_stream"] = {
            name: {
                "role": "interpolate" if name in interp else "nearest",
                "max_delta_ms": float(values[lo : hi + 1].max()),
                "tolerance_ms": limits[name],
            }
            for name, values in distances.items()
        }
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"Master frames {first} through {last} meet alignment limits"
            ),
            observed=observed,
            thresholds={"tolerance_ms": limits},
            masks=masks,
        )
