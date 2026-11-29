# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""BIZ-XYZ-DISTRIBUTION: audit of the end-effector position distribution.

Summarises the x, y and z coordinates of the selected pose signals and warns
when a coordinate leaves the expected workspace.
"""

import math
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status

BIZ_XYZ_OUT_OF_RANGE = "BIZ_XYZ_OUT_OF_RANGE"
DEFAULT_SIGNALS = ("endpose_left", "endpose_right")

_ENDPOSE_PREFIX = "endpose_"


class XyzDistributionCheck(protocols.Operator):
    """Checks that end-effector positions stay inside the workspace.

    The first three channels of every selected signal are read as x, y and
    z. The mean, minimum, maximum and the 1st and 99th percentiles of each
    axis are reported. An axis is extreme when the absolute value of its
    minimum or maximum exceeds `coordinate_limit`.

    Verdict:
        pass: No axis is extreme.
        warn: At least one axis is extreme; the trajectory needs a manual
            review for drift or a wrong coordinate frame.
        fail: The parameters are invalid, a signal is missing or has fewer
            than three channels, or a position is not finite.

    Plan parameters (see `params_spec`):
        signals: Pose signal keys to audit.
        coordinate_limit: Largest allowed absolute coordinate in metres.
    """

    operator_id = "BIZ-XYZ-DISTRIBUTION"
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(DEFAULT_SIGNALS),
                },
                "coordinate_limit": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": 5.0,
                },
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Summarises the coordinates and flags the axes out of range.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report when every axis is within the limit, otherwise
            a warning that lists the extreme axes.

        Raises:
            status.DataDefectError: If the parameters are invalid, a signal
                is missing or has fewer than three channels, or a position
                is not finite.
        """
        if ctx.view is None:
            raise status.DataDefectError(
                "EpisodeView is missing",
                reason_code=status.MISSING_REQUIRED_ASSET,
                suggestion="ensure an MbdfView is built and provided",
            )

        signals_param = self.params.get("signals", DEFAULT_SIGNALS)
        if not signals_param:
            raise status.DataDefectError(
                "signals must contain at least one signal name",
                reason_code=status.DATA_DEFECT,
                suggestion="specify the xyz signals to check",
            )
        signals = tuple(str(name) for name in signals_param)

        coordinate_limit = float(self.params.get("coordinate_limit", 5.0))
        if not (math.isfinite(coordinate_limit) and coordinate_limit > 0.0):
            raise status.DataDefectError(
                f"coordinate_limit must be a finite positive number, "
                f"got {coordinate_limit}",
                reason_code=status.DATA_DEFECT,
                suggestion="set coordinate_limit to a valid float > 0",
            )

        available_signals = ctx.view.list_signals()
        missing = [name for name in signals if name not in available_signals]
        if missing:
            raise status.DataDefectError(
                f"required xyz signals missing: {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_signals": missing},
                impact={"affected_signals": missing},
                suggestion="check the signal config or re-export the episode",
            )

        stats = {
            axis_name: _axis_stats(values)
            for axis_name, values in _load_axes(ctx.view, signals).items()
        }
        extreme = [
            axis_name
            for axis_name, item in stats.items()
            if (
                abs(item["min"]) > coordinate_limit
                or abs(item["max"]) > coordinate_limit
            )
        ]

        details = {
            "signals": list(signals),
            "coordinate_limit": coordinate_limit,
            "per_axis": stats,
            "extreme_axes": extreme,
        }

        if extreme:
            failure = reporting.FailureDescription(
                summary=f"xyz coordinates exceed the workspace: {extreme}",
                detail=(
                    f"absolute coordinate exceeds {coordinate_limit} m: "
                    f"{extreme}"
                ),
                reason_code=BIZ_XYZ_OUT_OF_RANGE,
                observed={
                    "extreme_axes": extreme,
                    "per_axis": {
                        axis_name: item
                        for axis_name, item in stats.items()
                        if axis_name in extreme
                    },
                },
                thresholds={
                    "coordinate_limit": {
                        "operator": "<=",
                        "value": coordinate_limit,
                        "unit": "m",
                    }
                },
                suggestion=(
                    "review the end-effector trajectory for abnormal drift "
                    "or a frame calibration error"
                ),
            )
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="warn",
                disposition="warn",
                reason_code=BIZ_XYZ_OUT_OF_RANGE,
                summary=f"xyz coordinates exceed the workspace: {extreme}",
                failures=[failure],
                details=details,
                observed={"extreme_axes_count": len(extreme)},
            )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="xyz coordinates are within the expected workspace",
            details=details,
            observed={"extreme_axes_count": 0},
        )


def _axis_stats(values: np.ndarray) -> dict[str, float]:
    """Returns the mean, range and 1st/99th percentiles of one axis."""
    values = values.astype(np.float64, copy=False)
    if values.size == 0:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "p01": 0.0, "p99": 0.0}
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "p01": float(np.quantile(values, 0.01)),
        "p99": float(np.quantile(values, 0.99)),
    }


def _xyz_axis_prefix(signal: str) -> str:
    """Returns the axis name prefix of a signal, without ``endpose_``."""
    if signal.startswith(_ENDPOSE_PREFIX):
        return signal[len(_ENDPOSE_PREFIX) :]
    return signal


def _load_axes(
    view: protocols.EpisodeView, signals: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Loads the x, y and z coordinates of every signal.

    Args:
        view: Episode view.
        signals: Pose signal keys that exist in the view.

    Returns:
        A mapping from axis name (``<prefix>_x`` and so on) to the
        coordinates along that axis, in signal order.

    Raises:
        status.DataDefectError: If a signal has fewer than three channels or
            contains non-finite positions.
    """
    axes: dict[str, np.ndarray] = {}
    signal_shapes: dict[str, list[int]] = {}
    for name in signals:
        tensor = view.load_signal(name)
        values = np.asarray(
            tensor.cpu().numpy() if hasattr(tensor, "cpu") else tensor,
            dtype=np.float64,
        )
        if values.ndim == 1:
            values = values[:, None]
        signal_shapes[name] = list(values.shape)

        if values.shape[1] < 3:
            raise status.DataDefectError(
                f"xyz signal {name!r} must have at least 3 columns, "
                f"got shape {values.shape}",
                reason_code=status.DATA_DEFECT,
                observed={
                    "signals": list(signals),
                    "signal_shapes": signal_shapes,
                },
                impact={"affected_signal": name, "shape": list(values.shape)},
                suggestion="ensure the first three pose columns are xyz",
            )

        xyz = values[:, 0:3]
        _require_finite(name, xyz)

        prefix = _xyz_axis_prefix(name)
        axes[f"{prefix}_x"] = xyz[:, 0]
        axes[f"{prefix}_y"] = xyz[:, 1]
        axes[f"{prefix}_z"] = xyz[:, 2]
    return axes


def _require_finite(name: str, xyz: np.ndarray) -> None:
    """Raises a data defect when the positions contain NaN or Inf.

    Args:
        name: Signal key, used in the error.
        xyz: Positions of shape [T, 3].

    Raises:
        status.DataDefectError: If any coordinate is not finite. The error
            reports the number of non-finite values and the first affected
            frame.
    """
    finite_mask = np.isfinite(xyz)
    if finite_mask.all():
        return
    non_finite_rows = np.where(~finite_mask.all(axis=1))[0]
    first_index = int(non_finite_rows[0])
    non_finite_count = int((~finite_mask).sum())
    raise status.DataDefectError(
        f"xyz signal {name!r} contains non-finite values (NaN/Inf):"
        f" {non_finite_count} in total, first at frame {first_index}",
        reason_code=status.DATA_DEFECT,
        observed={
            "signal": name,
            "non_finite_count": non_finite_count,
            "nan_count": int(np.isnan(xyz).sum()),
            "inf_count": int(np.isinf(xyz).sum()),
            "first_index": first_index,
            "total_frames": int(xyz.shape[0]),
        },
        impact={
            "affected_signal": name,
            "first_index": first_index,
            "non_finite_count": non_finite_count,
        },
        suggestion="trace non-finite values (NaN/Inf) in pose estimation "
        "or data capture",
    )
