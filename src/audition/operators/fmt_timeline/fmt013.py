# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-013: convertibility of the data to be interpolated.

A signal to be interpolated must have the shape `[T, D]` with `T >= 2` and
`D` among `supported_action_dimensions` (an empty list accepts any `D`). With
`verify_2d_tensor` disabled, a one-dimensional signal is treated as `[T, 1]`.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons

DEFAULT_DIMS = (7, 10, 14, 20)


class InterpolationConvertibilityCheck(protocols.Operator):
    """Checks that signals have a shape that interpolation can convert.

    Only the shape is examined; the interpolation itself and its result are
    not.

    The check fails with ``FMT_INTERPOLATION_UNSUPPORTED_SHAPE`` when a
    signal is not two-dimensional, has fewer than two frames or has an
    unsupported number of channels. A missing signal is reported as
    ``MISSING_REQUIRED_ASSET``, which the framework downgrades to an
    unverified warning. Otherwise the check passes.

    Plan parameters (see `params_spec`):
        signals: Signal keys to be interpolated.
        supported_action_dimensions: Accepted numbers of channels; an empty
            list accepts any number.
        verify_2d_tensor: Whether a one-dimensional signal is rejected
            instead of being treated as `[T, 1]`.
    """

    operator_id = "FMT-013"
    variant_id = "mbdf"
    version = "0.1.0"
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
                    "minItems": 1,
                },
                "supported_action_dimensions": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "default": list(DEFAULT_DIMS),
                },
                "verify_2d_tensor": {"type": "boolean", "default": True},
            },
            "required": ["signals"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple(self.params.get("signals", ()))
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the shape of every signal to be interpolated.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the shape of every signal.

        Raises:
            status.DataDefectError: If a signal is missing or its shape
                cannot be interpolated.
        """
        view = ctx.view
        signals = list(self.params.get("signals") or [])
        dims = list(
            self.params.get("supported_action_dimensions", DEFAULT_DIMS)
        )
        strict_2d = bool(self.params.get("verify_2d_tensor", True))
        thresholds = {
            "supported_action_dimensions": dims,
            "verify_2d_tensor": strict_2d,
        }
        missing: list[str] = []
        invalid: list[dict[str, Any]] = []
        info: dict[str, dict[str, Any]] = {}
        for signal in signals:
            try:
                shape = list(view.load_signal(signal).shape)
            except status.AuditionError:
                missing.append(signal)
                continue
            info[signal] = {"shape": shape}
            problem = _shape_problem(signal, shape, dims, strict_2d)
            if problem:
                invalid.append(problem)
        if missing:
            raise status.DataDefectError(
                f"signals to interpolate are missing: {missing}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_signals": missing},
                suggestion="check signal names and the conversion output",
            )
        if invalid:
            raise status.DataDefectError(
                f"{len(invalid)} signals cannot be interpolated",
                reason_code=reasons.FMT_INTERPOLATION_UNSUPPORTED_SHAPE,
                observed={
                    "invalid": invalid[: _common.MAX_LISTED],
                    "signals": info,
                },
                thresholds=thresholds,
                suggestion=(
                    "interpolation needs [T>=2, D] with a supported action "
                    "dimension D"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"{len(signals)} signal shapes support interpolation",
            observed={"signals": info},
            thresholds=thresholds,
        )


def _shape_problem(
    signal: str, shape: list[int], dims: list[int], strict_2d: bool
) -> dict[str, Any] | None:
    """Describes why a signal shape cannot be interpolated, if it cannot.

    Args:
        signal: Signal key.
        shape: Shape of the signal.
        dims: Accepted numbers of channels; empty accepts any number.
        strict_2d: Whether a one-dimensional signal is rejected instead of
            being treated as `[T, 1]`.

    Returns:
        The problem description, or None when the shape is convertible.
    """
    if len(shape) == 1 and not strict_2d:
        effective = [shape[0], 1]
    elif len(shape) != 2:
        return {"signal": signal, "shape": shape, "problem": "not_2d"}
    else:
        effective = shape
    if effective[0] < 2:
        problem = "too_few_frames"
    elif dims and effective[1] not in dims:
        problem = "unsupported_dimension"
    else:
        return None
    return {"signal": signal, "shape": effective, "problem": problem}
