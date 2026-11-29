# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers shared by the action checks.

Covers signal loading and raising structured data defects.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np

from audition import protocols
from audition import status


def _to_numpy(tensor: Any) -> np.ndarray:
    """Converts a tensor or array-like value to a NumPy array."""
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def try_load(ctx: protocols.EvaluationContext, name: str) -> np.ndarray | None:
    """Loads a signal from the state container if it exists.

    Args:
        ctx: Evaluation context holding the episode view.
        name: Signal key.

    Returns:
        The signal as an array, or None when the signal is absent. A bare
        `KeyError` never escapes.
    """
    try:
        return _to_numpy(ctx.view.load_signal(name))
    except status.InfrastructureError:
        return None


def load_required(
    ctx: protocols.EvaluationContext, names: Iterable[str], operator_id: str
) -> dict[str, np.ndarray]:
    """Loads several required signals.

    Args:
        ctx: Evaluation context holding the episode view.
        names: Signal keys to load.
        operator_id: Identifier of the calling operator, used in the message.

    Returns:
        The loaded arrays by signal key.

    Raises:
        status.DataDefectError: If any signal is absent. The reason code is
            ``MISSING_REQUIRED_ASSET``.
    """
    loaded: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for name in names:
        array = try_load(ctx, name)
        if array is None:
            missing.append(name)
        else:
            loaded[name] = array
    if missing:
        raise status.DataDefectError(
            f"{operator_id}: required signals missing {missing}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"missing_signals": missing},
            suggestion="check the conversion config and confirm the signals "
            "are written to state.pt",
        )
    return loaded


def raise_problems(
    code: str,
    message: str,
    problems: list[dict[str, Any]],
    *,
    observed: dict[str, Any] | None = None,
    suggestion: str = "",
) -> None:
    """Raises a data defect when the problem list is not empty.

    Args:
        code: Reason code of the defect.
        message: Message prefix; the first problem is appended to it.
        problems: Structured description of every problem found.
        observed: Extra observed values; `problems` is added under the key
            ``problems``.
        suggestion: Recommended handling.

    Raises:
        status.DataDefectError: If `problems` is not empty.
    """
    if not problems:
        return
    raise status.DataDefectError(
        f"{message}: {problems[0]}"
        + (f" ({len(problems)} total)" if len(problems) > 1 else ""),
        reason_code=code,
        observed={**(observed or {}), "problems": problems},
        impact={"n_problems": len(problems)},
        suggestion=suggestion,
    )


def shape_of(array: np.ndarray) -> list[int]:
    """Returns the shape of an array as a list of plain integers."""
    return [int(size) for size in array.shape]
