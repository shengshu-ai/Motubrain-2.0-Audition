# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers shared by the operators of the `ext_camera` package.

Contains the `cameras` parameter schema and its validation, access to the
per-camera quality context of the episode metadata, tensor conversion, and
`Findings`, which collects per-camera findings into one report. The module
does not import other operator packages.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status

# The `cameras` parameter is required, needs at least one camera and has no
# default. Copy the schema before handing it out.
CAMERAS_SPEC = {"type": "array", "items": {"type": "string"}, "minItems": 1}

_SEVERITY_RANK = {"pass": 0, "warn": 1, "fail": 2}
_VERDICT_BY_RANK = {0: "pass", 1: "warn", 2: "fail"}
_DISPOSITION = {"pass": "accept", "warn": "warn", "fail": "quarantine"}


def cameras_param(params: dict[str, Any]) -> list[str]:
    """Returns the configured cameras.

    Args:
        params: Operator parameters.

    Returns:
        The camera names as a new list.

    Raises:
        status.EvidenceInsufficientError: If no camera is configured.
    """
    cameras = list(params.get("cameras") or [])
    if not cameras:
        raise status.EvidenceInsufficientError(
            "cameras param not set (required, at least 1 camera)"
        )
    return cameras


def require_view(ctx: protocols.EvaluationContext) -> protocols.EpisodeView:
    """Returns the episode view of the context.

    Raises:
        status.DataDefectError: If the context has no view. The reason code
            is ``MISSING_REQUIRED_ASSET``.
    """
    if ctx.view is None:
        raise status.DataDefectError(
            "context lacks an MBDF data view",
            reason_code=status.MISSING_REQUIRED_ASSET,
        )
    return ctx.view


def require_cameras(view: protocols.EpisodeView, cameras: list[str]) -> None:
    """Checks that every configured camera exists in the episode.

    Args:
        view: Episode view.
        cameras: Configured camera names.

    Raises:
        status.DataDefectError: If a camera is absent. The reason code is
            ``MISSING_REQUIRED_ASSET``.
    """
    missing = [name for name in cameras if name not in view.list_cameras()]
    if missing:
        raise status.DataDefectError(
            f"configured cameras missing from the data: {missing}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={
                "missing_cameras": missing,
                "available": view.list_cameras(),
            },
            suggestion=(
                "Check the cameras param against meta.cameras in the "
                "conversion output"
            ),
        )


def camera_context(view: protocols.EpisodeView, camera: str) -> dict[str, Any]:
    """Returns the quality context that the converter declared for a camera.

    The entry is read from ``quality_context.cameras.<camera>`` of the
    episode metadata and holds, for example, the extrinsic semantics.

    Returns:
        A copy of the entry, or an empty dict when there is none.
    """
    cameras = ((view.meta or {}).get("quality_context") or {}).get(
        "cameras"
    ) or {}
    entry = cameras.get(camera)
    return dict(entry) if isinstance(entry, dict) else {}


def to_numpy(value: Any) -> np.ndarray:
    """Converts a tensor or array-like value to a float64 array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


@dataclasses.dataclass
class Findings:
    """Collects findings across cameras and turns them into one report.

    The verdict is the most severe finding (fail over warn over pass) and the
    report-level reason code is that of the first finding with that severity.

    Attributes:
        items: Findings in the order they were added, each a pair of
            severity (``"warn"`` or ``"fail"``) and failure description.
    """

    items: list[tuple[str, reporting.FailureDescription]] = dataclasses.field(
        default_factory=list
    )

    def add(
        self,
        severity: str,
        reason_code: str,
        summary: str,
        *,
        observed: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        suggestion: str = "",
    ) -> None:
        """Records one finding.

        Args:
            severity: ``"warn"`` or ``"fail"``.
            reason_code: Stable machine-readable reason code.
            summary: One-sentence description, also used as the detail text.
            observed: Measured values.
            thresholds: Thresholds the values were compared with.
            suggestion: Suggested handling.
        """
        self.items.append(
            (
                severity,
                reporting.FailureDescription(
                    summary=summary,
                    detail=summary,
                    reason_code=reason_code,
                    observed=observed,
                    thresholds=thresholds,
                    suggestion=suggestion,
                ),
            )
        )

    def report(
        self,
        *,
        pass_summary: str,
        issue_summary: str,
        details: dict[str, Any],
        thresholds: dict[str, Any] | None = None,
    ) -> reporting.OperatorReport:
        """Builds the operator report from the collected findings.

        Args:
            pass_summary: Report summary when there is no finding.
            issue_summary: Prefix of the summary when there are findings; the
                description of the leading finding is appended, followed by
                the number of further findings. The reason code of that
                finding is reported in the `reason_code` field.
            details: Report details.
            thresholds: Report thresholds.

        Returns:
            A completed report carrying every finding as a failure
            description.
        """
        worst = max(
            (_SEVERITY_RANK[severity] for severity, _ in self.items),
            default=0,
        )
        verdict = _VERDICT_BY_RANK[worst]
        leading = next(
            (
                failure
                for severity, failure in self.items
                if _SEVERITY_RANK[severity] == worst
            ),
            None,
        )
        summary = pass_summary
        if verdict != "pass" and leading is not None:
            summary = f"{issue_summary}: {leading.summary}"
            if len(self.items) > 1:
                summary += f" (+{len(self.items) - 1} more finding(s))"
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict=verdict,
            disposition=_DISPOSITION[verdict],
            reason_code=leading.reason_code if verdict != "pass" else None,
            summary=summary,
            failures=[failure for _, failure in self.items],
            thresholds=thresholds,
            details=details,
        )
