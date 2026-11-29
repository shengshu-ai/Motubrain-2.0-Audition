# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FLT-001: required asset presence.

Verifies that the signals, cameras, videos and JSON annotations required by
the plan exist in an episode. Absence is reported with the
``MISSING_REQUIRED_ASSET`` reason code, which the framework downgrades to an
unverified warning. Corrupt assets are not handled here; they surface as read
errors from the data view.
"""

from typing import Any

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status

DEFAULT_SIGNALS = ("endpose_left", "endpose_right")

_STRING_LIST = {"type": "array", "items": {"type": "string"}}


class AssetIntegrityCheck(protocols.Operator):
    """Checks that every required asset of an episode is present.

    Plan parameters (see `params_spec`):
        required_signals: Signal keys expected in the state container.
        required_cameras: Camera keys expected in the camera container.
        required_videos: Video paths relative to the episode root.
        required_json_files: JSON files that must exist and parse.

    The check does not decode videos or validate signal values.
    """

    operator_id = "FLT-001"
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "required_signals": {
                    **_STRING_LIST,
                    "default": list(DEFAULT_SIGNALS),
                },
                "required_cameras": {**_STRING_LIST, "default": []},
                "required_videos": {**_STRING_LIST, "default": []},
                "required_json_files": {**_STRING_LIST, "default": []},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the assets this instance reads."""
        params = self.params
        return protocols.AssetRequirements(
            signals=tuple(params.get("required_signals", DEFAULT_SIGNALS)),
            cameras=tuple(params.get("required_cameras", ())),
            videos=tuple(params.get("required_videos", ())),
            json_files=tuple(params.get("required_json_files", ())),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the required assets with the episode inventory.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report when every required asset is present.

        Raises:
            status.DataDefectError: If any required asset is missing. The
                reason code is ``MISSING_REQUIRED_ASSET``.
        """
        params = self.params
        signals = list(params.get("required_signals", DEFAULT_SIGNALS))
        cameras = list(params.get("required_cameras", []))
        videos = list(params.get("required_videos", []))
        json_files = list(params.get("required_json_files", []))
        view = ctx.view

        missing = {
            "missing_signals": _missing_from_container(
                signals, view.list_signals(), view, "state.pt"
            ),
            "missing_cameras": _missing_from_container(
                cameras, view.list_cameras(), view, "camera.pt"
            ),
            "missing_videos": _missing(videos, view.list_videos()),
            "missing_json_files": _missing_json(view, json_files),
        }
        counts = {
            "signals": len(signals),
            "cameras": len(cameras),
            "videos": len(videos),
            "json_files": len(json_files),
        }
        if any(missing.values()):
            raise status.DataDefectError(
                f"required assets missing: signals "
                f"{missing['missing_signals']}"
                f" cameras {missing['missing_cameras']}"
                f" videos {missing['missing_videos']}"
                f" JSON {missing['missing_json_files']}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={**missing, "problems": _describe(missing)},
                impact={"required_counts": counts},
                evidence={
                    "input_id": ctx.episode.input_id if ctx.episode else None
                },
                suggestion=(
                    "Check the export configuration and re-export this episode"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="all required assets exist and are readable",
            details={"problems": []},
            observed={"counts": counts},
        )


def _missing(required: list[str], available: list[str]) -> list[str]:
    """Returns the required names that are not available, in order."""
    present = set(available)
    return [name for name in required if name not in present]


def _missing_from_container(
    required: list[str],
    available: list[str],
    view: protocols.EpisodeView,
    container: str,
) -> list[str]:
    """Returns missing names, treating an absent container as all missing.

    Args:
        required: Names the plan requires.
        available: Names the view reports.
        view: Episode view; its root directory is probed when it has one.
        container: File name of the container that stores the names.

    Returns:
        The missing names without duplicates, in request order.
    """
    missing = _missing(required, available)
    root = getattr(view, "_root", None)
    if required and root and not (root / container).is_file():
        missing = list(dict.fromkeys([*missing, *required]))
    return missing


def _missing_json(view: protocols.EpisodeView, names: list[str]) -> list[str]:
    """Returns the JSON files that are absent.

    A file counts as present only when it exists and parses. Read failures
    other than absence propagate to the caller.
    """
    missing = []
    for name in names:
        try:
            view.load_json(name)
        except FileNotFoundError:
            missing.append(name)
        except dataview.DataAccessError as exc:
            if exc.availability != "missing":
                raise
            missing.append(name)
    return missing


def _describe(missing: dict[str, list[str]]) -> list[str]:
    """Formats the non-empty missing groups as diagnostic messages."""
    labels = {
        "missing_signals": "missing state.pt keys",
        "missing_cameras": "missing cameras in camera.pt",
        "missing_videos": "missing videos",
        "missing_json_files": "missing json files",
    }
    return [
        f"{labels[key]}: {names}" for key, names in missing.items() if names
    ]
