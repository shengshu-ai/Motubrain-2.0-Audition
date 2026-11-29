# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers for the artifact audits FMT-017 and FMT-034.

The helpers locate the MBDF episode root, read ``meta.json`` strictly, load
PT files safely and return the artifact list of the conversion report.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from audition import deps
from audition import protocols
from audition import status


def mbdf_root(ctx: protocols.EvaluationContext) -> pathlib.Path:
    """Returns the root directory of the converted MBDF episode.

    The URI of the MBDF view takes precedence over the URI of the episode
    record.

    Raises:
        status.InfrastructureError: If the context carries neither URI.
    """
    uri = getattr(ctx.view, "uri", None) or getattr(ctx.episode, "uri", None)
    if not uri:
        raise status.InfrastructureError(
            "context lacks an MBDF view/episode URI; cannot audit "
            "conversion artifacts"
        )
    return pathlib.Path(uri)


def read_meta(root: pathlib.Path) -> dict[str, Any]:
    """Reads ``meta.json`` and turns every read problem into a data defect.

    Args:
        root: Root directory of the MBDF episode.

    Returns:
        The parsed top-level object.

    Raises:
        status.DataDefectError: If the file is missing (reason code
            ``MISSING_REQUIRED_ASSET``), cannot be parsed, or its top level
            is not an object (reason code ``CONTAINER_CORRUPTED``).
    """
    path = root / "meta.json"
    if not path.is_file():
        raise status.DataDefectError(
            f"missing meta.json: {root}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"path": "meta.json"},
            suggestion=(
                "check the conversion artifacts and re-export this episode"
            ),
        )
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise status.DataDefectError(
            f"meta.json cannot be parsed: {exc}",
            reason_code=status.CONTAINER_CORRUPTED,
            observed={"path": "meta.json", "error": str(exc)},
            suggestion="meta.json is corrupted; re-export this episode",
        ) from exc
    if not isinstance(meta, dict):
        raise status.DataDefectError(
            "meta.json top level is not an object",
            reason_code=status.CONTAINER_CORRUPTED,
            observed={"path": "meta.json", "type": type(meta).__name__},
            suggestion="meta.json is corrupted; re-export this episode",
        )
    return meta


def str_list(value: Any) -> list[str]:
    """Returns the strings of a name list declared in the metadata.

    A value that is not a list is a format error, which the format and
    structure checks report. Here it is treated as an empty list.
    """
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def load_pt_dict(root: pathlib.Path, relative_path: str) -> dict[Any, Any]:
    """Loads a PT file with ``weights_only`` and requires a dict payload.

    Args:
        root: Root directory of the MBDF episode.
        relative_path: Path of the PT file relative to `root`.

    Returns:
        The top-level dict stored in the file.

    Raises:
        status.DataDefectError: If the file cannot be loaded or its top
            level is not a dict. The reason code is ``CONTAINER_CORRUPTED``.
    """
    try:
        payload = deps.torch.load(root / relative_path, weights_only=True)
    except Exception as exc:
        raise status.DataDefectError(
            f"{relative_path} cannot be loaded: {exc}",
            reason_code=status.CONTAINER_CORRUPTED,
            observed={
                "path": relative_path,
                "error": f"{type(exc).__name__}: {exc}",
            },
            suggestion="PT file corrupted or truncated; re-export this episode",
        ) from exc
    if not isinstance(payload, dict):
        raise status.DataDefectError(
            f"{relative_path} top level is not a dict",
            reason_code=status.CONTAINER_CORRUPTED,
            observed={"path": relative_path, "type": type(payload).__name__},
            suggestion="PT output should be a key→tensor dict; re-export this "
            "episode",
        )
    return payload


def artifact_entries(ctx: protocols.EvaluationContext) -> list[Any] | None:
    """Returns the artifact list of the conversion report, unvalidated.

    Returns:
        The entries of ``ConversionReport.artifacts``; an empty list when
        the attribute is not a list; None when there is no conversion
        report, which is the case for native MBDF input.
    """
    conversion = ctx.conversion
    if conversion is None:
        return None
    artifacts = getattr(conversion, "artifacts", None)
    return list(artifacts) if isinstance(artifacts, list) else []
