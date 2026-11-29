# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers for the FMT-017 and FMT-034 tests.

Builds conversion reports and evaluation contexts for MBDF episodes created
below `tmp_path`. The helpers are not placed in `conftest.py`: every test
package has a module of that name, and importing from it by name would pick
up the wrong package when the whole test tree is collected in one run.
"""

import hashlib
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as mbdf_view


def manifest(directory: pathlib.Path) -> list[dict[str, Any]]:
    """Returns the artifact list describing every file below a directory."""
    return [
        {
            "path": str(path.relative_to(directory)),
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def conversion(
    ep: pathlib.Path,
    *,
    params: dict[str, Any] | None = None,
    artifacts: list[Any] | None = None,
) -> reporting.ConversionReport:
    """Builds the conversion report of a completed fake conversion.

    Args:
        ep: Episode directory.
        params: Conversion parameters recorded in the report.
        artifacts: Artifact list; defaults to the files found on disk.

    Returns:
        The conversion report.
    """
    return reporting.ConversionReport(
        episode_id="ep",
        converter={
            "converter_id": "fake",
            "version": "0",
            "source_format": "fakefmt",
            "target_format": "mbdf",
            "selected_by": "explicit",
        },
        params=dict(params or {}),
        execution_status="completed",
        artifacts=manifest(ep) if artifacts is None else artifacts,
    )


def make_ctx(
    ep: pathlib.Path,
    params: dict[str, Any] | None = None,
    conv: reporting.ConversionReport | None = None,
) -> protocols.EvaluationContext:
    """Builds the evaluation context of an audit that runs after conversion.

    Args:
        ep: Episode directory.
        params: Operator parameters.
        conv: Conversion report; None stands for native MBDF input.

    Returns:
        The evaluation context.
    """
    return protocols.EvaluationContext(
        params=dict(params or {}),
        view=mbdf_view.MbdfView(str(ep), "ep"),
        conversion=conv,
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(ep),
            format="mbdf",
            input_digest="d",
        ),
    )
