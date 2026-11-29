# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-050 (LeRobot variant): container readability and structure.

This check shares its operator id with the MCAP variant and differs in the
variant id. The container of a LeRobot episode is the Parquet file that
holds the episode rows together with the dataset metadata tables (`info`,
`episodes`, `tasks`). In v2.x datasets each episode has its own Parquet
file and the metadata tables are JSON Lines files; in v3.0 datasets
episodes share Parquet files and the tables are Parquet files.

The check runs before conversion. A failure stops the conversion of the
episode.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_lerobot import _common
from audition.operators.fmt_lerobot import reasons

_META_NAMES = ("info", "episodes", "tasks")
_SUPPORTED_VERSIONS = ("v2", "v3")
_OBSERVED_KEYS = (
    "num_rows",
    "num_columns",
    "num_row_groups",
    "file_size",
    "codebase_version",
)


class LerobotContainerIntegrityCheck(protocols.Operator):
    """Checks that the container of a LeRobot episode is readable.

    The verdict is decided in this order:

    *   fail with `CONTAINER_CORRUPTED` when the Parquet file is missing,
        lacks the `PAR1` magic at either end, or has an unreadable footer;
    *   fail with `EXT_CONTAINER_META_CORRUPTED` when `meta/info.json` or a
        required metadata table is missing or cannot be parsed;
    *   warn with `EXT_CONTAINER_VERSION_UNSUPPORTED` when the declared
        `codebase_version` is absent or outside the supported prefixes;
    *   fail with `EXT_CONTAINER_TOO_FEW_ROWS` when the episode has fewer
        rows than `min_rows`;
    *   pass otherwise.

    Plan parameters (see `params_spec`):
        min_rows: Smallest accepted number of rows of the episode.
        required_meta: Metadata tables that must exist and parse.
        supported_versions: Accepted prefixes of `codebase_version`.
    """

    operator_id = "EXT-050"
    variant_id = "lerobot"
    version = "0.2.1"
    supported_formats = ("lerobot",)
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "min_rows": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "minimum parquet rows (below → fail)",
                },
                "required_meta": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(_META_NAMES)},
                    "default": list(_META_NAMES),
                    "description": "meta files that must exist and parse",
                },
                "supported_versions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(_SUPPORTED_VERSIONS),
                    "description": "allowed codebase_version prefixes",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check reads the source view only."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="LerobotView.container_info() and read_meta()",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the Parquet container and the metadata of the episode.

        Args:
            ctx: Evaluation context holding the LeRobot source view.

        Returns:
            A passing report with the row, column and row-group counts.

        Raises:
            status.DataDefectError: If the container is damaged, a required
                metadata table is unusable or the episode has too few rows.
            status.EvidenceInsufficientError: If the dataset version is not
                supported, so the structure cannot be verified.
            status.InfrastructureError: If the context has no LeRobot
                source view.
        """
        view = _common.lerobot_view(ctx, self.operator_id)
        min_rows = int(self.params.get("min_rows", 1))
        required = list(self.params.get("required_meta") or _META_NAMES)
        versions = list(
            self.params.get("supported_versions") or _SUPPORTED_VERSIONS
        )
        thresholds = {
            "min_rows": min_rows,
            "required_meta": required,
            "supported_versions": versions,
        }
        info = view.container_info()
        if not info.get("ok"):
            raise _container_error(info, view.uri, thresholds)
        version = info.get("codebase_version")
        if not version or not any(
            str(version).startswith(prefix) for prefix in versions
        ):
            raise status.EvidenceInsufficientError(
                f"codebase_version={version!r} not in supported range "
                f"{versions}; container structure cannot be checked "
                "against a supported layout",
                reason_code=reasons.EXT_CONTAINER_VERSION_UNSUPPORTED,
                observed={"codebase_version": version},
                thresholds=thresholds,
                suggestion=(
                    "convert to a LeRobot layout of a supported version "
                    f"({' / '.join(versions)}), or relax "
                    "supported_versions once compatibility is confirmed"
                ),
            )
        problems = _meta_problems(view, required, info.get("meta_present"))
        if problems:
            names = [problem["meta"] for problem in problems]
            raise status.DataDefectError(
                f"LeRobot meta missing or unparseable: {names}",
                reason_code=reasons.EXT_CONTAINER_META_CORRUPTED,
                observed={"problems": problems},
                thresholds=thresholds,
                impact={"episode_blocked": True},
                suggestion=(
                    f"add or re-export the {', '.join(names)} metadata "
                    "under meta/, then resubmit"
                ),
            )
        rows = int(info.get("num_rows") or 0)
        if rows < min_rows:
            raise status.DataDefectError(
                f"episode parquet row count {rows} below minimum {min_rows}",
                reason_code=reasons.EXT_CONTAINER_TOO_FEW_ROWS,
                observed={"num_rows": rows},
                thresholds=thresholds,
                impact={"episode_blocked": False},
                suggestion="confirm the export is complete; empty episodes "
                "should be filtered upstream",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"container intact: {rows} rows, "
            f"{info.get('num_columns')} columns, "
            f"{info.get('num_row_groups')} row groups, codebase {version}",
            observed={key: info.get(key) for key in _OBSERVED_KEYS},
            thresholds=thresholds,
        )


def _container_error(
    info: dict[str, Any], uri: str, thresholds: dict[str, Any]
) -> status.DataDefectError:
    """Builds the failure for a container the view could not open.

    Args:
        info: Result of `container_info()` with `ok` false.
        uri: URI of the Parquet file.
        thresholds: Thresholds to record with the failure.

    Returns:
        The exception to raise. An unreadable `meta/info.json` is reported
        as a metadata defect, anything else as a damaged container.
    """
    if info.get("kind") == "meta_corrupted":
        return status.DataDefectError(
            f"LeRobot meta/info.json unavailable: {info.get('error')}",
            reason_code=reasons.EXT_CONTAINER_META_CORRUPTED,
            observed=info,
            thresholds=thresholds,
            impact={"episode_blocked": True},
            suggestion="add or re-export meta/info.json",
        )
    return status.DataDefectError(
        f"LeRobot parquet container corrupted: "
        f"{info.get('error', 'unknown cause')}",
        reason_code=status.CONTAINER_CORRUPTED,
        observed={
            "error": info.get("error"),
            "kind": info.get("kind"),
            "uri": uri,
        },
        thresholds=thresholds,
        impact={
            "episode_blocked": True,
            "note": "container-level corruption; episode unusable, "
            "downstream conversion halted",
        },
        suggestion="verify with pyarrow.parquet.ParquetFile; re-export "
        "this episode from the source",
    )


def _meta_problems(
    view: Any, required: list[str], present: dict[str, bool] | None
) -> list[dict[str, Any]]:
    """Returns the required metadata tables that are missing or unparsable.

    The view knows where each table lives in the layout of the dataset, so
    the error text names the right file for either dataset generation.

    Args:
        view: LeRobot source view.
        required: Names of the tables that must be usable.
        present: Presence of each table as reported by the view.

    Returns:
        One entry per unusable table with its name, whether the table
        exists on disk, and the read error.
    """
    present = present if isinstance(present, dict) else {}
    problems = []
    for name in required:
        try:
            view.read_meta(name)
        except status.DataDefectError as exc:
            problems.append(
                {
                    "meta": name,
                    "present": present.get(name),
                    "error": exc.message,
                }
            )
    return problems
