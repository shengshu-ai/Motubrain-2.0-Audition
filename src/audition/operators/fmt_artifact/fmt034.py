# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-034: written artifacts exist and match the artifact list.

The audit verifies the converted episode on disk after it is written.

*   With a conversion report, every entry ``{path, size, sha256}`` of its
    artifact list is checked: the file lies inside the episode root, exists
    and is a regular file, has the declared size and, when
    `verify_checksum` is set, the declared SHA-256 digest. The
    `required_artifacts` are checked as well.
*   Without a conversion report, which is the case for native MBDF input,
    the artifact list cannot be audited. Only the presence of the
    `required_artifacts` on disk is checked, and
    ``observed["manifest_audit"]`` is ``"skipped_no_conversion_report"``.
"""

import hashlib
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_artifact import _common

REASON = "FMT_ARTIFACT_MISSING_ON_DISK"
DEFAULT_REQUIRED_ARTIFACTS = ("meta.json", "state.pt")

_CHUNK_SIZE = 1 << 20
# Problem kinds that only say a file is absent. When no other kind occurs
# the result is missing evidence rather than a measured defect.
_ABSENCE_KINDS = frozenset({"required_missing", "missing"})
# Number of characters of a malformed entry quoted in the report.
_MAX_ENTRY_REPR = 200


class WrittenArtifactExistenceAudit(protocols.Operator):
    """Audits that the written artifacts exist and match their declaration.

    The verdict is decided as follows:
        warn (``MISSING_REQUIRED_ASSET``): Every problem found is an absent
            file, either a required artifact or a declared artifact.
        fail (``FMT_ARTIFACT_MISSING_ON_DISK``): At least one problem is of
            another kind: a malformed entry, a path leaving the episode
            root, or a size or SHA-256 mismatch.
        pass: Every required artifact exists and, with a conversion report,
            every declared artifact matches the disk.

    Plan parameters (see `params_spec`):
        required_artifacts: Paths, relative to the episode root, that must
            exist.
        verify_checksum: Whether to compare SHA-256 digests in addition to
            presence and size.
    """

    operator_id = "FMT-034"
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
                "required_artifacts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(DEFAULT_REQUIRED_ARTIFACTS),
                },
                "verify_checksum": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares no assets.

        Signals and PT files are deliberately not required: a missing
        ``state.pt`` is exactly what this audit has to report.
        """
        return protocols.AssetRequirements()

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the artifact list and required artifacts with the disk.

        Args:
            ctx: Evaluation context holding the MBDF view and, for converted
                input, the conversion report.

        Returns:
            A passing report when no problem is found.

        Raises:
            status.EvidenceInsufficientError: If the only problems are
                absent files. The reason code is ``MISSING_REQUIRED_ASSET``.
            status.DataDefectError: If any other problem is found.
        """
        required = list(
            self.params.get("required_artifacts", DEFAULT_REQUIRED_ARTIFACTS)
        )
        verify_checksum = bool(self.params.get("verify_checksum", True))
        root = _common.mbdf_root(ctx)
        entries = _common.artifact_entries(ctx)
        problems: list[dict[str, Any]] = []

        if entries is not None:
            for index, entry in enumerate(entries):
                problems += _entry_problems(root, index, entry, verify_checksum)
        for relative_path in required:
            path = _resolve_inside(root, relative_path)
            if path is None:
                problems.append(
                    {"kind": "path_escapes_root", "path": relative_path}
                )
            elif not path.is_file():
                problems.append(
                    {"kind": "required_missing", "path": relative_path}
                )

        if entries is None:
            manifest_audit = "skipped_no_conversion_report"
        elif verify_checksum:
            manifest_audit = "verified"
        else:
            manifest_audit = "verified_size_only"
        observed = {
            "manifest_audit": manifest_audit,
            "declared_artifacts": None if entries is None else len(entries),
            "required_artifacts": required,
        }
        thresholds = {
            "required_artifacts": required,
            "verify_checksum": verify_checksum,
        }
        if problems:
            kinds = sorted({problem["kind"] for problem in problems})
            only_absent = set(kinds) <= _ABSENCE_KINDS
            error_class = (
                status.EvidenceInsufficientError
                if only_absent
                else status.DataDefectError
            )
            raise error_class(
                f"{len(problems)} mismatches between conversion artifacts "
                f"and disk: {kinds}",
                reason_code=(
                    status.MISSING_REQUIRED_ASSET if only_absent else REASON
                ),
                observed={**observed, "problems": problems},
                thresholds=thresholds,
                evidence={
                    "input_id": ctx.episode.input_id if ctx.episode else None
                },
                suggestion=(
                    "artifacts missing or rewritten; clear the conversion "
                    "cache and reconvert this episode"
                ),
            )
        manifest_summary = (
            ""
            if entries is None
            else f"; {len(entries)} manifest entries match disk"
        )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"all {len(required)} required artifacts present"
            + manifest_summary,
            observed=observed,
            thresholds=thresholds,
        )


def _sha256(path: pathlib.Path) -> str:
    """Returns the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_inside(
    root: pathlib.Path, relative_path: str
) -> pathlib.Path | None:
    """Resolves a path below the episode root.

    Args:
        root: Root directory of the MBDF episode.
        relative_path: Declared path of an artifact.

    Returns:
        The resolved path, or None when it leaves the root, for example
        through ``../`` or an absolute path that points elsewhere.
    """
    base = root.resolve()
    target = (base / relative_path).resolve()
    return target if target == base or base in target.parents else None


def _entry_problems(
    root: pathlib.Path, index: int, entry: Any, verify_checksum: bool
) -> list[dict[str, Any]]:
    """Checks one entry of the artifact list against the disk.

    Only the first problem of an entry is reported: a malformed entry, a
    path leaving the root, an absent file, a size mismatch and a digest
    mismatch are checked in this order. A declared size that is not an
    integer and an empty digest are not compared.

    Args:
        root: Root directory of the MBDF episode.
        index: Position of the entry in the artifact list.
        entry: Entry as declared by the conversion report.
        verify_checksum: Whether to compare the SHA-256 digest.

    Returns:
        A list with one problem, or an empty list when the entry matches.
    """
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("path"), str)
        or not entry["path"]
    ):
        return [
            {
                "kind": "malformed_entry",
                "path": None,
                "index": index,
                "entry": repr(entry)[:_MAX_ENTRY_REPR],
            }
        ]
    relative_path = entry["path"]
    path = _resolve_inside(root, relative_path)
    if path is None:
        return [
            {"kind": "path_escapes_root", "path": relative_path, "index": index}
        ]
    if not path.is_file():
        return [{"kind": "missing", "path": relative_path, "index": index}]
    actual_size = path.stat().st_size
    declared_size = entry.get("size")
    if (
        isinstance(declared_size, int)
        and not isinstance(declared_size, bool)
        and declared_size != actual_size
    ):
        return [
            {
                "kind": "size_mismatch",
                "path": relative_path,
                "declared": declared_size,
                "actual": actual_size,
            }
        ]
    declared_digest = entry.get("sha256")
    if verify_checksum and isinstance(declared_digest, str) and declared_digest:
        actual_digest = _sha256(path)
        if actual_digest != declared_digest.lower():
            return [
                {
                    "kind": "sha256_mismatch",
                    "path": relative_path,
                    "declared": declared_digest,
                    "actual": actual_digest,
                }
            ]
    return []
