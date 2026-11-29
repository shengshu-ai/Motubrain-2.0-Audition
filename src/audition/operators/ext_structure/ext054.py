# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-054: completeness of the required asset list.

Applies to MBDF episodes after conversion. The files of an episode are
compared with a list of required assets: file counts, calibration, hardware
parameters, source records and metadata. A required asset cannot be replaced
by another file. Extra files are managed by purpose; a file outside the list
is not a quality failure in itself.

The list is declared by the plan. Each entry is an object
``{name, pattern, min_count=1, allow_empty=False}`` whose `pattern` is a
glob relative to the MBDF root, such as ``camera.pt``, ``*.mp4`` or
``timestamps/video_*.json``. A plain string is shorthand for
``{name: pattern, pattern: pattern}``. Patterns are matched literally; no
alias stands in for a missing file. Extra files are only counted.

Relation to FLT-001: FLT-001 checks the signal keys of ``state.pt``, the
camera keys of ``camera.pt``, video names and whether JSON files parse. This
check works at file level: minimum counts, non-empty files, and any kind of
artifact such as calibration, hardware parameters or source records.
"""

import fnmatch
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_structure import _common
from audition.operators.ext_structure import reasons

# Upper bound on the matched file names listed per asset in the report.
_MAX_LISTED_MATCHES = 50
# Upper bound on the extra file names listed in the report.
_MAX_LISTED_EXTRAS = 20


class RequiredAssetManifestCheck(protocols.Operator):
    """Checks that enough usable files match every required asset.

    A matching file is usable when it is not empty, or when the asset sets
    ``allow_empty``.

    The verdict is decided as follows:
        fail (``DATA_DEFECT``): An asset has fewer usable files than
            `min_count` and a file matching such an asset is empty. An
            existing empty file is a defect, not a mere absence.
        warn (``EXT_ASSET_MISSING``): An asset has fewer usable files
            than `min_count` and none of the short assets has an empty file.
            The check raises a data defect, which the framework reports as
            an unverified warning because the reason code denotes missing
            evidence.
        pass: Every asset has enough usable files. Files that match no
            asset are counted in ``observed["extra_count"]``.

    Plan parameters (see `params_spec`):
        required_assets: Required assets, each a glob string or an object
            with `pattern` and optional `name`, `min_count` (default 1) and
            `allow_empty` (default false). Mandatory.
    """

    operator_id = "EXT-054"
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
                "required_assets": {
                    "type": "array",
                    "minItems": 1,
                    "description": (
                        "Required assets: glob strings, "
                        "or {name, pattern, "
                        "min_count (default 1), allow_empty (default false)}"
                    ),
                },
            },
            "required": ["required_assets"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check lists files without reading them."""
        return protocols.AssetRequirements(
            note="Lists files under the MBDF root (contents not read)"
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Matches the files of the episode against the required assets.

        Args:
            ctx: Evaluation context holding the MBDF view.

        Returns:
            A passing report when every asset has enough usable files.

        Raises:
            status.DataDefectError: If an asset has too few usable files.
            status.InfrastructureError: If ``required_assets`` is malformed
                or the context has no MBDF view.
        """
        assets = _normalize_assets(self.params.get("required_assets"))
        sizes = _file_sizes(_common.mbdf_root(ctx))
        missing = []
        results = []
        matched_files: set[str] = set()
        for asset in assets:
            matches = sorted(
                name
                for name in sizes
                if fnmatch.fnmatch(name, asset["pattern"])
            )
            matched_files.update(matches)
            usable = [
                name
                for name in matches
                if sizes[name] > 0
                or (asset["allow_empty"] and sizes[name] == 0)
            ]
            empty = [name for name in matches if name not in usable]
            results.append(
                {
                    **asset,
                    "matched": matches[:_MAX_LISTED_MATCHES],
                    "usable_count": len(usable),
                    "empty": empty,
                }
            )
            if len(usable) < asset["min_count"]:
                missing.append(
                    {
                        "name": asset["name"],
                        "pattern": asset["pattern"],
                        "min_count": asset["min_count"],
                        "usable_count": len(usable),
                        "empty_files": empty,
                    }
                )
        extra = sorted(set(sizes) - matched_files)
        observed = {
            "assets": results,
            "missing": missing,
            "extra_count": len(extra),
            "extra_sample": extra[:_MAX_LISTED_EXTRAS],
            "file_count": len(sizes),
        }
        if missing:
            missing_names = [entry["name"] for entry in missing]
            has_empty_file = any(entry["empty_files"] for entry in missing)
            raise status.DataDefectError(
                f"{len(missing)} required assets missing: {missing_names}",
                reason_code=(
                    status.DATA_DEFECT
                    if has_empty_file
                    else reasons.EXT_ASSET_MISSING
                ),
                observed=observed,
                thresholds={"required_assets": assets},
                impact={"episode_blocked": False},
                suggestion="Supply the listed assets; other files cannot "
                "substitute for required assets",
            )
        return _common.passed(
            f"all {len(assets)} required assets present; "
            f"{len(extra)} extra files (not judged)",
            observed=observed,
            thresholds={"required_assets": assets},
        )


def _normalize_assets(raw_assets: Any) -> list[dict[str, Any]]:
    """Validates the ``required_assets`` parameter and fills in defaults.

    Args:
        raw_assets: Parameter value: a list of glob strings and objects.

    Returns:
        One ``{name, pattern, min_count, allow_empty}`` dict per entry.

    Raises:
        status.InfrastructureError: If an entry is neither a glob string
            nor an object with a non-empty `pattern`, or its `min_count` is
            not an integer of at least 1.
    """
    assets = []
    for index, item in enumerate(raw_assets or []):
        if isinstance(item, str):
            item = {"name": item, "pattern": item}
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("pattern"), str)
            or not item["pattern"]
        ):
            raise status.InfrastructureError(
                f"invalid param required_assets[{index}]: "
                f"must be a glob string or an object with pattern: "
                f"{item!r}"
            )
        min_count = item.get("min_count", 1)
        if (
            not isinstance(min_count, int)
            or isinstance(min_count, bool)
            or min_count < 1
        ):
            raise status.InfrastructureError(
                f"param required_assets[{index}].min_count must be an "
                f"integer >= 1: "
                f"{min_count!r}"
            )
        assets.append(
            {
                "name": str(item.get("name") or item["pattern"]),
                "pattern": item["pattern"],
                "min_count": min_count,
                "allow_empty": bool(item.get("allow_empty", False)),
            }
        )
    return assets


def _file_sizes(root: pathlib.Path) -> dict[str, int]:
    """Returns the size of every file below a directory.

    Args:
        root: Directory to scan recursively.

    Returns:
        A mapping from POSIX path relative to `root` to the size in bytes.
        A file whose size cannot be read is recorded with size -1, so it
        never counts as usable.
    """
    sizes: dict[str, int] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            try:
                sizes[relative] = path.stat().st_size
            except OSError:
                sizes[relative] = -1
    return sizes
