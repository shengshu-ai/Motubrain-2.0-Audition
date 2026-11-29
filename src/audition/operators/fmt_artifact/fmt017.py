# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-017: uniqueness of PT output keys and reserved paths.

A converter must not write the same key twice into one PT target, write a
duplicate mask key, or let an action target occupy ``camera.pt``. This audit
verifies the same invariants on the MBDF artifacts after they are written
and reports these kinds of collision:

*   ``duplicate_declared_key``: ``signals`` in ``meta.json`` declares the
    same signal key more than once.
*   ``mask_key_collision``: a key ending in the reserved suffix
    ``__valid__`` is declared as a signal, which collides with the key
    space of validity masks.
*   ``camera_reserved_key``: a declared signal, or a key of a PT file other
    than ``camera.pt``, uses a camera name.
*   ``reserved_path_misuse``: ``camera.pt``, the path reserved for the
    camera configuration, holds an entry that is not a camera calibration.
*   ``duplicate_pt_path``: the artifact list of the conversion declares the
    same ``.pt`` path more than once.
"""

import collections
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_artifact import _common

REASON = "FMT_PT_KEY_COLLISION"
MASK_SUFFIX = "__valid__"
CAMERA_PT = "camera.pt"


class PtKeyUniquenessAudit(protocols.Operator):
    """Audits PT output keys for duplicates and misuse of reserved names.

    The verdict is decided as follows:
        fail (``CONTAINER_CORRUPTED``): ``meta.json`` is unreadable, or a
            PT file cannot be loaded as a dict.
        fail (``FMT_PT_KEY_COLLISION``): At least one collision of the kinds
            listed in the module docstring is found.
        pass: No collision is found.

    A missing ``meta.json`` is raised as a data defect with
    ``MISSING_REQUIRED_ASSET``, which the framework reports as an unverified
    warning.

    The audit takes no plan parameters.
    """

    operator_id = "FMT-017"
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
            "properties": {},
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares no assets.

        Signals are deliberately not required: ``camera.pt`` and the
        artifact list must still be audited when ``state.pt`` is missing.
        """
        return protocols.AssetRequirements()

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Looks for key collisions in the PT files of the episode.

        Args:
            ctx: Evaluation context holding the MBDF view and, for converted
                input, the conversion report.

        Returns:
            A passing report when no collision is found.

        Raises:
            status.DataDefectError: If a collision is found, or
                ``meta.json`` or a PT file cannot be read.
        """
        root = _common.mbdf_root(ctx)
        meta = _common.read_meta(root)
        declared = _common.str_list(meta.get("signals"))
        meta_cameras = _common.str_list(meta.get("cameras"))
        pt_files = _pt_files(root)
        payloads = {
            relative_path: _common.load_pt_dict(root, relative_path)
            for relative_path in pt_files
        }
        camera_payload = payloads.get(CAMERA_PT, {})
        camera_names = set(meta_cameras) | {
            key
            for key, value in camera_payload.items()
            if isinstance(value, dict)
        }
        entries = _common.artifact_entries(ctx)
        declared_pt_paths = [
            entry["path"]
            for entry in (entries or [])
            if isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and entry["path"].endswith(".pt")
        ]

        collisions = [
            *_declared_key_collisions(declared, camera_names),
            *_payload_collisions(payloads, camera_names),
            *_duplicate_path_collisions(declared_pt_paths),
        ]
        observed = {
            "pt_files": pt_files,
            "declared_signals": len(declared),
            "camera_names": sorted(camera_names),
            "manifest_pt_paths": (
                None if entries is None else len(declared_pt_paths)
            ),
        }
        if collisions:
            kinds = sorted({collision["kind"] for collision in collisions})
            raise status.DataDefectError(
                f"{len(collisions)} PT output key collisions: {kinds}",
                reason_code=REASON,
                observed={**observed, "collisions": collisions},
                evidence={
                    "input_id": ctx.episode.input_id if ctx.episode else None
                },
                suggestion=(
                    "fix the PT target keys/camera names in the "
                    "conversion config to avoid duplicates and reserved "
                    "keys, then re-export"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"keys unique across {len(pt_files)} PT files, no "
            "reserved paths used",
            observed=observed,
        )


def _pt_files(root: pathlib.Path) -> list[str]:
    """Returns the sorted relative paths of the PT files below a root."""
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*.pt")
        if path.is_file()
    )


def _declared_key_collisions(
    declared: list[str], camera_names: set[str]
) -> list[dict[str, Any]]:
    """Finds collisions among the signal keys declared in ``meta.json``.

    Args:
        declared: Signal keys in declaration order, duplicates included.
        camera_names: Names reserved for cameras.

    Returns:
        Collisions of kind ``duplicate_declared_key``, then
        ``mask_key_collision``, then ``camera_reserved_key``.
    """
    collisions: list[dict[str, Any]] = []
    for key, count in collections.Counter(declared).items():
        if count > 1:
            collisions.append(
                {
                    "kind": "duplicate_declared_key",
                    "path": "meta.json",
                    "key": key,
                    "count": count,
                }
            )
    unique_keys = list(dict.fromkeys(declared))
    for key in unique_keys:
        if key.endswith(MASK_SUFFIX):
            collisions.append(
                {
                    "kind": "mask_key_collision",
                    "path": "meta.json",
                    "key": key,
                    "base": key[: -len(MASK_SUFFIX)],
                }
            )
    for key in unique_keys:
        if key in camera_names:
            collisions.append(
                {
                    "kind": "camera_reserved_key",
                    "path": "meta.json",
                    "key": key,
                }
            )
    return collisions


def _payload_collisions(
    payloads: dict[str, dict[Any, Any]], camera_names: set[str]
) -> list[dict[str, Any]]:
    """Finds collisions among the keys stored in the PT files.

    Args:
        payloads: Top-level dict of every PT file by relative path.
        camera_names: Names reserved for cameras.

    Returns:
        Collisions of kind ``camera_reserved_key`` for the files other than
        ``camera.pt``, then ``reserved_path_misuse`` for the entries of
        ``camera.pt`` that are not calibration dicts.
    """
    collisions: list[dict[str, Any]] = []
    for relative_path, payload in payloads.items():
        if relative_path == CAMERA_PT:
            continue
        for key in payload:
            if isinstance(key, str) and key in camera_names:
                collisions.append(
                    {
                        "kind": "camera_reserved_key",
                        "path": relative_path,
                        "key": key,
                    }
                )
    for key, value in payloads.get(CAMERA_PT, {}).items():
        if not isinstance(value, dict):
            collisions.append(
                {
                    "kind": "reserved_path_misuse",
                    "path": CAMERA_PT,
                    "key": str(key),
                    "value_type": type(value).__name__,
                }
            )
    return collisions


def _duplicate_path_collisions(pt_paths: list[str]) -> list[dict[str, Any]]:
    """Finds the PT paths that the artifact list declares more than once."""
    return [
        {"kind": "duplicate_pt_path", "path": path, "count": count}
        for path, count in collections.Counter(pt_paths).items()
        if count > 1
    ]
