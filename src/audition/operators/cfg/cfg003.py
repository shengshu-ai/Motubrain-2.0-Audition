# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CFG-003: input locations and format support.

Consumes the input manifest of a run in one pass. Every input must have a
locatable URI and a declared format, and the format must be MBDF or have the
raw reader or converter that the current run mode needs. An unsupported
format is an unmet execution precondition, not corrupt data.
"""

import collections
import dataclasses
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.operators.cfg import _common
from audition.quality import registry

CFG_INPUT_LOCATION_INVALID = "CFG_INPUT_LOCATION_INVALID"
CFG_FORMAT_UNSUPPORTED = "CFG_FORMAT_UNSUPPORTED"
_MAX_LISTED = 50


@dataclasses.dataclass
class _ManifestScan:
    """Problems found while scanning the input manifest.

    Attributes:
        malformed_indices: Positions of entries that are not dicts.
        unlocatable_ids: Inputs whose URI is absent or does not exist.
        undeclared_ids: Inputs without a declared format.
        unsupported: Input ids grouped by "format: reason".
        format_counts: Number of inputs per declared format; inputs without
            a format are counted under the empty string.
    """

    malformed_indices: list[int] = dataclasses.field(default_factory=list)
    unlocatable_ids: list[str] = dataclasses.field(default_factory=list)
    undeclared_ids: list[str] = dataclasses.field(default_factory=list)
    unsupported: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    format_counts: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )


class SourceLocationFormatCheck(protocols.Operator):
    """Checks that every input of a run is locatable and has a usable format.

    An input is reported when its manifest entry is malformed, when its URI
    is absent or (for local URIs) does not exist, when it declares no
    format, or when its format is not supported. A format is supported when
    it passes the ``allowed_formats`` whitelist and suits the run mode:

    * ``filter`` mode needs a native reader for the format (MBDF, or a
      converter that provides its own source view).
    * ``format`` mode accepts source formats only, so MBDF is rejected and
      any other format needs an installed converter.
    * Any other mode accepts MBDF and formats with an installed converter.

    The check passes when no input is reported. Otherwise, and when the
    manifest is empty, it reports execution status "error" with error kind
    "configuration" and the reason code ``CFG_INPUT_LOCATION_INVALID`` or
    ``CFG_FORMAT_UNSUPPORTED``. It never warns or fails, because a
    configuration error is not a data defect, and it is always applicable.

    Plan parameters (see `params_spec`):
        allowed_formats: Whitelist of input formats. Empty means no
            whitelist; the format must still be MBDF or have an installed
            converter.
        check_uri_exists: Whether a local URI must exist. URIs with a remote
            scheme are never probed locally.
    """

    operator_id = "CFG-003"
    variant_id = "default"
    version = "0.3.1"
    supported_formats = _common.RUN_SCOPE_FORMATS
    scope = "run"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "allowed_formats": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "check_uri_exists": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Scans the input manifest for unlocatable or unsupported inputs.

        Args:
            ctx: Evaluation context holding the run information.

        Returns:
            A passing report, or an unmet-precondition report that groups
            the affected inputs by problem.

        Raises:
            status.InfrastructureError: If the context has no run
                information.
        """
        run = _common.require_run(ctx, self.operator_id)
        mode = _common.run_config(run).get("mode", "full")
        allowed = list(self.params.get("allowed_formats") or [])
        check_exists = bool(self.params.get("check_uri_exists", True))
        manifest = list(run.input_manifest or [])
        if not manifest:
            return _common.precondition_report(
                self.operator_id,
                [
                    _common.finding(
                        CFG_INPUT_LOCATION_INVALID,
                        "input manifest is empty; no locatable inputs",
                        observed={"dataset_id": run.dataset_id, "count": 0},
                        suggestion="check input root and format declarations",
                    )
                ],
            )

        scan = _scan_manifest(manifest, mode, allowed, check_exists)
        findings = _scan_findings(scan, mode, allowed)
        observed = {
            "count": len(manifest),
            "formats": dict(scan.format_counts),
            "dataset_id": run.dataset_id,
        }
        if findings:
            return _common.precondition_report(
                self.operator_id, findings, observed=observed
            )
        return _common.pass_report(
            f"{len(manifest)} inputs are locatable with supported formats",
            observed=observed,
        )


def _is_remote(uri: str) -> bool:
    """Returns whether the URI has a scheme other than ``file``."""
    return "://" in uri and not uri.startswith("file://")


def _native_reader_formats() -> set[str]:
    """Returns the formats that can be read without conversion.

    MBDF is read natively. Any other native view is supplied by a converter
    plugin that overrides `Converter.open_view`.
    """
    return {"mbdf"} | {
        info.source_format
        for info in registry.discover_converters()
        if info.cls.open_view is not protocols.Converter.open_view
    }


def _scan_manifest(
    manifest: list[Any], mode: str, allowed: list[str], check_exists: bool
) -> _ManifestScan:
    """Classifies the problems of every manifest entry.

    Args:
        manifest: Input manifest of the run.
        mode: Run mode from the run configuration.
        allowed: Format whitelist; empty means no whitelist.
        check_exists: Whether local URIs are probed for existence.

    Returns:
        The problems found, grouped by kind.
    """
    scan = _ManifestScan()
    native_readers = _native_reader_formats() if mode == "filter" else set()
    # Converter discovery is deferred until an input needs it, so a run of
    # MBDF inputs does not depend on the converter registry.
    installed: dict[str, list[str]] | None = None
    for index, entry in enumerate(manifest):
        if not isinstance(entry, dict):
            scan.malformed_indices.append(index)
            continue
        input_id = str(entry.get("input_id") or f"#{index}")
        uri = entry.get("uri")
        source_format = entry.get("format") or ""
        scan.format_counts[source_format] += 1
        if not _is_locatable(uri, check_exists):
            scan.unlocatable_ids.append(input_id)
        if not source_format:
            scan.undeclared_ids.append(input_id)
            continue
        reason = None
        if allowed and source_format not in allowed:
            reason = "not in the allowed format list"
        elif mode == "filter":
            if source_format not in native_readers:
                reason = "no installed native reader"
        elif mode == "format" and source_format == "mbdf":
            reason = "format mode accepts source-format inputs only"
        elif source_format != "mbdf":
            if installed is None:
                installed = _common.installed_converter_formats()
            if source_format not in installed:
                reason = "no installed converter for the source format"
        if reason:
            scan.unsupported.setdefault(
                f"{source_format}: {reason}", []
            ).append(input_id)
    return scan


def _is_locatable(uri: Any, check_exists: bool) -> bool:
    """Returns whether the URI is a non-empty string that can be located.

    Remote URIs always count as locatable. A local URI must exist when
    `check_exists` is set.
    """
    if not isinstance(uri, str) or not uri:
        return False
    if check_exists and not _is_remote(uri):
        return pathlib.Path(uri.removeprefix("file://")).exists()
    return True


def _scan_findings(
    scan: _ManifestScan, mode: str, allowed: list[str]
) -> list[reporting.FailureDescription]:
    """Turns the scan result into findings, one per kind of problem.

    Args:
        scan: Problems found in the manifest.
        mode: Run mode, reported as a threshold of unsupported formats.
        allowed: Format whitelist, reported as a threshold of unsupported
            formats.

    Returns:
        The findings. Each lists at most `_MAX_LISTED` inputs and the total
        number of affected inputs.
    """
    findings = []
    if scan.malformed_indices:
        findings.append(
            _common.finding(
                CFG_INPUT_LOCATION_INVALID,
                f"{len(scan.malformed_indices)} manifest records are malformed",
                observed={
                    "indices": scan.malformed_indices[:_MAX_LISTED],
                    "count": len(scan.malformed_indices),
                },
            )
        )
    if scan.unlocatable_ids:
        findings.append(
            _common.finding(
                CFG_INPUT_LOCATION_INVALID,
                f"{len(scan.unlocatable_ids)} inputs have a missing or "
                "nonexistent uri",
                observed={
                    "input_ids": scan.unlocatable_ids[:_MAX_LISTED],
                    "count": len(scan.unlocatable_ids),
                },
                suggestion="check the input root path and mounts",
            )
        )
    if scan.undeclared_ids:
        findings.append(
            _common.finding(
                CFG_FORMAT_UNSUPPORTED,
                f"{len(scan.undeclared_ids)} inputs have no recognized or "
                "declared format",
                observed={
                    "input_ids": scan.undeclared_ids[:_MAX_LISTED],
                    "count": len(scan.undeclared_ids),
                },
                suggestion=(
                    "declare format explicitly or install a converter that "
                    "recognizes the input"
                ),
            )
        )
    for key, input_ids in sorted(scan.unsupported.items()):
        findings.append(
            _common.finding(
                CFG_FORMAT_UNSUPPORTED,
                f"{len(input_ids)} inputs have an unsupported format ({key})",
                observed={
                    "input_ids": input_ids[:_MAX_LISTED],
                    "count": len(input_ids),
                    "format": key,
                },
                thresholds={
                    "allowed_formats": allowed or None,
                    "mode": mode,
                },
                suggestion=(
                    "install the matching converter or adjust the allowed "
                    "formats/run mode"
                ),
            )
        )
    return findings
