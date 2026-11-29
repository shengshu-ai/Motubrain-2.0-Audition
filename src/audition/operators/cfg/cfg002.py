# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CFG-002: configuration references and object types.

Verifies the run configuration (``mode``, ``strict``, ``converters``,
``convert_params``) and the object references the plan declares explicitly.
A dotted reference must resolve to an importable object, and that object
must have the expected type when one is given.
"""

import importlib
from typing import Any

from audition import protocols
from audition import reporting
from audition.operators.cfg import _common

CFG_PARAM_VALUE_INVALID = "CFG_PARAM_VALUE_INVALID"
CFG_REFERENCE_INVALID = "CFG_REFERENCE_INVALID"
CFG_OBJECT_TYPE_MISMATCH = "CFG_OBJECT_TYPE_MISMATCH"
_MODES = ("full", "format", "filter")


class ConfigReferenceTypeCheck(protocols.Operator):
    """Checks that configuration references resolve to the expected types.

    The following parts of the run configuration are verified:

    * ``mode`` is one of ``full``, ``format`` and ``filter``.
    * ``strict`` is a boolean.
    * ``converters`` maps a source format to the id of an installed
      converter whose source format is that format.
    * ``convert_params`` maps a format that has an installed or declared
      converter to an object of parameters.

    Each entry of the plan parameter ``object_refs`` must name an importable
    object, written as ``pkg.mod:attr`` or ``pkg.mod.attr``. When the entry
    has an ``expected_type``, the object must be an instance or a subclass
    of that type.

    The check passes when nothing is wrong. Otherwise it reports execution
    status "error" with error kind "configuration" and one of the reason
    codes ``CFG_PARAM_VALUE_INVALID``, ``CFG_REFERENCE_INVALID`` and
    ``CFG_OBJECT_TYPE_MISMATCH``. It never warns or fails, because a
    configuration error is not a data defect, and it is always applicable.

    Plan parameters (see `params_spec`):
        object_refs: List of ``{"ref": "pkg.mod:attr", "expected_type":
            "pkg.mod:Class"}`` entries; ``expected_type`` is optional.
    """

    operator_id = "CFG-002"
    variant_id = "default"
    version = "0.4.0"
    supported_formats = _common.RUN_SCOPE_FORMATS
    scope = "run"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "object_refs": {
                    "type": "array",
                    "items": {"type": "object"},
                    "default": [],
                },
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Validates the run configuration and the declared references.

        Args:
            ctx: Evaluation context holding the run information.

        Returns:
            A passing report, or an unmet-precondition report that lists
            every invalid reference and type mismatch.

        Raises:
            status.InfrastructureError: If the context has no run
                information.
        """
        run = _common.require_run(ctx, self.operator_id)
        config = _common.run_config(run)
        mode = config.get("mode", "full")
        strict = config.get("strict", True)
        converters = config.get("converters") or {}
        convert_params = config.get("convert_params") or {}

        converters_type_findings = _converters_type_findings(converters)
        if converters_type_findings:
            converters = {}
        params_type_findings = _convert_params_type_findings(convert_params)
        if params_type_findings:
            convert_params = {}
        # The registry is queried only when a mapping needs it, so a run
        # that declares neither mapping does not depend on converter
        # discovery.
        installed = (
            _common.installed_converter_formats()
            if converters or convert_params
            else {}
        )
        findings = [
            *_mode_findings(mode),
            *_strict_findings(strict),
            *converters_type_findings,
            *_converter_findings(converters, installed),
            *params_type_findings,
            *_convert_params_findings(convert_params, converters, installed),
        ]

        resolved_refs = []
        for index, entry in enumerate(self.params.get("object_refs") or []):
            problem = _object_ref_finding(index, entry)
            if problem is None:
                resolved_refs.append(entry["ref"])
            else:
                findings.append(problem)

        observed = {
            "mode": mode,
            "strict": strict,
            "converters": converters,
            "convert_params_formats": sorted(map(str, convert_params)),
            "resolved_refs": resolved_refs,
        }
        if findings:
            return _common.precondition_report(
                self.operator_id, findings, observed=observed
            )
        return _common.pass_report(
            "Run mode and strict flag verified. "
            f"Checked {len(converters)} converter mappings, "
            f"{len(convert_params)} parameter blocks and "
            f"{len(resolved_refs)} object references.",
            observed=observed,
            details={
                "coverage": {
                    "run_settings": "checked",
                    "converter_configuration": (
                        "checked"
                        if converters or convert_params
                        else "not_declared"
                    ),
                    "object_references": "checked"
                    if resolved_refs
                    else "not_declared",
                }
            },
        )


def _resolve(ref: str) -> Any:
    """Resolves a dotted reference to the object it names.

    Args:
        ref: Reference written as ``pkg.mod:attr`` or ``pkg.mod.attr``. The
            attribute part may itself be dotted when a colon is used.

    Returns:
        The referenced object.

    Raises:
        LookupError: If the reference is malformed, the module cannot be
            imported or the attribute does not exist. Callers turn the
            error into a finding.
    """
    if ":" in ref:
        module_name, _, attribute_path = ref.partition(":")
    else:
        module_name, _, attribute_path = ref.rpartition(".")
    if not module_name or not attribute_path:
        raise LookupError(f"invalid reference format: {ref!r}")
    try:
        target = importlib.import_module(module_name)
    except Exception as exc:
        raise LookupError(f"cannot import module {module_name}: {exc}") from exc
    for part in attribute_path.split("."):
        if not hasattr(target, part):
            raise LookupError(f"{attribute_path} not found in {module_name}")
        target = getattr(target, part)
    return target


def _mode_findings(mode: Any) -> list[reporting.FailureDescription]:
    """Returns a finding when the run mode is not a known mode."""
    if mode in _MODES:
        return []
    return [
        _common.finding(
            CFG_PARAM_VALUE_INVALID,
            f"invalid run mode mode={mode!r}",
            observed={"param": "mode", "value": mode},
            thresholds={"mode": {"operator": "in", "value": list(_MODES)}},
        )
    ]


def _strict_findings(strict: Any) -> list[reporting.FailureDescription]:
    """Returns a finding when ``strict`` is not a boolean."""
    if isinstance(strict, bool):
        return []
    return [
        _common.finding(
            CFG_OBJECT_TYPE_MISMATCH,
            f"strict must be a bool, got {type(strict).__name__}",
            observed={"param": "strict", "type": type(strict).__name__},
        )
    ]


def _converters_type_findings(
    converters: Any,
) -> list[reporting.FailureDescription]:
    """Returns a finding when ``converters`` is not a mapping."""
    if isinstance(converters, dict):
        return []
    type_name = type(converters).__name__
    return [
        _common.finding(
            CFG_OBJECT_TYPE_MISMATCH,
            f"converters must be a {{format: converter_id}} mapping, "
            f"got {type_name}",
            observed={"param": "converters", "type": type_name},
        )
    ]


def _convert_params_type_findings(
    convert_params: Any,
) -> list[reporting.FailureDescription]:
    """Returns a finding when ``convert_params`` is not a mapping."""
    if isinstance(convert_params, dict):
        return []
    type_name = type(convert_params).__name__
    return [
        _common.finding(
            CFG_OBJECT_TYPE_MISMATCH,
            f"convert_params must be a {{format: params}} mapping, "
            f"got {type_name}",
            observed={"param": "convert_params", "type": type_name},
        )
    ]


def _converter_findings(
    converters: dict[Any, Any], installed: dict[str, list[str]]
) -> list[reporting.FailureDescription]:
    """Checks every declared converter against the installed converters.

    Args:
        converters: Mapping of source format to converter id from the run
            configuration.
        installed: Installed converter ids grouped by source format.

    Returns:
        One finding per entry whose converter id is not a non-empty string,
        is not installed, or belongs to a different source format.
    """
    format_by_id = {
        converter_id: source_format
        for source_format, converter_ids in installed.items()
        for converter_id in converter_ids
    }
    findings = []
    for source_format, converter_id in sorted(
        converters.items(), key=lambda item: str(item[0])
    ):
        if not isinstance(converter_id, str) or not converter_id:
            findings.append(
                _common.finding(
                    CFG_OBJECT_TYPE_MISMATCH,
                    f"converter reference for format {source_format} must be "
                    "a non-empty string",
                    observed={
                        "format": source_format,
                        "converter_id": converter_id,
                    },
                )
            )
        elif converter_id not in format_by_id:
            findings.append(
                _common.finding(
                    CFG_REFERENCE_INVALID,
                    f"converter {converter_id} referenced by format "
                    f"{source_format} is not installed",
                    observed={
                        "format": source_format,
                        "converter_id": converter_id,
                        "installed": sorted(format_by_id),
                    },
                    suggestion=(
                        "install the plugin that provides this converter or "
                        "fix the converter reference"
                    ),
                )
            )
        elif format_by_id[converter_id] != source_format:
            actual_format = format_by_id[converter_id]
            findings.append(
                _common.finding(
                    CFG_REFERENCE_INVALID,
                    f"converter {converter_id} has source format "
                    f"{actual_format}, not the declared format {source_format}",
                    observed={
                        "format": source_format,
                        "converter_id": converter_id,
                        "converter_source_format": actual_format,
                    },
                )
            )
    return findings


def _convert_params_findings(
    convert_params: dict[Any, Any],
    converters: dict[Any, Any],
    installed: dict[str, list[str]],
) -> list[reporting.FailureDescription]:
    """Checks every entry of the conversion parameter mapping.

    Args:
        convert_params: Mapping of format to conversion parameters from the
            run configuration.
        converters: Validated converter mapping from the run configuration.
        installed: Installed converter ids grouped by source format.

    Returns:
        One finding per entry whose parameters are not an object, and one
        per entry whose format has no installed or declared converter.
    """
    known_formats = set(installed) | set(converters)
    findings = []
    for source_format, params in sorted(
        convert_params.items(), key=lambda item: str(item[0])
    ):
        if not isinstance(params, dict):
            findings.append(
                _common.finding(
                    CFG_OBJECT_TYPE_MISMATCH,
                    f"convert_params[{source_format}] must be an object",
                    observed={
                        "format": source_format,
                        "type": type(params).__name__,
                    },
                )
            )
        if source_format not in known_formats:
            findings.append(
                _common.finding(
                    CFG_REFERENCE_INVALID,
                    f"format {source_format} in convert_params has "
                    "no installed or declared converter",
                    observed={
                        "format": source_format,
                        "known_formats": sorted(known_formats),
                    },
                )
            )
    return findings


def _object_ref_finding(
    index: int, entry: Any
) -> reporting.FailureDescription | None:
    """Checks one entry of the ``object_refs`` parameter.

    Args:
        index: Position of the entry in the list.
        entry: The entry; a valid one is a dict with a ``ref`` string and an
            optional ``expected_type`` string.

    Returns:
        The finding for the entry, or None when the reference resolves and
        matches the expected type.
    """
    ref = entry.get("ref") if isinstance(entry, dict) else None
    if not isinstance(ref, str) or not ref:
        return _common.finding(
            CFG_REFERENCE_INVALID,
            f"object_refs[{index}] is missing ref",
            observed={"index": index, "entry": entry},
        )
    try:
        target = _resolve(ref)
    except LookupError as exc:
        return _common.finding(
            CFG_REFERENCE_INVALID,
            f"cannot resolve config reference {ref}: {exc}",
            observed={"ref": ref},
        )
    expected = entry.get("expected_type")
    if not expected:
        return None
    try:
        expected_type = _resolve(expected)
    except LookupError as exc:
        return _common.finding(
            CFG_REFERENCE_INVALID,
            f"cannot resolve expected type {expected}: {exc}",
            observed={"ref": ref, "expected_type": expected},
        )
    matches = isinstance(expected_type, type) and (
        isinstance(target, expected_type)
        or (isinstance(target, type) and issubclass(target, expected_type))
    )
    if matches:
        return None
    return _common.finding(
        CFG_OBJECT_TYPE_MISMATCH,
        f"config reference {ref} has type {type(target).__name__}, "
        f"not {expected}",
        observed={
            "ref": ref,
            "actual_type": type(target).__name__,
            "expected_type": expected,
        },
    )
