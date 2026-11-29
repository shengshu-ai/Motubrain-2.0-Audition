# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-053: completeness of metadata fields.

Applies to MBDF episodes after conversion. Episode metadata should carry the
episode identifier, the device or source identifier, the capture time and
the configuration version, plus units, coordinate frames and calibration
where they apply. A missing required field leads to a failure or a warning.
Coordinate frames are judged as declared; they are not required to be the
camera frame of the first video frame.

The required fields are declared by the plan, because they differ between
datasets and no universal list is built in. A field is written as
``[file:]dotted.path``: ``episode_id`` is looked up in ``meta.json`` and
``quality_manifest.json:source.uri`` in the named JSON file. A value that is
absent, null, an empty string or an empty container counts as missing.

Relation to FLT-001: FLT-001 only decides whether a JSON file exists and
parses. This check inspects the fields inside the file.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_structure import _common
from audition.operators.ext_structure import reasons

DEFAULT_FILE = "meta.json"


class MetadataFieldCompletenessCheck(protocols.Operator):
    """Checks that every required metadata field has a value.

    The verdict is decided as follows:
        fail (``DATA_DEFECT``): A metadata file exists but cannot be parsed.
        warn (``EXT_META_FIELD_MISSING``): A required field is absent or
            empty, or its file does not exist. The check raises a data
            defect, or a warning with ``missing_verdict: warn``. The
            framework reports either as an unverified warning because the
            reason code denotes missing evidence.
        pass: Every required field has a non-empty value.

    Plan parameters (see `params_spec`):
        required_fields: Required fields as ``[file:]dotted.path``; the
            file defaults to ``meta.json``. Mandatory.
        missing_verdict: ``fail`` or ``warn`` for a missing field.
    """

    operator_id = "EXT-053"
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
                "required_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": (
                        "Required fields as [file:]dotted.path; default file "
                        "meta.json"
                    ),
                },
                "missing_verdict": {
                    "type": "string",
                    "enum": ["fail", "warn"],
                    "default": "fail",
                    "description": (
                        "Verdict on missing fields: fail, or warn "
                        "(needs review)"
                    ),
                },
            },
            "required": ["required_fields"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check reads JSON files of the episode."""
        return protocols.AssetRequirements(
            note=(
                "Reads meta.json under the MBDF root and the JSON files named "
                "in params"
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Looks up every required field in its JSON file.

        Args:
            ctx: Evaluation context holding the MBDF view.

        Returns:
            A passing report when every required field has a value.

        Raises:
            status.DataDefectError: If a metadata file is corrupt, or a
                field is missing and ``missing_verdict`` is ``fail``.
            status.EvidenceInsufficientError: If a field is missing and
                ``missing_verdict`` is ``warn``.
        """
        fields = list(self.params.get("required_fields") or [])
        missing_verdict = self.params.get("missing_verdict", "fail")
        documents: dict[str, tuple[Any, str | None]] = {}
        missing = []
        present = []
        for field in fields:
            file_name, dotted_path = _split_field(field)
            if file_name not in documents:
                documents[file_name] = _common.read_mbdf_json(ctx, file_name)
            document, problem = documents[file_name]
            if problem is not None:
                if problem != "missing":
                    raise status.DataDefectError(
                        "existing metadata file cannot be parsed",
                        reason_code=status.DATA_DEFECT,
                        observed={"file": file_name, "problem": problem},
                    )
                missing.append(
                    {
                        "field": field,
                        "file": file_name,
                        "cause": f"file {problem}",
                    }
                )
                continue
            value = _common.lookup(document, dotted_path)
            if _common.is_blank(value):
                missing.append(
                    {
                        "field": field,
                        "file": file_name,
                        "cause": (
                            "absent" if value is _common.MISSING else "empty"
                        ),
                    }
                )
            else:
                present.append(field)
        observed = {"missing": missing, "present": present}
        thresholds = {
            "required_fields": fields,
            "missing_verdict": missing_verdict,
        }
        if missing:
            missing_fields = [entry["field"] for entry in missing]
            error_class = (
                status.EvidenceInsufficientError
                if missing_verdict == "warn"
                else status.DataDefectError
            )
            raise error_class(
                f"{len(missing)} required metadata fields missing: "
                f"{missing_fields}",
                reason_code=reasons.EXT_META_FIELD_MISSING,
                observed=observed,
                thresholds=thresholds,
                suggestion=(
                    "Add the episode ID, source, capture time, config "
                    "version, etc. to the conversion/capture metadata"
                ),
            )
        return _common.passed(
            f"all {len(fields)} required metadata fields present",
            observed=observed,
            thresholds=thresholds,
        )


def _split_field(field: str) -> tuple[str, str]:
    """Splits a ``[file:]dotted.path`` field into file name and path.

    The file name defaults to `DEFAULT_FILE` when it is omitted or empty.
    """
    if ":" in field:
        file_name, dotted_path = field.split(":", 1)
        return file_name or DEFAULT_FILE, dotted_path
    return DEFAULT_FILE, field
