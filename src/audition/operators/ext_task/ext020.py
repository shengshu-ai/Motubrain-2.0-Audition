# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-020: task text adaptation contract.

Checks that the raw task field and the mapped task fields are stored
separately and that the mapped task text carries no status labels, times or
other metadata. The text is never rewritten.
FMT-025 and TASK-001 check text validity.
"""

import re
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_task import common
from audition.operators.ext_task import reasons

DEFAULT_METADATA_PATTERNS = {
    "date": r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}",
    "clock_time": r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)",
    "epoch_timestamp": r"(?<!\d)\d{10,19}(?!\d)",
    "status_label": (
        r"(?i)[\[(\u3010]\s*(?:success(?:ful)?|succeeded|failure|failed|fail|"
        r"ok|done|unknown|abort(?:ed)?|timeout|"
        r"\u6210\u529f|\u5931\u8d25|\u672a\u77e5|"
        r"\u4e2d\u65ad|\u8d85\u65f6)\s*[\])\u3011]"
    ),
    "key_value": (
        r"(?i)\b(?:status|outcome|episode(?:_id)?|ep_id|task_id|timestamp|"
        r"label|result|operator|version|frame|duration)\s*[:=]"
    ),
    "markup_tag": r"</?[A-Za-z_][^<>]{0,40}>",
}

# Number of offending records listed in a report.
_MAX_LISTED_RECORDS = 20
# Number of characters of an offending text quoted in a report.
_MAX_QUOTED_CHARS = 200

# A record location such as "task_messages[0]" and the record itself.
_Record = tuple[str, dict[str, Any]]


class TaskTextContractCheck(protocols.Operator):
    """Checks that task text is kept apart from raw fields and metadata.

    Task records are the `task_messages` of the instructions file, plus its
    `sub_instructions` when enabled. When that file is absent or has no
    `task_messages` list, the episode metadata is the only record.

    Verdict:
        not applicable: No record has task text and none has the raw field.
        fail: A task message lacks a required mapped field, or the raw field
            is required and a task message lacks it. Both reason codes
            denote missing evidence, which the framework reports as an
            unverified warning.
        warn: A task text matches a metadata pattern. Such text cannot be
            split reliably, so the records are listed for review. Also when
            the instructions file exists but cannot be parsed.
        pass: Otherwise. A raw field that is absent but not required is
            mentioned in the summary.

    Plan parameters (see `params_spec`):
        instructions_file: JSON file holding the task records.
        text_field: Key of the mapped task text in a record.
        raw_field: Key of the raw task field in a record.
        require_raw_field: Whether every task message must keep the raw
            field.
        required_mapped_fields: Keys every task message must fill.
        metadata_patterns: Regular expressions, by name, that reveal
            metadata in a task text.
        check_sub_instructions: Whether sub-instructions are scanned for
            metadata as well.
    """

    operator_id = "EXT-020"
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
                "instructions_file": {
                    "type": "string",
                    "default": "instructions.json",
                },
                "task_key": {"type": "string", "default": "task_messages"},
                "subtask_key": {
                    "type": "string",
                    "default": "sub_instructions",
                },
                "text_field": {"type": "string", "default": "instruction"},
                "raw_field": {"type": "string", "default": "raw_task"},
                "require_raw_field": {"type": "boolean", "default": False},
                "required_mapped_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "metadata_patterns": {
                    "type": "object",
                    "default": dict(DEFAULT_METADATA_PATTERNS),
                },
                "check_sub_instructions": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that no asset is mandatory for this check."""
        return protocols.AssetRequirements(
            note=(
                "instructions.json is optional; falls back to the task field "
                "of meta.json"
            )
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the task records of an episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or a not-applicable report when no record
            carries task text or the raw field.

        Raises:
            status.DataDefectError: If a required mapped field or the
                required raw field is missing.
            status.EvidenceInsufficientError: If the context has no view,
                the instructions file cannot be parsed or a task text seems
                to contain metadata.
        """
        params = self.params
        view = common.require_view(ctx)
        text_field = params.get("text_field", "instruction")
        raw_field = params.get("raw_field", "raw_task")
        required = list(params.get("required_mapped_fields") or [])
        patterns = {
            name: re.compile(pattern)
            for name, pattern in (
                params.get("metadata_patterns") or DEFAULT_METADATA_PATTERNS
            ).items()
        }

        source, records = _collect_records(
            view,
            params.get("instructions_file", "instructions.json"),
            params.get("check_sub_instructions", True),
            params.get("task_key", "task_messages"),
            params.get("subtask_key", "sub_instructions"),
        )
        texts = [
            (location, record)
            for location, record in records
            if isinstance(record.get(text_field), str)
            and record.get(text_field).strip()
        ]
        if not texts and not any(raw_field in record for _, record in records):
            return common.not_applicable(
                f"{source} has no task text field {text_field}; not applicable",
                details={"source": source},
            )

        task_records = [
            (location, record)
            for location, record in records
            if not location.startswith(
                f"{params.get('subtask_key', 'sub_instructions')}["
            )
        ]
        missing_mapped = _missing_mapped_fields(task_records, required)
        if missing_mapped:
            raise status.DataDefectError(
                f"declared mapped field missing: {missing_mapped[0]}",
                reason_code=reasons.EXT_TASK_TEXT_MAPPED_FIELD_MISSING,
                observed={
                    "source": source,
                    "records": missing_mapped[:_MAX_LISTED_RECORDS],
                },
                thresholds={"required_mapped_fields": required},
                impact={
                    "affected_records": len(missing_mapped),
                    "ratio": len(missing_mapped) / max(len(task_records), 1),
                },
                suggestion=(
                    "Have the adapter fill in mapped fields; keep raw fields "
                    "separately"
                ),
            )

        raw_missing = [
            location
            for location, record in task_records
            if record.get(raw_field) in (None, "")
        ]
        if params.get("require_raw_field", False) and raw_missing:
            raise status.DataDefectError(
                f"declaration requires the raw task field {raw_field}, "
                f"but {len(raw_missing)} records lack it",
                reason_code=reasons.EXT_TASK_TEXT_RAW_FIELD_MISSING,
                observed={
                    "source": source,
                    "records": raw_missing[:_MAX_LISTED_RECORDS],
                },
                impact={
                    "affected_records": len(raw_missing),
                    "ratio": len(raw_missing) / max(len(task_records), 1),
                },
                suggestion=(
                    "The adapter should keep the source task field verbatim "
                    "in the raw field and store the mapped result separately"
                ),
            )

        mixed = _records_with_metadata(texts, text_field, raw_field, patterns)
        observed = {
            "source": source,
            "n_records": len(records),
            "n_text_records": len(texts),
            "n_raw_field_present": len(task_records) - len(raw_missing),
        }
        if mixed:
            raise status.EvidenceInsufficientError(
                f"{len(mixed)} task texts appear to contain status "
                "labels/times/metadata that cannot be split reliably; needs "
                "review",
                reason_code=reasons.EXT_TASK_TEXT_METADATA_MIXED,
                observed={**observed, "records": mixed[:_MAX_LISTED_RECORDS]},
                thresholds={"metadata_patterns": sorted(patterns)},
                impact={
                    "affected_records": len(mixed),
                    "ratio": len(mixed) / max(len(texts), 1),
                },
                suggestion=(
                    "Check the source task field template and move metadata "
                    "into separate fields; do not rewrite task text "
                    "automatically"
                ),
            )
        return common.passed(
            "no metadata found mixed into task text"
            + (
                ""
                if not raw_missing
                else (
                    f" (raw field {raw_field} not saved separately; not "
                    "required)"
                )
            ),
            observed=observed,
            details={
                "raw_field": raw_field,
                "raw_field_missing_records": raw_missing[:_MAX_LISTED_RECORDS],
                "patterns": sorted(patterns),
            },
        )


def _collect_records(
    view: protocols.EpisodeView,
    instructions_file: str,
    check_sub_instructions: bool,
    task_key: str,
    subtask_key: str,
) -> tuple[str, list[_Record]]:
    """Collects the task records of an episode.

    Args:
        view: Episode view.
        instructions_file: Name of the optional instructions file.
        check_sub_instructions: Whether to include sub-instructions.
        task_key: Key of the task records.
        subtask_key: Key of the sub-instruction records.

    Returns:
        A pair of the source label and the records with their locations.
        The source is the instructions file when it holds a `task_messages`
        list, otherwise the episode metadata as a single record.
    """
    instructions = common.try_load_json(view, instructions_file)
    if not isinstance(instructions, dict) or not isinstance(
        instructions.get(task_key), list
    ):
        return "meta.json", [("meta", common.load_meta(view))]
    records: list[_Record] = []
    for index, message in enumerate(instructions[task_key]):
        if isinstance(message, dict):
            records.append((f"{task_key}[{index}]", message))
    if check_sub_instructions and isinstance(
        instructions.get(subtask_key), list
    ):
        for index, segment in enumerate(instructions[subtask_key]):
            if isinstance(segment, dict):
                records.append((f"{subtask_key}[{index}]", segment))
    return instructions_file, records


def _missing_mapped_fields(
    task_records: list[_Record], required: list[str]
) -> list[dict[str, Any]]:
    """Lists the task records that leave a required mapped field empty."""
    found = []
    for location, record in task_records:
        missing = [
            field
            for field in required
            if record.get(field) in (None, "", [], {})
        ]
        if missing:
            found.append({"record": location, "missing": missing})
    return found


def _records_with_metadata(
    texts: list[_Record],
    text_field: str,
    raw_field: str,
    patterns: dict[str, re.Pattern[str]],
) -> list[dict[str, Any]]:
    """Lists the records whose task text matches a metadata pattern.

    Args:
        texts: Records that carry a non-empty task text.
        text_field: Key of the task text in a record.
        raw_field: Key of the raw task field in a record.
        patterns: Compiled metadata patterns by name.

    Returns:
        One entry per offending record with the quoted text, the names of
        the matching patterns and whether the raw field equals the text.
    """
    found = []
    for location, record in texts:
        text = record[text_field]
        hits = sorted(
            name for name, pattern in patterns.items() if pattern.search(text)
        )
        if hits:
            raw = record.get(raw_field)
            found.append(
                {
                    "record": location,
                    "text": text[:_MAX_QUOTED_CHARS],
                    "patterns": hits,
                    "raw_equals_mapped": isinstance(raw, str) and raw == text,
                }
            )
    return found
