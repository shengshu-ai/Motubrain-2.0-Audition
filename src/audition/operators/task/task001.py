# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""TASK-001: validity of the task text.

Checks that every task instruction is usable text: after NFC normalization
and stripping it has an accepted length, is not a placeholder, contains no
replacement character or unfilled template slot, and has at least one letter
or digit.

By default the instruction is read from the `instruction` key of
`meta.json`. Episodes whose metadata carries no instruction can point the
check at another JSON file and key, for example a list of sub-instruction
segments in `instructions.json`; the text of each dict item is then taken
from `text_field`.
"""

import re
from typing import Any
import unicodedata

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.task import common

DEFAULT_PLACEHOLDERS = (
    "unknown",
    "test",
    "null",
    "none",
    "n/a",
    "na",
    "todo",
    "-",
)

# An unfilled template slot such as "{task_name}".
_TEMPLATE_SLOT = re.compile(r"\{[A-Za-z_][A-Za-z0-9_.]*\}")
_REPLACEMENT_CHARACTER = "\ufffd"
# Number of invalid messages listed in a report.
_MAX_LISTED_EXAMPLES = 20
# Number of characters of an invalid text quoted in a report.
_MAX_QUOTED_CHARS = 80


class TaskTextValidityCheck(protocols.Operator):
    """Checks that the task instructions of an episode are usable text.

    The configured key may hold one string, one dict, or a list of strings
    and dicts. The text of a dict is read from `text_field`.

    Verdict:
        fail: The instruction file is absent or unreadable, is not a JSON
            object, lacks the configured key, holds no message, or at least
            one message is not valid text. An absent file is reported with
            `MISSING_REQUIRED_ASSET`, which the framework turns into an
            unverified warning.
        pass: Every message is valid text.

    Plan parameters (see `params_spec`):
        json_file: JSON file that holds the instructions.
        json_key: Key of the instructions in that file.
        text_field: Key of the text inside a dict message.
        min_length: Smallest accepted text length in characters.
        max_length: Largest accepted text length in characters.
        placeholders: Texts that are rejected, compared case-insensitively.
    """

    operator_id = "TASK-001"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "json_file": {"type": "string", "default": "meta.json"},
                "json_key": {"type": "string", "default": "instruction"},
                "text_field": {"type": "string", "default": "instruction"},
                "min_length": {"type": "integer", "minimum": 1, "default": 1},
                "max_length": {"type": "integer", "minimum": 1, "default": 500},
                "placeholders": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": list(DEFAULT_PLACEHOLDERS),
                },
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Validates every task instruction of an episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report when every message is valid text.

        Raises:
            ValueError: If the configured length bounds are inconsistent.
            status.DataDefectError: If the instruction file is absent or
                malformed, or a message is not valid text.
        """
        params = self.params
        json_file = params.get("json_file", "meta.json")
        json_key = params.get("json_key", "instruction")
        text_field = params.get("text_field") or "instruction"
        min_length = int(params.get("min_length", 1))
        max_length = int(params.get("max_length", 500))
        raw_placeholders = params.get("placeholders", DEFAULT_PLACEHOLDERS)

        if not (0 < min_length <= max_length):
            raise ValueError(
                f"invalid text length bounds: [{min_length}, {max_length}]"
            )

        placeholders = {
            common.normalize(placeholder).casefold()
            for placeholder in raw_placeholders
        }

        data = _load_instruction_file(ctx, json_file)
        if not isinstance(data, dict):
            raise status.DataDefectError(
                f"instruction file {json_file} must be a JSON object",
                reason_code=common.TASK_TEXT_INVALID,
                observed={"type": type(data).__name__},
                impact={"affected_items": 1, "ratio": 1.0},
                suggestion="fix the instruction file to be a valid JSON object",
            )
        if json_key not in data:
            raise status.DataDefectError(
                f"instruction file {json_file} lacks the configured key "
                f"{json_key}",
                reason_code=common.TASK_TEXT_INVALID,
                observed={"missing_key": json_key},
                impact={"affected_items": 1, "ratio": 1.0},
                suggestion=(
                    "configure the correct instruction key "
                    f"(current: {json_key})"
                ),
            )

        messages, paths = _messages_with_paths(
            data[json_key], json_key, text_field
        )
        if not messages:
            raise status.DataDefectError(
                "task instruction message list is empty",
                reason_code=common.TASK_TEXT_INVALID,
                observed={"n_messages": 0},
                impact={"affected_items": 1, "ratio": 1.0},
                suggestion="provide non-empty task instruction messages",
            )

        invalid = []
        for index, message in enumerate(messages):
            if isinstance(message, dict):
                raw = message.get(text_field)
            else:
                raw = message if isinstance(message, str) else None
            text = common.normalize(raw)
            if isinstance(raw, str) and _is_valid_text(
                text, min_length, max_length, placeholders
            ):
                continue
            invalid.append(
                {
                    "index": index,
                    "path": paths[index],
                    "length": len(text),
                    "sample": text[:_MAX_QUOTED_CHARS],
                    "version": message.get("version")
                    if isinstance(message, dict)
                    else None,
                }
            )

        if invalid:
            raise status.DataDefectError(
                f"invalid task text: {len(invalid)} invalid instructions",
                reason_code=common.TASK_TEXT_INVALID,
                observed={
                    "bad_examples": invalid[:_MAX_LISTED_EXAMPLES],
                    "n_bad": len(invalid),
                    "n_messages": len(messages),
                    "length_range": [min_length, max_length],
                },
                thresholds={
                    "min_length": min_length,
                    "max_length": max_length,
                    "placeholders": sorted(placeholders),
                },
                impact={
                    "affected_messages": len(invalid),
                    "total_messages": len(messages),
                    "ratio": len(invalid) / len(messages),
                },
                suggestion=(
                    "edit the instruction text to meet the length limits "
                    "without placeholders"
                ),
            )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="task text validity check passed",
            observed={"n_messages": len(messages), "n_bad": 0},
            details={
                "bad_examples": [],
                "n_bad": 0,
                "n_messages": len(messages),
                "length_range": [min_length, max_length],
                "source": {
                    "json_file": json_file,
                    "json_key": json_key,
                    "text_field": text_field,
                },
            },
        )


def _load_instruction_file(
    ctx: protocols.EvaluationContext, json_file: str
) -> Any:
    """Loads the JSON document that holds the instructions.

    Args:
        ctx: Evaluation context.
        json_file: Name of the JSON file; `meta.json` is served from the
            metadata the view has already loaded.

    Returns:
        The parsed document, or an empty dict when the context has no view.

    Raises:
        status.DataDefectError: If the file is absent or cannot be read.
            The reason code is `MISSING_REQUIRED_ASSET`.
    """
    if ctx.view is None:
        return {}
    try:
        if json_file == "meta.json":
            return ctx.view.meta
        return ctx.view.load_json(json_file)
    except Exception as exc:
        raise status.DataDefectError(
            "required instruction file missing or unreadable: "
            f"{json_file} ({exc})",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"missing_file": json_file},
            impact={"affected_items": 1, "ratio": 1.0},
            suggestion="ensure the MBDF contains the configured instruction "
            "JSON asset",
        ) from exc


def _messages_with_paths(
    value: Any, json_key: str, text_field: str
) -> tuple[list[Any], list[str]]:
    """Normalizes the instruction value into a list of messages.

    Args:
        value: Value stored under the instruction key: one string, one dict
            or a list whose items are strings or dicts.
        json_key: Key the value is stored under.
        text_field: Key of the text inside a dict message.

    Returns:
        A pair of the messages and, for each message, the JSON path of its
        text for use in reports. Both are empty for any other value type.
    """
    if isinstance(value, str):
        return [value], [json_key]
    if isinstance(value, list):
        paths = [
            f"{json_key}[{index}]"
            + (f".{text_field}" if isinstance(message, dict) else "")
            for index, message in enumerate(value)
        ]
        return value, paths
    if isinstance(value, dict):
        return [value], [f"{json_key}.{text_field}"]
    return [], []


def _is_valid_text(
    text: str, min_length: int, max_length: int, placeholders: set[str]
) -> bool:
    """Returns whether a normalized instruction is usable task text.

    Args:
        text: Stripped, NFC-normalized instruction.
        min_length: Smallest accepted length in characters.
        max_length: Largest accepted length in characters.
        placeholders: Case-folded texts that are rejected.

    Returns:
        True when the length is accepted, the text is not a placeholder, it
        contains neither a replacement character nor an unfilled template
        slot, and it has at least one letter or digit.
    """
    return (
        min_length <= len(text) <= max_length
        and text.casefold() not in placeholders
        and _REPLACEMENT_CHARACTER not in text
        and _TEMPLATE_SLOT.search(text) is None
        and any(unicodedata.category(char)[0] in "LN" for char in text)
    )
