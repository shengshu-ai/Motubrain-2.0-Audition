# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Text normalization for task annotations."""

import unicodedata

TASK_TEXT_INVALID = "TASK_TEXT_INVALID"


def normalize(value: object) -> str:
    """Returns the stripped, NFC-normalized text, or "" for a non-string."""
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFC", value.strip())
