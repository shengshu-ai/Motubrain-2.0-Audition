# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""MBDF schema version negotiation.

The schema version bounds what a reader can interpret. An episode that
declares an unsupported version is reported individually with the
``UNSUPPORTED_SCHEMA`` reason code instead of aborting the run.
"""

SUPPORTED_SCHEMA_VERSIONS = ("0.0.1",)


def negotiate_schema(declared: str | None) -> tuple[bool, str | None]:
    """Checks whether a declared schema version can be read.

    Args:
        declared: Schema version declared by the episode, or None when the
            episode declares none.

    Returns:
        A pair ``(supported, reason_code)``. The reason code is None for a
        supported version and ``"UNSUPPORTED_SCHEMA"`` otherwise.
    """
    if declared in SUPPORTED_SCHEMA_VERSIONS:
        return True, None
    return False, "UNSUPPORTED_SCHEMA"
