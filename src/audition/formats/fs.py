# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Thin URI layer for episode locations.

Only local paths are supported: plain paths and ``file://`` URIs. Any other
scheme is rejected explicitly instead of being guessed at.
"""

import pathlib

from audition import status


class UnsupportedSchemeError(status.InfrastructureError):
    """Raised when a URI uses a scheme that this version cannot read."""


def assert_local(uri: str) -> pathlib.Path:
    """Converts a local URI to a path.

    Args:
        uri: Plain filesystem path or ``file://`` URI.

    Returns:
        The path the URI points to.

    Raises:
        UnsupportedSchemeError: If the URI uses any scheme other than
            ``file://``.
    """
    if uri.startswith("file://"):
        return pathlib.Path(uri[len("file://") :])
    if "://" in uri:
        raise UnsupportedSchemeError(
            f"remote URI is unsupported (local paths only): {uri}"
        )
    return pathlib.Path(uri)
