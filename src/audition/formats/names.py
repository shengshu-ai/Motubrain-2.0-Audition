# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Canonical public format and converter identifiers."""

from collections.abc import Mapping
from typing import TypeVar, overload

_Value = TypeVar("_Value")


@overload
def canonical_format(name: str) -> str: ...


@overload
def canonical_format(name: None) -> None: ...


def canonical_format(name: str | None) -> str | None:
    """Returns the public format identifier."""
    if name is not None and name.lower() == "mbdf":
        return "mbdf"
    return name


def canonical_converter(converter_id: str) -> str:
    """Returns the public converter identifier."""
    return converter_id


def canonical_format_keys(mapping: Mapping[str, _Value]) -> dict[str, _Value]:
    """Normalizes format-keyed settings, preferring explicit canonical keys."""
    return {
        canonical_format(key): mapping.get(canonical_format(key), value)
        for key, value in mapping.items()
    }
