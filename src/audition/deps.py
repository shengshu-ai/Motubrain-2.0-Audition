# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Lazy access to optional runtime dependencies.

A dependency listed under an extra is imported on first use rather than at
import time, so that the package stays importable without it. Calling into a
missing dependency raises `status.DependencyMissingError` carrying the install
hint, which the framework records as an infrastructure error rather than a
statement about the data.
"""

from __future__ import annotations

import importlib
from typing import Any

from audition import status

_INSTALL_HINTS = {
    "torch": "pip install ss-audition[torch]",
}


class _MissingModule:
    """Stands in for a dependency that could not be imported."""

    def __init__(self, name: str, hint: str) -> None:
        self._name = name
        self._hint = hint

    def __getattr__(self, attribute: str) -> Any:
        raise status.DependencyMissingError(
            f"{self._name} is required for this operation but is not "
            f"installed ({self._hint}); attribute {attribute!r} was requested"
        )


class LazyModule:
    """Imports ``name`` on first attribute access.

    Attributes are resolved from the real module once it is importable, so
    call sites keep writing ``torch.Tensor`` without a guard of their own.
    """

    def __init__(self, name: str, hint: str | None = None) -> None:
        self._name = name
        self._hint = hint or _INSTALL_HINTS.get(
            name, f"pip install ss-audition[{name}]"
        )
        self._module: Any = None

    def _load(self) -> Any:
        if self._module is None:
            try:
                self._module = importlib.import_module(self._name)
            except ImportError:
                self._module = _MissingModule(self._name, self._hint)
        return self._module

    def __getattr__(self, attribute: str) -> Any:
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return getattr(self._load(), attribute)

    def available(self) -> bool:
        """Returns whether the dependency can be imported."""
        return not isinstance(self._load(), _MissingModule)


def is_tensor(value: Any) -> bool:
    """Returns whether `value` is a torch tensor.

    Returns False when torch is not installed, so that a check can describe a
    non-tensor payload without requiring the optional dependency.
    """
    if not _torch.available():
        return False
    return isinstance(value, _torch.Tensor)


_torch = LazyModule("torch")
torch = _torch
