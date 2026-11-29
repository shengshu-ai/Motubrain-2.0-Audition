# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Fixtures for the FMT-017 and FMT-034 tests.

Helper functions live in `fmtartifact_helpers`.
"""

import pathlib

import pytest

from audition.tools import testing


@pytest.fixture
def ep(tmp_path: pathlib.Path) -> pathlib.Path:
    """Returns the directory of a minimal valid MBDF episode."""
    return testing.make_mbdf_episode(tmp_path / "ep")
