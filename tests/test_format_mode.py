# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for mode="format".

It runs only source-format checks, conversion and the conversion audit; the
filter stage runs later, possibly several times, on the outputs.
"""

from __future__ import annotations

import pytest

import audition
from audition.status import PlanResolutionError
from audition.tools.testing import make_mbdf_root


def _st(r):
    return (
        (r.verdict or r.execution_status)
        if r.execution_status == "completed"
        else r.execution_status
    )


def _all(rep):
    return (
        list(rep.preflight)
        + [r for e in rep.episodes for r in e.operators]
        + list(rep.dataset_checks)
    )


def test_format_mode_rejects_mbdf(tmp_path):
    root = make_mbdf_root(tmp_path / "data", n_episodes=1)
    with pytest.raises(PlanResolutionError, match="format mode"):
        audition.inspect(str(root), suite="all", mode="format")
    with pytest.raises(PlanResolutionError, match="format mode"):
        audition.inspect(str(root), suite="all", mode="format", format="mbdf")
