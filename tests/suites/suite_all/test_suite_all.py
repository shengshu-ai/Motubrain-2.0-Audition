# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Self-checks of the suite-all package.

Resources load as package resources; catalog and profiles are consistent.
"""

from __future__ import annotations

import audition.suites.suite_all


def test_load_plan_returns_fresh_object():
    a, b = (
        audition.suites.suite_all.load_plan(),
        audition.suites.suite_all.load_plan(),
    )
    a.operators[0].params["x"] = 1
    assert "x" not in b.operators[0].params
