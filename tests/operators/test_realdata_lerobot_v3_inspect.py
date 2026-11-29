# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""QC operator verification against an optional local LeRobot v3 sample.

Set ``AUDITION_REALDATA_LEROBOT_V3`` to a v3.0 dataset root to enable.

``ops=`` disables profile binding in the public API, so these tests use
suites with ``profile="auto"``.

- Fast path: ``suite=base`` (appendix A) — enabled whenever the env root
  is set.
- Full path: ``suite=all`` — also requires ``AUDITION_REALDATA_FULL=1``.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from audition.quality import api
from audition.suites import suite_all
from audition.suites import suite_base

_ENV = "AUDITION_REALDATA_LEROBOT_V3"
_FULL = "AUDITION_REALDATA_FULL"


def _root() -> pathlib.Path | None:
    raw = os.environ.get(_ENV, "").strip()
    if not raw:
        return None
    path = pathlib.Path(raw).expanduser()
    return path if path.is_dir() else None


pytestmark = pytest.mark.skipif(
    _root() is None,
    reason=f"set {_ENV} to a local LeRobot v3.0 dataset root",
)


@pytest.fixture(scope="module")
def dataset_root() -> pathlib.Path:
    root = _root()
    assert root is not None
    return root


def _assert_no_infra_errors(report) -> None:
    counts = report.summary["counts"]
    assert counts.get("error", 0) == 0
    assert counts.get("configuration_error", 0) == 0
    for episode in report.episodes:
        for op in episode.operators:
            assert op.execution_status not in (
                "error",
                "configuration_error",
            ), (op.operator_id, op.execution_status, op.findings)


def test_realdata_base_suite_ops_run(dataset_root: pathlib.Path) -> None:
    report = api.inspect(
        dataset_root.as_posix(),
        suite="base",
        profile="auto",
        format="lerobot",
    )
    counts = report.summary["counts"]
    assert counts["planned"] >= len(suite_base.load_plan().operators)
    assert report.episodes, "expected episode reports"
    _assert_no_infra_errors(report)
    completed = [
        op
        for ep in report.episodes
        for op in ep.operators
        if op.execution_status == "completed"
    ]
    assert completed, "expected at least one completed operator"
    assert report.summary["overall_status"] in {
        "pass",
        "warn",
        "fail",
        "incomplete",
    }


@pytest.mark.skipif(
    os.environ.get(_FULL, "").strip() not in {"1", "true", "yes"},
    reason=f"set {_FULL}=1 to run the full all-suite inspect",
)
def test_realdata_full_suite_inspect(dataset_root: pathlib.Path) -> None:
    report = api.inspect(
        dataset_root.as_posix(),
        suite="all",
        profile="auto",
        format="lerobot",
    )
    counts = report.summary["counts"]
    assert counts["planned"] >= len(suite_all.load_plan().operators)
    assert counts["executed"] >= 1
    _assert_no_infra_errors(report)
    assert report.summary["overall_status"] in {
        "pass",
        "warn",
        "fail",
        "incomplete",
    }
