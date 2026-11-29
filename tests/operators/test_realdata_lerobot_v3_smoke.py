# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Real-data inspect gates for an optional local LeRobot v3 dataset.

Set ``AUDITION_REALDATA_LEROBOT_V3`` to a v3.0 dataset root to enable. The
smoke test runs a small, deterministic `fmt_lerobot` operator set via
`Runner`. The full `suite=all` / `profile=auto` inspect is marked
`@pytest.mark.slow` and also requires `AUDITION_REALDATA=1`, so default CI
stays fast.
"""

from __future__ import annotations

import os
import pathlib

import pytest

import audition
from audition import reporting
from audition.quality import runner as runner_lib


def _root() -> pathlib.Path | None:
    raw = os.environ.get("AUDITION_REALDATA_LEROBOT_V3", "").strip()
    if not raw:
        return None
    path = pathlib.Path(raw).expanduser()
    return path if path.is_dir() else None


REALDATA_ROOT = _root()

# Source-side LeRobot checks that must execute without infrastructure errors
# on a complete multi-camera v3 dataset. Params mirror suite_all defaults for
# FMT-001 so the smoke path does not depend on auto-profile resolution.
SMOKE_OPS = ["EXT-050", "FMT-001", "FMT-006", "FMT-008", "FMT-010"]
SMOKE_PARAMS = {
    "FMT-001": {"required_sources": ["video", "observation.state", "action"]},
}
INFRA_STATUSES = frozenset({"error", "configuration_error"})
ALLOWED_OVERALL = frozenset(
    {"pass", "fail", "warn", "measurement", "incomplete"}
)

_missing = pytest.mark.skipif(
    REALDATA_ROOT is None,
    reason="set AUDITION_REALDATA_LEROBOT_V3 to a LeRobot v3.0 dataset root",
)

_realdata = pytest.mark.skipif(
    os.environ.get("AUDITION_REALDATA") != "1",
    reason="set AUDITION_REALDATA=1 to run full real-data inspect",
)


def _counts(report: reporting.RunReport) -> dict[str, int]:
    counts = report.summary.get("counts") or {}
    if not isinstance(counts, dict):
        return {}
    return {str(key): int(value) for key, value in counts.items()}


def _planned_operator_ids(report: reporting.RunReport) -> set[str]:
    operators = report.plan_resolved.get("operators") or []
    ids: set[str] = set()
    for item in operators:
        if isinstance(item, dict) and item.get("operator_id"):
            ids.add(str(item["operator_id"]))
    return ids


@_missing
def test_realdata_v3_fmt_lerobot_smoke(tmp_path: pathlib.Path) -> None:
    """Small fmt_lerobot set completes without infrastructure errors."""
    report = runner_lib.Runner(
        ops=SMOKE_OPS,
        params=SMOKE_PARAMS,
        cache_dir=str(tmp_path / "cache"),
        workers=1,
    ).run(str(REALDATA_ROOT), format="lerobot")

    assert report.episodes, "expected at least one episode"
    assert report.report_complete
    counts = _counts(report)
    assert counts.get("error", 0) == 0
    assert counts.get("configuration_error", 0) == 0

    for episode in report.episodes:
        # Source-only ops still convert under mode=full so MBDF exists for
        # chain bookkeeping; require a completed conversion without errors.
        conversion = episode.conversion
        assert conversion is not None
        assert conversion.execution_status == "completed", (
            episode.episode_id,
            conversion.execution_status,
            conversion.error,
        )
        by_id = {op.operator_id: op for op in episode.operators}
        for operator_id in SMOKE_OPS:
            operator = by_id[operator_id]
            assert operator.execution_status not in INFRA_STATUSES, (
                operator_id,
                operator.execution_status,
                operator.summary,
            )
            assert operator.execution_status == "completed", (
                operator_id,
                operator.execution_status,
                operator.summary,
            )


@_missing
@pytest.mark.slow
@_realdata
def test_realdata_v3_full_inspect(tmp_path: pathlib.Path) -> None:
    """Full suite=all / profile=auto inspect without infra failures."""
    report = audition.inspect(
        str(REALDATA_ROOT),
        suite="all",
        profile="auto",
        format="lerobot",
        cache_dir=str(tmp_path / "cache"),
        workers=1,
    )

    assert report.episodes
    assert report.report_complete
    counts = _counts(report)
    assert counts.get("error", 0) == 0
    assert counts.get("configuration_error", 0) == 0
    assert counts.get("planned", 0) > 0

    planned = _planned_operator_ids(report)
    assert planned, "resolved plan must list operators"
    assert {"EXT-050", "FMT-001", "FMT-006", "FMT-008", "FMT-010"} <= planned

    overall = report.summary.get("overall_status")
    assert overall in ALLOWED_OVERALL

    for episode in report.episodes:
        assert episode.conversion is not None
        assert episode.conversion.execution_status == "completed"
        for operator in episode.operators:
            assert operator.execution_status not in INFRA_STATUSES, (
                operator.operator_id,
                operator.execution_status,
                operator.summary,
            )
