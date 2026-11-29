# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Complete run evidence for isolated sidecar behavior tests."""

from audition import reporting


def verified_run(episode: reporting.EpisodeReport) -> reporting.RunReport:
    """Returns a filter-mode run report that contains one episode."""
    return reporting.RunReport(
        run_id="test-run",
        execution_fingerprint="test-fingerprint",
        config={"mode": "filter"},
        episodes=[episode],
    )
