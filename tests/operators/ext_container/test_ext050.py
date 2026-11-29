# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for EXT-050 (MCAP container integrity).

The tests call the operator directly. Called that way, insufficient evidence
and execution failures surface as exceptions; converting them into reports is
the job of the operator chain.
"""

import pathlib
import struct
from typing import Any

from mcap import writer as mcap_writer
import pytest

from audition import protocols
from audition import status
from audition.converters.mcap import view as mcap_view
from audition.operators.ext_container import check
from audition.tools import testing


def _view(
    path: pathlib.Path, params: dict[str, Any] | None = None
) -> mcap_view.McapView:
    return mcap_view.McapView(path.as_posix(), "ep", params or {})


def _check(
    params: dict[str, Any] | None = None,
) -> check.McapContainerIntegrityCheck:
    return check.McapContainerIntegrityCheck(params or {})


def _ctx(
    source_view: protocols.EpisodeView | None,
) -> protocols.EvaluationContext:
    return protocols.EvaluationContext(params={}, source_view=source_view)


class TestContract:
    def test_valid_operator(self) -> None:
        testing.assert_valid_operator(check.McapContainerIntegrityCheck)

    def test_no_source_view_is_infrastructure_error(self) -> None:
        # Called directly, an execution failure is raised as an
        # InfrastructureError; only the chain turns it into an error report.
        with pytest.raises(status.InfrastructureError, match="source_view"):
            _check().evaluate(_ctx(None))

    def test_missing_summary_is_review(self, tmp_path: pathlib.Path) -> None:
        # A valid MCAP file without a Statistics record is readable but has
        # no counts, so the evidence is insufficient and a warning-level
        # exception is raised. The writer cannot omit the summary on finish
        # (as of mcap 1.5.0); use_statistics=False builds an equivalent file.
        path = tmp_path / "nosummary.mcap"
        with path.open("wb") as stream:
            writer = mcap_writer.Writer(stream, use_statistics=False)
            writer.start()
            schema_id = writer.register_schema(
                "geometry_msgs/msg/Vector3",
                "ros2msg",
                b"float64 x\nfloat64 y\nfloat64 z\n",
            )
            channel_id = writer.register_channel(
                "/synthetic/vec", "cdr", schema_id
            )
            writer.add_message(
                channel_id,
                log_time=0,
                publish_time=0,
                sequence=0,
                data=struct.pack("<ddd", 0.0, 0.0, 0.0),
            )
            writer.finish()
        with pytest.raises(status.EvidenceInsufficientError, match="summary"):
            _check().evaluate(_ctx(_view(path)))
