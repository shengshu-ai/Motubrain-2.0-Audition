# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test fixtures for the source structure checks.

Provides a fake MCAP source view, evaluation context builders and a writer
for small synthetic MCAP files.
"""

from collections.abc import Iterator
import pathlib
import struct
import types
from typing import Any

from mcap import writer as mcap_writer

from audition import protocols
from audition import status


class FakeMcapView:
    """Duck-typed MCAP source view backed by in-memory tables.

    Exposes `channel_table`, `effective_params` and `read_topic`. When no
    topic roles are given, reading `effective_params` fails the way an
    unrecognised layout does.
    """

    format = "mcap"

    def __init__(
        self,
        table: dict[str, dict],
        topics: dict[str, Any] | None = None,
        messages: dict[str, list[dict]] | None = None,
        uri: str = "fake.mcap",
    ):
        self._table = table
        self._topics = topics
        self._messages = messages or {}
        self.uri = uri
        self.episode_id = "fake"

    @property
    def channel_table(self) -> dict[str, dict]:
        return self._table

    @property
    def effective_params(self) -> dict[str, Any]:
        if self._topics is None:
            raise status.InfrastructureError("unrecognized mcap layout")
        return {"topics": self._topics}

    def read_topic(
        self,
        topic: str,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> Iterator[types.SimpleNamespace]:
        for position, fields in enumerate(self._messages.get(topic, [])):
            yield types.SimpleNamespace(
                topic=topic,
                log_time_ns=position,
                message=types.SimpleNamespace(**fields),
            )


def channel(count: int, schema: str = "pkg/msg/X") -> dict[str, Any]:
    """Returns a channel table entry holding `count` messages."""
    return {
        "schema_name": schema,
        "schema_encoding": "ros2msg",
        "message_encoding": "cdr",
        "channel_id": 0,
        "message_count": count,
    }


def make_ctx(
    params: dict[str, Any], *, source_view: Any = None
) -> protocols.EvaluationContext:
    """Builds an episode-scoped context for one MCAP input."""
    return protocols.EvaluationContext(
        params=params,
        source_view=source_view,
        episode=protocols.EpisodeRecord(
            input_id="ep",
            episode_id="ep",
            uri="x",
            format="mcap",
            input_digest="d",
        ),
    )


def make_run_ctx(
    params: dict[str, Any],
    manifest: list[dict],
    inputs: list[Any] | None = None,
) -> protocols.EvaluationContext:
    """Builds a run-scoped context with the given input manifest."""
    return protocols.EvaluationContext(
        params=params,
        run=protocols.RunInfo(
            run_id="r", inputs=list(inputs or []), input_manifest=manifest
        ),
    )


def write_raw_mcap(
    path: pathlib.Path,
    *,
    n: int = 3,
    t0: int = 0,
    topic: str = "/t",
    metadata: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Writes an MCAP file with a summary section and `n` messages.

    When `metadata` is given it is stored as one metadata record, which
    FMT-002 reads to tell apart files that share a name.
    """
    with open(path, "wb") as stream:
        writer = mcap_writer.Writer(stream)
        writer.start()
        schema_id = writer.register_schema(
            "geometry_msgs/msg/Vector3",
            "ros2msg",
            b"float64 x\nfloat64 y\nfloat64 z\n",
        )
        channel_id = writer.register_channel(topic, "cdr", schema_id)
        for i in range(n):
            writer.add_message(
                channel_id,
                log_time=t0 + i,
                publish_time=t0 + i,
                sequence=i,
                data=struct.pack("<ddd", float(i), 0.0, 0.0),
            )
        if metadata:
            writer.add_metadata(
                "episode", {key: str(value) for key, value in metadata.items()}
            )
        writer.finish()
    return path
