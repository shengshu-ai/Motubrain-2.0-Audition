# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Single entry point for reading MCAP files.

Every MCAP read in the package goes through this module so that failures are
classified consistently:

*   A truncated or corrupt container, including a chunk that fails to
    decompress, raises `status.DataDefectError` with the
    `CONTAINER_CORRUPTED` reason code.
*   A valid file without a summary section, or a message whose schema cannot
    be decoded, raises `status.InfrastructureError`.

Protobuf, ROS 2 (CDR) and JSON message encodings are decoded.
"""

from collections.abc import Callable, Iterator, Sequence
import dataclasses
import json
import pathlib
from typing import Any

from mcap import decoder as mcap_decoder
from mcap import exceptions as mcap_exceptions
from mcap import reader as mcap_reader
from mcap_protobuf import decoder as protobuf_decoder
from mcap_ros2 import decoder as ros2_decoder

from audition import status

try:
    import zstandard

    _CORRUPTION_ERRORS: tuple[type[Exception], ...] = (
        mcap_exceptions.McapError,
        zstandard.ZstdError,
    )
except ImportError:  # Without zstandard, zstd chunks cannot be read at all.
    _CORRUPTION_ERRORS = (mcap_exceptions.McapError,)

MAGIC = b"\x89MCAP0\r\n"


@dataclasses.dataclass(frozen=True)
class DecodedMessage:
    """One decoded MCAP message.

    Attributes:
        topic: Topic the message was published on.
        schema_name: Name of the message schema, such as
            `foxglove.PoseInFrame` or `sensor_msgs/msg/JointState`.
        schema_encoding: Encoding of the schema definition.
        message_encoding: Encoding of the message payload.
        log_time_ns: Time the recorder received the message.
        publish_time_ns: Time the message was published.
        sequence: Sequence number assigned by the publisher.
        message: Decoded payload.
    """

    topic: str
    schema_name: str
    schema_encoding: str
    message_encoding: str
    log_time_ns: int
    publish_time_ns: int
    sequence: int
    message: Any


class _JsonDecoderFactory(mcap_decoder.DecoderFactory):
    """Decodes messages whose payload is UTF-8 JSON."""

    def decoder_for(
        self, message_encoding: str, schema: Any
    ) -> Callable[[bytes], Any] | None:
        """Returns a JSON decoder for JSON-encoded channels."""
        if message_encoding != "json":
            return None
        return lambda data: json.loads(data.decode("utf-8"))


def _corrupted(path: pathlib.Path, exc: Exception) -> status.DataDefectError:
    return status.DataDefectError(
        f"mcap container corrupt: {exc}",
        reason_code=status.CONTAINER_CORRUPTED,
        observed={"path": str(path)},
    )


def channel_table(path: str | pathlib.Path) -> dict[str, dict[str, Any]]:
    """Reads the channel table from the summary section.

    Args:
        path: MCAP file.

    Returns:
        Topic mapped to `schema_name`, `schema_encoding`,
        `message_encoding`, `channel_id` and `message_count`.

    Raises:
        status.DataDefectError: If the container is corrupt.
        status.InfrastructureError: If the file does not exist or has no
            summary section with message statistics.
    """
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        raise status.InfrastructureError(
            f"mcap file does not exist: {file_path}"
        )
    try:
        with open(file_path, "rb") as file:
            summary = mcap_reader.make_reader(file).get_summary()
    except _CORRUPTION_ERRORS as exc:
        raise _corrupted(file_path, exc) from exc
    if summary is None or summary.statistics is None:
        raise status.InfrastructureError(
            "mcap has no summary section; cannot read channel table: "
            f"{file_path}"
        )
    counts = summary.statistics.channel_message_counts or {}
    table: dict[str, dict[str, Any]] = {}
    for channel_id, channel in summary.channels.items():
        schema = summary.schemas.get(channel.schema_id)
        table[channel.topic] = {
            "schema_name": schema.name if schema else None,
            "schema_encoding": schema.encoding if schema else None,
            "message_encoding": channel.message_encoding,
            "channel_id": channel_id,
            "message_count": counts.get(channel_id, 0),
        }
    return table


def metadata_records(path: str | pathlib.Path) -> dict[str, dict[str, str]]:
    """Reads the MCAP metadata records.

    Returns:
        Record name mapped to its key-value pairs. When several records share
        a name, the last one wins.

    Raises:
        status.DataDefectError: If the container is corrupt.
    """
    file_path = pathlib.Path(path)
    try:
        with open(file_path, "rb") as file:
            reader = mcap_reader.make_reader(file)
            return {
                record.name: dict(record.metadata)
                for record in reader.iter_metadata()
            }
    except _CORRUPTION_ERRORS as exc:
        raise _corrupted(file_path, exc) from exc


def iter_decoded(
    path: str | pathlib.Path,
    *,
    topics: Sequence[str] | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    max_per_topic: int | None = None,
    log_time_order: bool = True,
) -> Iterator[DecodedMessage]:
    """Iterates over decoded messages in a single streaming pass.

    Args:
        path: MCAP file.
        topics: Topics to read; None reads every topic.
        start_ns: Earliest log time to include.
        end_ns: Latest log time to include.
        max_per_topic: Stop yielding a topic after this many messages.
        log_time_order: Whether to yield in log-time order instead of file
            order.

    Yields:
        The decoded messages.

    Raises:
        status.DataDefectError: If the container is corrupt.
        status.InfrastructureError: If the file does not exist or a message
            cannot be decoded.
    """
    file_path = pathlib.Path(path)
    if not file_path.is_file():
        raise status.InfrastructureError(
            f"mcap file does not exist: {file_path}"
        )
    wanted = set(topics) if topics else None
    counts: dict[str, int] = {}
    factories = [
        protobuf_decoder.DecoderFactory(),
        ros2_decoder.DecoderFactory(),
        _JsonDecoderFactory(),
    ]
    with open(file_path, "rb") as file:
        reader = mcap_reader.make_reader(file, decoder_factories=factories)
        try:
            for (
                schema,
                channel,
                message,
                decoded,
            ) in reader.iter_decoded_messages(
                topics=topics,
                start_time=start_ns,
                end_time=end_ns,
                log_time_order=log_time_order,
            ):
                topic = channel.topic
                if wanted is not None and topic not in wanted:
                    continue
                if max_per_topic is not None:
                    seen = counts.get(topic, 0)
                    if seen >= max_per_topic:
                        if wanted is not None and all(
                            counts.get(name, 0) >= max_per_topic
                            for name in wanted
                        ):
                            return
                        continue
                    counts[topic] = seen + 1
                if decoded is None:
                    schema_name = schema.name if schema else "?"
                    encoding = schema.encoding if schema else "?"
                    raise status.InfrastructureError(
                        f"cannot decode channel {topic} (schema={schema_name}, "
                        f"encoding={encoding})"
                    )
                yield DecodedMessage(
                    topic=topic,
                    schema_name=schema.name if schema else "",
                    schema_encoding=schema.encoding if schema else "",
                    message_encoding=channel.message_encoding,
                    log_time_ns=message.log_time,
                    publish_time_ns=message.publish_time,
                    sequence=message.sequence,
                    message=decoded,
                )
        except mcap_exceptions.DecoderNotFoundError as exc:
            raise status.InfrastructureError(
                f"cannot decode mcap message: {exc}"
            ) from exc
        except _CORRUPTION_ERRORS as exc:
            raise _corrupted(file_path, exc) from exc
