# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Read-only source view of one MCAP recording.

The view is lazy: the file is not opened until the channel table or a
message is needed. Source operators consume it by duck typing through:

*   `channel_table`: topic mapped to schema, encodings and message count
*   `container_info()`: container-level integrity summary
*   `effective_params`: resolved converter parameters plus `topics`, which
    maps each role (`video`, `camera_calibration`, `tf`, `signal`) to the
    topics that carry it
*   `provided_modalities` and `has_modality(name)`
*   `read_topic(topic)`: decoded messages of one topic
"""

from collections.abc import Iterator
import pathlib
from typing import Any

from audition import protocols
from audition import status
from audition.converters.mcap import data_access
from audition.converters.mcap import decode
from audition.converters.mcap import handlers

_ROLE_MODALITIES = {
    handlers.ROLE_VIDEO: protocols.MODALITY_VIDEO,
    handlers.ROLE_CALIBRATION: protocols.MODALITY_CAMERA_CALIBRATION,
}
_IMU_HINT = "imu"


class McapView(data_access.McapDataAccess, protocols.EpisodeView):
    """Source view of a single MCAP file.

    Attributes:
        uri: Path of the MCAP file.
        episode_id: Episode identifier.
    """

    format = "mcap"

    def __init__(self, uri: str, episode_id: str, params: dict[str, Any]):
        """Initializes the view without opening the file.

        Args:
            uri: Path of the MCAP file.
            episode_id: Episode identifier.
            params: Resolved converter parameters.
        """
        self.uri = uri
        self.data_bindings = {}
        self.episode_id = episode_id
        self._params = dict(params or {})
        self._table: dict[str, dict[str, Any]] | None = None
        self._effective: dict[str, Any] | None = None

    @property
    def channel_table(self) -> dict[str, dict[str, Any]]:
        """Channel table read from the summary section."""
        if self._table is None:
            self._table = decode.channel_table(self.uri)
        return self._table

    @property
    def effective_params(self) -> dict[str, Any]:
        """Converter parameters plus the topics grouped by role."""
        if self._effective is None:
            self._effective = {**self._params, "topics": self.topics_by_role()}
        return self._effective

    def topics_by_role(self) -> dict[str, list[str]]:
        """Groups the selected topics by the role of their schema."""
        wanted = set(self._params.get("topics") or self.channel_table)
        excluded = set(self._params.get("exclude_topics") or [])
        roles: dict[str, list[str]] = {}
        for topic in sorted(self.channel_table):
            if topic not in wanted or topic in excluded:
                continue
            schema_name = self.channel_table[topic]["schema_name"]
            role = handlers.handler_class(schema_name).role
            roles.setdefault(role, []).append(topic)
        return roles

    @property
    def provided_modalities(self) -> frozenset[str]:
        """Evidence modalities this recording carries."""
        modalities = set()
        for role, topics in self.topics_by_role().items():
            if topics and role in _ROLE_MODALITIES:
                modalities.add(_ROLE_MODALITIES[role])
        for topic, channel in self.channel_table.items():
            label = f"{topic} {channel.get('schema_name') or ''}".lower()
            if _IMU_HINT in label:
                modalities.add(protocols.MODALITY_IMU)
        return frozenset(modalities)

    def has_modality(self, name: str) -> bool:
        """Returns whether the recording carries the given modality."""
        return name in self.provided_modalities

    def container_info(self) -> dict[str, Any]:
        """Summarizes whether the container can be read.

        Returns:
            A dict with `ok`. A readable container reports `has_summary`,
            `topics`, `message_count` and `schema_encodings`; when the
            summary section is absent the counts are None and `note` says
            why. An unreadable container reports `kind` and `error`.
        """
        path = pathlib.Path(self.uri)
        if not path.is_file():
            return _container_error(f"file does not exist: {path}")
        try:
            with open(path, "rb") as file:
                head = file.read(len(decode.MAGIC))
                file.seek(-len(decode.MAGIC), 2)
                tail = file.read(len(decode.MAGIC))
        except OSError as exc:
            return _container_error(f"unreadable: {exc}")
        if head != decode.MAGIC or tail != decode.MAGIC:
            return _container_error("MCAP magic missing (header/footer)")
        try:
            table = self.channel_table
        except status.DataDefectError as exc:
            return _container_error(exc.message)
        except status.InfrastructureError as exc:
            # The magic bytes are intact but the summary cannot be read, so
            # the container is readable without statistics.
            return {
                "ok": True,
                "has_summary": False,
                "topics": {},
                "message_count": None,
                "schema_encodings": [],
                "note": str(exc),
            }
        return {
            "ok": True,
            "has_summary": True,
            "topics": table,
            "message_count": sum(c["message_count"] for c in table.values()),
            "schema_encodings": sorted(
                {c["schema_encoding"] for c in table.values()}
            ),
        }

    def read_topic(
        self,
        topic: str,
        *,
        start_ns: int | None = None,
        end_ns: int | None = None,
    ) -> Iterator[decode.DecodedMessage]:
        """Iterates over the decoded messages of one topic.

        This is meant for source operators that inspect raw messages; other
        operators read the converted episode.
        """
        return decode.iter_decoded(
            self.uri, topics=[topic], start_ns=start_ns, end_ns=end_ns
        )


def _container_error(message: str) -> dict[str, Any]:
    """Builds the `container_info` result for an unreadable container."""
    return {"ok": False, "kind": "container_corrupted", "error": message}
