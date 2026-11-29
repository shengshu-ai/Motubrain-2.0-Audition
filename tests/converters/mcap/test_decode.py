# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic tests for the MCAP decode layer."""

from __future__ import annotations

import pathlib

import pytest

from audition import status
from audition.converters.mcap import decode
from tests.converters.mcap import helpers


class TestChannelTable:
    def test_ros2_vector_counts(self, tmp_path: pathlib.Path) -> None:
        path = helpers.write_ros2_vector_mcap(tmp_path / "syn.mcap", count=5)
        table = decode.channel_table(path)
        assert set(table) == {"/synthetic/vec"}
        entry = table["/synthetic/vec"]
        assert entry["schema_encoding"] == "ros2msg"
        assert entry["message_encoding"] == "cdr"
        assert entry["schema_name"] == "geometry_msgs/msg/Vector3"
        assert entry["message_count"] == 5

    def test_missing_statistics_is_infrastructure_error(
        self, tmp_path: pathlib.Path
    ) -> None:
        path = helpers.write_mcap_without_statistics(tmp_path / "nosum.mcap")
        with pytest.raises(status.InfrastructureError, match="summary"):
            decode.channel_table(path)

    def test_missing_file_is_infrastructure_error(
        self, tmp_path: pathlib.Path
    ) -> None:
        with pytest.raises(status.InfrastructureError, match="does not exist"):
            decode.channel_table(tmp_path / "missing.mcap")

    def test_truncated_is_data_defect(self, tmp_path: pathlib.Path) -> None:
        path = helpers.write_ros2_vector_mcap(tmp_path / "syn.mcap")
        broken = tmp_path / "broken.mcap"
        broken.write_bytes(path.read_bytes()[: int(path.stat().st_size * 0.6)])
        with pytest.raises(status.DataDefectError) as caught:
            decode.channel_table(broken)
        assert caught.value.reason_code == status.CONTAINER_CORRUPTED


class TestIterDecoded:
    def test_ros2_fields_and_filters(self, tmp_path: pathlib.Path) -> None:
        path = helpers.write_ros2_vector_mcap(tmp_path / "syn.mcap", count=5)
        messages = list(decode.iter_decoded(path))
        assert [message.message.x for message in messages] == [
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
        ]
        assert [message.log_time_ns for message in messages] == [
            index * 1_000_000_000 for index in range(5)
        ]
        assert list(decode.iter_decoded(path, topics=["/absent"])) == []
        assert len(list(decode.iter_decoded(path, max_per_topic=2))) == 2

    def test_json_compressed_image_decodes(
        self, tmp_path: pathlib.Path
    ) -> None:
        payloads = helpers.synthetic_jpegs(count=2)
        path = helpers.write_json_compressed_image_mcap(
            tmp_path / "jpeg.mcap",
            payloads=payloads,
            frame_format="jpeg",
        )
        messages = list(decode.iter_decoded(path))
        assert len(messages) == 2
        assert messages[0].schema_name == "foxglove.CompressedImage"
        assert messages[0].message_encoding == "json"
        assert messages[0].message["format"] == "jpeg"
        assert bytes(messages[0].message["data"]) == payloads[0]
