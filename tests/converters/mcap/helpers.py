# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic MCAP builders for converter and decode tests."""

from __future__ import annotations

import fractions
import json
import pathlib
import struct

import av
from mcap import writer as mcap_writer
from mcap_ros2.writer import Writer as Ros2Writer
import numpy as np


def _gray_frame(index: int, width: int, height: int) -> np.ndarray:
    return np.full((height, width, 3), (index * 40) % 255, dtype=np.uint8)


def synthetic_jpegs(
    count: int = 3, width: int = 32, height: int = 24
) -> list[bytes]:
    """Returns complete JPEG frames produced by an MJPEG encoder."""
    encoder = av.codec.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height, encoder.pix_fmt = width, height, "yuvj420p"
    frames: list[bytes] = []
    for index in range(count):
        frame = av.VideoFrame.from_ndarray(
            _gray_frame(index, width, height), format="rgb24"
        )
        for packet in encoder.encode(frame):
            frames.append(bytes(packet))
    for packet in encoder.encode(None):
        frames.append(bytes(packet))
    return frames


def synthetic_h264_annexb(
    count: int = 3, width: int = 32, height: int = 24, fps: int = 10
) -> list[bytes]:
    """Returns Annex-B H.264 access units, one per encoded packet."""
    encoder = av.codec.CodecContext.create("libx264", "w")
    encoder.width, encoder.height, encoder.pix_fmt = width, height, "yuv420p"
    encoder.framerate = fps
    encoder.time_base = fractions.Fraction(1, fps)
    encoder.options = {
        "annexb": "1",
        "preset": "ultrafast",
        "tune": "zerolatency",
    }
    packets: list[bytes] = []
    for index in range(count):
        frame = av.VideoFrame.from_ndarray(
            _gray_frame(index, width, height), format="rgb24"
        )
        frame.pts = index
        for packet in encoder.encode(frame):
            packets.append(bytes(packet))
    for packet in encoder.encode(None):
        packets.append(bytes(packet))
    return packets


def write_ros2_vector_mcap(
    path: pathlib.Path, *, count: int = 5
) -> pathlib.Path:
    """Writes a small ROS 2 Vector3 recording with summary statistics."""
    with open(path, "wb") as stream:
        writer = Ros2Writer(stream)
        schema = writer.register_msgdef(
            "geometry_msgs/msg/Vector3",
            "float64 x\nfloat64 y\nfloat64 z\n",
        )
        for index in range(count):
            stamp = index * 1_000_000_000
            writer.write_message(
                "/synthetic/vec",
                schema,
                {"x": float(index), "y": 0.0, "z": 0.0},
                log_time=stamp,
                publish_time=stamp,
                sequence=index,
            )
        writer.finish()
    return path


def write_mcap_without_statistics(path: pathlib.Path) -> pathlib.Path:
    """Writes a readable MCAP file whose summary has no statistics record."""
    with open(path, "wb") as stream:
        writer = mcap_writer.Writer(stream, use_statistics=False)
        writer.start()
        schema_id = writer.register_schema(
            "geometry_msgs/msg/Vector3",
            "ros2msg",
            b"float64 x\nfloat64 y\nfloat64 z\n",
        )
        channel_id = writer.register_channel("/synthetic/vec", "cdr", schema_id)
        writer.add_message(
            channel_id,
            log_time=0,
            publish_time=0,
            sequence=0,
            data=struct.pack("<ddd", 0.0, 0.0, 0.0),
        )
        writer.finish()
    return path


def write_json_compressed_image_mcap(
    path: pathlib.Path,
    *,
    payloads: list[bytes],
    frame_format: str,
    topic: str = "/cam/compressed",
) -> pathlib.Path:
    """Writes CompressedImage messages as JSON with the given format field."""
    with open(path, "wb") as stream:
        writer = mcap_writer.Writer(stream)
        writer.start()
        schema_id = writer.register_schema(
            "foxglove.CompressedImage",
            "jsonschema",
            b'{"type":"object"}',
        )
        channel_id = writer.register_channel(topic, "json", schema_id)
        for index, payload in enumerate(payloads):
            stamp_ns = index * 100_000_000
            body = {
                "format": frame_format,
                "data": list(payload),
                "frame_id": "camera",
                "timestamp": {
                    "sec": stamp_ns // 1_000_000_000,
                    "nsec": stamp_ns % 1_000_000_000,
                },
            }
            writer.add_message(
                channel_id,
                log_time=stamp_ns,
                publish_time=stamp_ns,
                sequence=index,
                data=json.dumps(body).encode("utf-8"),
            )
        writer.finish()
    return path


def write_json_pose_mcap(path: pathlib.Path, *, count: int = 4) -> pathlib.Path:
    """Writes foxglove.PoseInFrame messages as JSON for numeric conversion."""
    with open(path, "wb") as stream:
        writer = mcap_writer.Writer(stream)
        writer.start()
        schema_id = writer.register_schema(
            "foxglove.PoseInFrame",
            "jsonschema",
            b'{"type":"object"}',
        )
        channel_id = writer.register_channel("/ee/pose", "json", schema_id)
        for index in range(count):
            stamp_ns = index * 50_000_000
            body = {
                "frame_id": "base",
                "pose": {
                    "position": {"x": float(index), "y": 0.0, "z": 1.0},
                    "orientation": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "w": 1.0,
                    },
                },
            }
            writer.add_message(
                channel_id,
                log_time=stamp_ns,
                publish_time=stamp_ns,
                sequence=index,
                data=json.dumps(body).encode("utf-8"),
            )
        writer.finish()
    return path


def write_json_image_and_pose_mcap(
    path: pathlib.Path,
    *,
    payloads: list[bytes],
    frame_format: str,
    pose_count: int | None = None,
) -> pathlib.Path:
    """Writes CompressedImage and PoseInFrame JSON topics into one file."""
    pose_count = len(payloads) if pose_count is None else pose_count
    with open(path, "wb") as stream:
        writer = mcap_writer.Writer(stream)
        writer.start()
        image_schema = writer.register_schema(
            "foxglove.CompressedImage",
            "jsonschema",
            b'{"type":"object"}',
        )
        pose_schema = writer.register_schema(
            "foxglove.PoseInFrame",
            "jsonschema",
            b'{"type":"object"}',
        )
        image_channel = writer.register_channel(
            "/cam/compressed", "json", image_schema
        )
        pose_channel = writer.register_channel("/ee/pose", "json", pose_schema)
        for index, payload in enumerate(payloads):
            stamp_ns = index * 100_000_000
            writer.add_message(
                image_channel,
                log_time=stamp_ns,
                publish_time=stamp_ns,
                sequence=index,
                data=json.dumps(
                    {
                        "format": frame_format,
                        "data": list(payload),
                        "frame_id": "camera",
                    }
                ).encode("utf-8"),
            )
        for index in range(pose_count):
            stamp_ns = index * 100_000_000
            writer.add_message(
                pose_channel,
                log_time=stamp_ns,
                publish_time=stamp_ns,
                sequence=index,
                data=json.dumps(
                    {
                        "frame_id": "base",
                        "pose": {
                            "position": {
                                "x": float(index),
                                "y": 0.0,
                                "z": 1.0,
                            },
                            "orientation": {
                                "x": 0.0,
                                "y": 0.0,
                                "z": 0.0,
                                "w": 1.0,
                            },
                        },
                    }
                ).encode("utf-8"),
            )
        writer.finish()
    return path
