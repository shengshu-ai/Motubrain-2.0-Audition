# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic media builders, so that video paths are testable without data."""

import fractions
import os
import pathlib

import av
import numpy as np


def _gray_frame(index: int, width: int, height: int) -> np.ndarray:
    """Returns a uniform RGB frame whose brightness depends on its index."""
    return np.full((height, width, 3), (index * 40) % 255, dtype=np.uint8)


def synthetic_jpegs(n: int = 6, w: int = 64, h: int = 48) -> list[bytes]:
    """Returns JPEG frames produced by the MJPEG encoder.

    Args:
        n: Number of frames.
        w: Frame width in pixels.
        h: Frame height in pixels.

    Returns:
        The encoded frames, each a complete JPEG with its start-of-image
        marker.
    """
    encoder = av.codec.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height, encoder.pix_fmt = w, h, "yuvj420p"
    jpegs = []
    for index in range(n):
        frame = av.VideoFrame.from_ndarray(
            _gray_frame(index, w, h), format="rgb24"
        )
        for packet in encoder.encode(frame):
            jpegs.append(bytes(packet))
    for packet in encoder.encode(None):
        jpegs.append(bytes(packet))
    return jpegs


def write_test_video(
    path: str | os.PathLike[str],
    n: int = 6,
    w: int = 32,
    h: int = 24,
    fps: int = 10,
) -> pathlib.Path:
    """Writes a synthetic H.264 mp4 file for video reading tests.

    Args:
        path: File to write.
        n: Number of frames.
        w: Frame width in pixels.
        h: Frame height in pixels.
        fps: Frame rate of the video.

    Returns:
        The path of the written file.
    """
    container = av.open(str(path), "w", format="mp4")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.time_base = fractions.Fraction(1, fps)
    for index in range(n):
        frame = av.VideoFrame.from_ndarray(
            _gray_frame(index, w, h), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux_one(packet)
    for packet in stream.encode(None):
        container.mux_one(packet)
    container.close()
    return pathlib.Path(path)


def count_frames(path: str | os.PathLike[str]) -> int:
    """Returns the number of frames obtained by decoding a video."""
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))
