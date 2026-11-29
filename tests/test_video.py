# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the video pipeline of the MCAP converter.

Covers muxing JPEG frames into mp4 without transcoding, re-encoding them,
the streaming writer, and the provenance of adjusted presentation
timestamps. All inputs are synthetic.
"""

import pathlib

import pytest

from audition import status
from audition.converters.mcap import video
from tests.fixtures import media


class TestJpegPipeline:
    def test_zero_transcode_roundtrip(self, tmp_path: pathlib.Path) -> None:
        jpegs = media.synthetic_jpegs(n=6, w=64, h=48)
        out = tmp_path / "cam.mp4"
        info = video.jpegs_to_mp4(jpegs, out, fps=25)
        assert info == {
            "frames": 6,
            "width": 64,
            "height": 48,
            "codec": "mjpeg",
        }
        assert media.count_frames(out) == 6

    def test_reencode_roundtrip(self, tmp_path: pathlib.Path) -> None:
        jpegs = media.synthetic_jpegs(n=4, w=64, h=48)
        out = tmp_path / "cam.mp4"
        info = video.jpegs_to_mp4(jpegs, out, fps=25, reencode=True)
        assert info["frames"] == 4 and info["codec"] == "libx264"
        assert media.count_frames(out) == 4

    def test_streaming_writer_matches_batch(
        self, tmp_path: pathlib.Path
    ) -> None:
        jpegs = media.synthetic_jpegs(n=5, w=64, h=48)
        writer = video.JpegMp4Writer(tmp_path / "s.mp4", jpegs[0], fps=25)
        for jpeg in jpegs[1:]:
            writer.feed(jpeg)
        info = writer.close()
        assert info["frames"] == 5
        assert media.count_frames(tmp_path / "s.mp4") == 5

    def test_empty_raises_data_defect(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(status.DataDefectError, match="no frames"):
            video.jpegs_to_mp4([], tmp_path / "e.mp4")


def test_pts_adjustments_preserve_original_ticks_and_indices() -> None:
    pts, adjustments = video._ns_to_pts_with_provenance([1000, 1000, 2000])
    assert pts == [0, 1, 2]
    assert [a["index"] for a in adjustments] == [1, 2]
    assert adjustments[0]["source_timestamp_ns"] == 1000
    assert (
        adjustments[0]["rounded_pts"] == 0
        and adjustments[0]["written_pts"] == 1
    )
