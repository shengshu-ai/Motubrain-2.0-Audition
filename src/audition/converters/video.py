# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Video helpers shared by the converters.

The helpers avoid re-encoding whenever the source stream can be copied, so
that the checked pixels are the recorded ones. They need PyAV.
"""

import fractions
import pathlib
from typing import Any

from audition import status


def require_av() -> Any:
    """Imports and returns the `av` module.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            f"video processing requires PyAV (pip install ss-audition): {exc}"
        ) from exc
    return av


def count_frames(path: pathlib.Path) -> int:
    """Counts the frames of the first video stream by demuxing packets.

    Args:
        path: Video file.

    Returns:
        The number of non-empty packets, or the frame count declared in the
        stream header when the container yields no packets.

    Raises:
        status.DataDefectError: If the file has no video stream or cannot be
            read.
    """
    av = require_av()
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise status.DataDefectError(
                    f"video has no video stream: {path.name}"
                )
            stream = container.streams.video[0]
            packets = sum(
                1 for packet in container.demux(stream) if packet.size
            )
            return packets or int(stream.frames or 0)
    except status.DataDefectError:
        raise
    except Exception as exc:
        raise status.DataDefectError(
            f"video file is corrupt or unreadable: {path.name} ({exc})"
        ) from exc


def extract_segment(
    source: pathlib.Path,
    target: pathlib.Path,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Writes the frames of `[start_s, end_s)` to a new video file.

    Packets are copied without re-encoding when the segment starts on a key
    frame. Otherwise the segment is decoded and re-encoded with H.264, and
    the returned summary says so.

    Args:
        source: Video file that holds several episodes.
        target: File to write.
        start_s: Segment start, in seconds of the source presentation time.
        end_s: Segment end (exclusive), in seconds.

    Returns:
        A dict with `frames`, `reencoded`, `codec`, `width` and `height`.

    Raises:
        status.DataDefectError: If the source cannot be read or the segment
            holds no frames.
    """
    av = require_av()
    try:
        with av.open(str(source)) as container:
            if not container.streams.video:
                raise status.DataDefectError(
                    f"video has no video stream: {source.name}"
                )
            stream = container.streams.video[0]
            summary = {
                "codec": stream.codec_context.name,
                "width": int(stream.codec_context.width),
                "height": int(stream.codec_context.height),
            }
            frames = _copy_packets(
                av, container, stream, target, start_s, end_s
            )
            reencoded = frames is None
            if reencoded:
                frames = _reencode(
                    av, container, stream, target, start_s, end_s
                )
    except status.DataDefectError:
        raise
    except Exception as exc:
        raise status.DataDefectError(
            f"video file is corrupt or unreadable: {source.name} ({exc})"
        ) from exc
    if not frames:
        raise status.DataDefectError(
            f"video segment has no frames: {source.name} [{start_s:.3f}, "
            f"{end_s:.3f})",
            observed={"start_s": start_s, "end_s": end_s},
        )
    return {**summary, "frames": frames, "reencoded": reencoded}


def _half_frame(stream: Any) -> fractions.Fraction:
    """Returns half a frame period, in seconds."""
    rate = stream.average_rate or stream.guessed_rate or fractions.Fraction(30)
    return fractions.Fraction(1, 2) / fractions.Fraction(rate)


def _copy_packets(
    av: Any,
    container: Any,
    stream: Any,
    target: pathlib.Path,
    start_s: float,
    end_s: float,
) -> int | None:
    """Copies the packets of a segment without re-encoding.

    Returns:
        The number of copied packets, or None when the segment does not
        start on a key frame and therefore cannot be copied.
    """
    time_base = stream.time_base
    tolerance = _half_frame(stream)
    start_pts = round((fractions.Fraction(start_s) - tolerance) / time_base)
    end_pts = round((fractions.Fraction(end_s) - tolerance) / time_base)
    offset = round(fractions.Fraction(start_s) / time_base)
    container.seek(max(offset, 0), stream=stream, backward=True)
    copied = 0
    with av.open(str(target), "w") as output:
        out_stream = output.add_stream_from_template(stream)
        for packet in container.demux(stream):
            if packet.dts is None or packet.pts is None:
                continue
            if packet.pts < start_pts:
                continue
            if packet.pts >= end_pts:
                # Packets arrive in decode order; with B-frames a later
                # packet may still belong to the segment, so only stop once
                # the decode time has passed the segment end as well.
                if packet.dts >= end_pts:
                    break
                continue
            if copied == 0 and not packet.is_keyframe:
                return None
            packet.pts -= offset
            packet.dts -= offset
            packet.stream = out_stream
            output.mux(packet)
            copied += 1
    return copied


def _reencode(
    av: Any,
    container: Any,
    stream: Any,
    target: pathlib.Path,
    start_s: float,
    end_s: float,
) -> int:
    """Decodes a segment and encodes it again with H.264."""
    tolerance = float(_half_frame(stream))
    rate = stream.average_rate or stream.guessed_rate or fractions.Fraction(30)
    container.seek(
        max(round(fractions.Fraction(start_s) / stream.time_base), 0),
        stream=stream,
        backward=True,
    )
    written = 0
    with av.open(str(target), "w") as output:
        out_stream = output.add_stream("libx264", rate=rate)
        out_stream.width = stream.codec_context.width
        out_stream.height = stream.codec_context.height
        out_stream.pix_fmt = "yuv420p"
        out_stream.options = {"crf": "12"}
        for frame in container.decode(stream):
            if frame.time is None or frame.time < start_s - tolerance:
                continue
            if frame.time >= end_s - tolerance:
                break
            image = frame.reformat(format="yuv420p")
            image.pts = None
            for packet in out_stream.encode(image):
                output.mux(packet)
            written += 1
        for packet in out_stream.encode():
            output.mux(packet)
    return written
