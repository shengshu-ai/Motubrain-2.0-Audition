# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Video helpers that prefer remuxing over re-encoding.

`remux_annexb` copies H.264 or H.265 Annex-B bitstreams into an MP4
container. `JpegMp4Writer` and `jpegs_to_mp4` write JPEG frames as Motion
JPEG by default, or re-encode them with libx264 when asked.

The output stream must declare width, height and pixel format before the
codec is opened. Presentation timestamps use a 90 kHz time base. The MJPEG
parser keeps the last packet until it is flushed with an empty parse.
"""

from __future__ import annotations

from collections.abc import Iterable
import fractions
import itertools
import pathlib

from audition import status

# 90 kHz is the usual media time base; a 33366667 ns step is exactly 3003
# ticks at 29.97 Hz.
VIDEO_TIME_BASE = fractions.Fraction(1, 90_000)


def _ns_to_pts_with_provenance(
    ts_ns: Iterable[int],
) -> tuple[list[int], list[dict]]:
    """Returns encoded ticks and every adjustment made for monotonicity."""
    out: list[int] = []
    adjustments = []
    t0 = None
    for stamp in ts_ns:
        t0 = int(stamp) if t0 is None else t0
        value = round(
            (int(stamp) - t0) * VIDEO_TIME_BASE.denominator / 1_000_000_000
        )
        written = value if not out or value > out[-1] else out[-1] + 1
        if written != value:
            adjustments.append(
                {
                    "index": len(out),
                    "source_timestamp_ns": int(stamp),
                    "rounded_pts": value,
                    "written_pts": written,
                }
            )
        out.append(written)
    return out, adjustments


def timeline_rate(ts_ns: list[int]) -> fractions.Fraction | None:
    """Returns the average sample rate of a timeline as a rational.

    Needs at least two timestamps with a positive span; otherwise None.
    """
    if len(ts_ns) < 2 or ts_ns[-1] <= ts_ns[0]:
        return None
    return fractions.Fraction(
        (len(ts_ns) - 1) * 1_000_000_000, int(ts_ns[-1]) - int(ts_ns[0])
    ).limit_denominator(1001)


def _median_step(pts: list[int]) -> int:
    steps = sorted(b - a for a, b in itertools.pairwise(pts))
    return steps[len(steps) // 2] if steps else 1


def remux_annexb(
    raw: pathlib.Path,
    out_path: pathlib.Path,
    *,
    codec: str = "hevc",
    timestamps_ns: list[int] | None = None,
) -> dict:
    """Remuxes an Annex-B bitstream file into an MP4 container.

    The demuxer of a raw H.264 or H.265 stream does not read VUI timing, so
    its default frame rate is wrong for most recordings. When
    `timestamps_ns` matches the packet count, each packet gets a
    presentation timestamp from that timeline at 90 kHz. Otherwise the
    average timeline rate (or the demuxer rate) is used. Only streams
    without B-frames are supported, because decode order must equal display
    order.

    Args:
        raw: Annex-B file; deleted after the call.
        out_path: MP4 file to write.
        codec: FFmpeg demuxer name, `hevc` or `h264`.
        timestamps_ns: Optional per-packet presentation times.

    Returns:
        A dict with `frames`, `width`, `height`, `codec`, `fps`,
        `pts_source` and `pts_adjustments`.

    Raises:
        status.DataDefectError: If the bitstream contains B-frames.
    """
    import av

    out_path, raw = pathlib.Path(out_path), pathlib.Path(raw)
    try:
        inp = av.open(str(raw), format=codec)
        istream = inp.streams.video[0]
        # The trailing zero-size flush packet is not a frame.
        pkts = [packet for packet in inp.demux(istream) if packet.size]
        if istream.codec_context.has_b_frames:
            inp.close()
            raise status.DataDefectError(
                f"{codec} bitstream contains B-frames: decode order ≠ "
                "display order; cannot assign pts via zero-copy remux"
            )
        stamps = list(timestamps_ns or [])
        if stamps and len(stamps) == len(pkts):
            pts, adjustments = _ns_to_pts_with_provenance(stamps)
            source = "timeline"
        else:
            adjustments = []
            rate = (
                timeline_rate(stamps)
                or istream.codec_context.framerate
                or istream.guessed_rate
                or istream.average_rate
                or fractions.Fraction(25)
            )
            tick = VIDEO_TIME_BASE.denominator / fractions.Fraction(rate)
            pts = [round(index * tick) for index in range(len(pkts))]
            source = "timeline_rate" if timeline_rate(stamps) else "stream_rate"
        step = _median_step(pts)
        oc = av.open(str(out_path), "w", format="mp4")
        ostream = oc.add_stream_from_template(istream)
        ostream.time_base = VIDEO_TIME_BASE
        for index, packet in enumerate(pkts):
            packet.pts = packet.dts = pts[index]
            packet.time_base = VIDEO_TIME_BASE
            packet.duration = (
                (pts[index + 1] - pts[index]) if index + 1 < len(pts) else step
            )
            packet.stream = ostream
            oc.mux_one(packet)
        count = len(pkts)
        info = {
            "frames": count,
            "width": ostream.width,
            "height": ostream.height,
            "codec": ostream.codec_context.name,
            "pts_source": source,
            "pts_adjustments": adjustments,
            "fps": (
                float(
                    count
                    * VIDEO_TIME_BASE.denominator
                    / (pts[-1] - pts[0] + step)
                )
                if count
                else 0.0
            ),
        }
        oc.close()
        inp.close()
        return info
    finally:
        raw.unlink(missing_ok=True)


def _decode_jpegs(jpegs: Iterable[bytes]):
    """Yields decoded frames from JPEG bytes, flushing the parser at the end."""
    import av

    ctx = av.codec.CodecContext.create("mjpeg", "r")

    def frames_of(jpg: bytes):
        for packet in ctx.parse(jpg):
            yield from ctx.decode(packet)

    for jpg in jpegs:
        yield from frames_of(jpg)
    for packet in ctx.parse(b""):
        yield from ctx.decode(packet)


class JpegMp4Writer:
    """Streams JPEG frames into an MP4 file as they arrive.

    When `first_ts_ns` is set, each frame's presentation timestamp comes
    from `feed(..., ts_ns=)` at 90 kHz relative to the first frame, so the
    container frame rate matches the capture cadence. Otherwise frames use
    a constant fps index. In passthrough mode the previous packet is held
    until the next timestamp supplies its duration.
    """

    def __init__(
        self,
        out_path,
        first_jpg: bytes,
        *,
        fps: int = 25,
        reencode: bool = False,
        first_ts_ns: int | None = None,
    ):
        import av

        self._reencode = reencode
        self._count = 0
        self.frames_written = 0
        self._timed = first_ts_ns is not None
        self._t0 = first_ts_ns
        self._last_pts: int | None = None
        self._pts_adjustments: list[dict] = []
        self._pending = None
        first_frame = next(iter(_decode_jpegs([first_jpg])), None)
        if first_frame is None:
            raise status.DataDefectError(
                "video channel has no frames or the first frame cannot "
                "be decoded"
            )
        self._oc = av.open(str(out_path), "w", format="mp4")
        if reencode:
            stream = self._oc.add_stream("libx264", rate=fps)
            stream.width, stream.height, stream.pix_fmt = (
                first_frame.width,
                first_frame.height,
                "yuv420p",
            )
        else:
            stream = self._oc.add_stream("mjpeg", rate=fps)
            # VideoFrame has no .pix_fmt; the format name is on
            # frame.format.name (typically yuvj420p).
            stream.width, stream.height, stream.pix_fmt = (
                first_frame.width,
                first_frame.height,
                first_frame.format.name,
            )
        self._tb = (
            VIDEO_TIME_BASE if self._timed else fractions.Fraction(1, fps)
        )
        stream.time_base = self._tb
        if reencode and self._timed:
            stream.codec_context.time_base = self._tb
        self._st = stream
        self._dec_ctx = None
        if reencode:
            self._feed = self._feed_reencode
            self._encode_frame(first_frame, self._next_pts(first_ts_ns))
        else:
            self._feed = self._feed_passthrough
            self._mux_packet(first_jpg, self._next_pts(first_ts_ns))

    def _next_pts(self, ts_ns: int | None) -> int:
        if not self._timed:
            return self._count
        if ts_ns is None:
            raise ValueError("feed must supply ts_ns in timeline mode")
        value = round(
            (int(ts_ns) - self._t0) * self._tb.denominator / 1_000_000_000
        )
        if self._last_pts is not None and value <= self._last_pts:
            written = self._last_pts + 1
            self._pts_adjustments.append(
                {
                    "index": self._count,
                    "source_timestamp_ns": int(ts_ns),
                    "rounded_pts": value,
                    "written_pts": written,
                }
            )
            value = written
        self._last_pts = value
        return value

    def _mux_packet(self, jpg: bytes, pts: int):
        import av

        packet = av.packet.Packet(jpg)
        packet.stream = self._st
        packet.time_base = self._tb
        packet.pts = packet.dts = pts
        if self._timed:
            if self._pending is not None:
                self._pending.duration = pts - self._pending.pts
                self._oc.mux_one(self._pending)
            self._pending = packet
        else:
            self._oc.mux_one(packet)
        self._count += 1
        self.frames_written += 1

    def _feed_passthrough(self, jpg: bytes, ts_ns: int | None):
        self._mux_packet(jpg, self._next_pts(ts_ns))

    def _encode_frame(self, frame, pts: int):
        frame.pict_type = 0
        if self._timed:
            frame.pts = pts
            frame.time_base = self._tb
        for packet in self._st.encode(frame):
            self._oc.mux_one(packet)
        self._count += 1
        self.frames_written += 1

    def _feed_reencode(self, jpg: bytes, ts_ns: int | None):
        frames = list(_decode_jpegs([jpg]))
        if frames:
            pts = self._next_pts(ts_ns)
            for frame in frames:
                self._encode_frame(frame, pts)

    def feed(self, jpg: bytes, ts_ns: int | None = None):
        """Appends one JPEG frame, optionally with a presentation time."""
        self._feed(jpg, ts_ns)

    def _mean_step(self) -> int:
        """Returns the average PTS step used as the last frame duration."""
        last = self._last_pts or 0
        return max(1, round(last / (self._count - 1))) if self._count > 1 else 1

    def close(self) -> dict:
        """Finishes the file and returns an encoding summary."""
        if self._reencode:
            tail = list(self._st.encode(None))
            if self._timed and tail:
                # The last stts entry uses the decoder's nominal fps unless
                # replaced with the observed average step.
                tail[-1].duration = self._mean_step()
            for packet in tail:
                self._oc.mux_one(packet)
        elif self._pending is not None:
            self._pending.duration = self._mean_step()
            self._oc.mux_one(self._pending)
            self._pending = None
        self._oc.close()
        info = {
            "frames": self._count,
            "width": self._st.width,
            "height": self._st.height,
            "codec": self._st.codec_context.name,
        }
        if self._timed:
            info["pts_source"] = "timeline"
            info["pts_adjustments"] = self._pts_adjustments
        return info


def jpegs_to_mp4(
    jpegs: Iterable[bytes],
    out_path,
    *,
    fps: int = 25,
    reencode: bool = False,
) -> dict:
    """Writes a sequence of JPEG frames to an MP4 file.

    Frames are streamed; the whole sequence is never materialised.
    """
    iterator = iter(jpegs)
    first = next(iterator, None)
    if first is None:
        raise status.DataDefectError("video channel has no frames")
    writer = JpegMp4Writer(out_path, first, fps=fps, reencode=reencode)
    for jpg in iterator:
        writer.feed(jpg)
    return writer.close()
