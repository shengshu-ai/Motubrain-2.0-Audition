# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Packet-level checks shared by whole-file and segmented video formats."""

import dataclasses
import functools
import pathlib
from typing import Any

from audition import status


@dataclasses.dataclass(frozen=True)
class VideoSpan:
    """Location of the frames of one episode inside a video file.

    Attributes:
        path: Video file that holds the frames.
        start_s: Start of the episode within the file, in seconds.
        end_s: End of the episode within the file (exclusive), in seconds,
            or None when the whole file belongs to the episode.
    """

    path: pathlib.Path
    start_s: float = 0.0
    end_s: float | None = None

    @property
    def is_whole_file(self) -> bool:
        """Whether the episode occupies the entire video file."""
        return self.end_s is None

    @property
    def is_empty(self) -> bool:
        """Whether the span covers no time at all."""
        return self.end_s is not None and self.end_s <= self.start_s


# Decoders may report the name of an implementation, such as libdav1d,
# instead of the name of the codec.
_CODEC_ALIASES = {
    "libdav1d": "av1",
    "libaom-av1": "av1",
    "av1": "av1",
    "h264": "h264",
    "libx264": "h264",
    "hevc": "hevc",
    "h265": "hevc",
    "libx265": "hevc",
}
_MAX_ERROR_LENGTH = 200
# Episodes that share a video file are checked one after another, so the
# scan of a file is kept for the next episode. A handful of entries covers
# the cameras of one dataset.
_SCAN_CACHE_SIZE = 16


@dataclasses.dataclass(frozen=True)
class _PacketScan:
    """Facts gathered by demuxing the first video stream of a file.

    Attributes:
        file_size: Size of the file in bytes.
        has_video_stream: Whether the container has a video stream.
        codec: Codec name reported by the stream, if any.
        indexed_frames: Frame count declared in the container header, or
            zero when the header does not declare one.
        frame_rate: Frame rate reported by the stream, if any.
        packet_times: Presentation time in seconds of every non-empty
            packet, in file order; None for a packet without a timestamp.
        payload_bytes: Sum of the packet sizes.
        packets_past_eof: Number of packets that extend past the file end.
        error: Description of the error that ended the scan, if any.
    """

    file_size: int
    has_video_stream: bool = True
    codec: str | None = None
    indexed_frames: int = 0
    frame_rate: float | None = None
    packet_times: tuple[float | None, ...] = ()
    payload_bytes: int = 0
    packets_past_eof: int = 0
    error: str | None = None

    @property
    def packets(self) -> int:
        """Number of non-empty packets read from the file."""
        return len(self.packet_times)


def _normalized_codec(name: str | None) -> str | None:
    """Maps a codec or decoder name to the canonical codec name."""
    if not name:
        return None
    lowered = str(name).lower()
    return _CODEC_ALIASES.get(lowered, lowered)


def _require_av() -> Any:
    """Imports and returns the `av` module.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    try:
        import av
    except ImportError as exc:
        raise status.DependencyMissingError(
            f"FMT-008 requires PyAV to read mp4 "
            f"(pip install ss-audition): {exc}"
        ) from exc
    return av


@functools.lru_cache(maxsize=_SCAN_CACHE_SIZE)
def _scan_packets(path: str, file_size: int, modified_ns: int) -> _PacketScan:
    """Demuxes the first video stream of a file without decoding it.

    The result is cached. The size and the modification time are arguments
    so that a cached scan is not reused after the file has changed.

    Args:
        path: Video file.
        file_size: Size of the file in bytes.
        modified_ns: Modification time of the file in nanoseconds. It is
            not read; it only tells cache entries apart.

    Returns:
        The facts gathered up to the end of the file or up to the first
        read error, which is then described in `error`.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    av = _require_av()
    facts: dict[str, Any] = {}
    times: list[float | None] = []
    payload_bytes = 0
    packets_past_eof = 0
    try:
        with av.open(path) as container:
            if not container.streams.video:
                return _PacketScan(file_size=file_size, has_video_stream=False)
            stream = container.streams.video[0]
            context = stream.codec_context
            rate = stream.average_rate or stream.guessed_rate
            facts = {
                "codec": context.name if context else None,
                "indexed_frames": int(stream.frames or 0),
                "frame_rate": float(rate) if rate else None,
            }
            for packet in container.demux(stream):
                if not packet.size:
                    continue
                stamp = packet.pts if packet.pts is not None else packet.dts
                times.append(
                    None if stamp is None else float(stamp * stream.time_base)
                )
                payload_bytes += packet.size
                position = packet.pos if packet.pos is not None else -1
                if position >= 0 and position + packet.size > file_size:
                    packets_past_eof += 1
    # PyAV raises many demuxing error types.
    except Exception as exc:  # noqa: BLE001
        facts["error"] = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_LENGTH]
    return _PacketScan(
        file_size=file_size,
        packet_times=tuple(times),
        payload_bytes=payload_bytes,
        packets_past_eof=packets_past_eof,
        **facts,
    )


def _episode_packets(
    scan: _PacketScan, span: VideoSpan, declared_fps: Any
) -> int:
    """Counts the packets that belong to the episode.

    In a shared file the episode owns the packets presented in
    `[start, end)`. The bounds in the episode metadata are sums of
    durations and may differ from the packet timestamps by rounding, so
    both bounds are moved back by half a frame period; the converter cuts
    the episode out with the same rule.

    Args:
        scan: Packet scan of the video file.
        span: Time span of the episode within the file.
        declared_fps: Frame rate declared in `info.features`, used when the
            stream reports none.

    Returns:
        The number of packets of the episode; all packets when the whole
        file belongs to the episode.
    """
    if span.end_s is None:
        return scan.packets
    rate = scan.frame_rate or _positive_float(declared_fps)
    tolerance = 0.5 / rate if rate else 0.0
    start = span.start_s - tolerance
    end = span.end_s - tolerance
    return sum(
        1
        for time in scan.packet_times
        if time is not None and start <= time < end
    )


def _positive_float(value: Any) -> float | None:
    """Returns `value` as a positive float, or None when it is not one."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def check_video_packets(
    key: str,
    span: VideoSpan,
    feature: dict[str, Any],
    rows: int | None,
    config: dict[str, Any],
    *,
    axis_label: str = "parquet_rows",
) -> dict[str, Any]:
    """Checks one video against the container rules and the row count.

    Args:
        key: Video key, used to label the findings.
        span: Video file and the time span of the episode within it.
        feature: Declared video properties from `info.features`.
        rows: Expected frames on the reference axis, when available.
        axis_label: Evidence key for the reference length.
        config: Resolved parameters of the operator.

    Returns:
        A summary of the video with a `problems` list. For an episode that
        owns only part of the file, the summary also has a `segment` entry
        with the time span and the number of packets inside it.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    path = span.path
    stat = path.stat()
    scan = _scan_packets(str(path), stat.st_size, stat.st_mtime_ns)
    problems = _container_problems(key, scan, config)
    episode_packets = _episode_packets(scan, span, feature.get("video.fps"))
    declared_codec = feature.get("video.codec")
    if not problems:
        if not scan.codec:
            problems.append({"source": key, "kind": "encoding_undeclared"})
        elif (
            config["check_declared_codec"]
            and declared_codec
            and _normalized_codec(declared_codec)
            != _normalized_codec(scan.codec)
        ):
            problems.append(
                {
                    "source": key,
                    "kind": "codec_mismatch",
                    "declared": declared_codec,
                    "actual": scan.codec,
                }
            )
        if (
            rows is not None
            and abs(episode_packets - rows) > config["frame_count_tolerance"]
        ):
            problems.append(
                {
                    "source": key,
                    "kind": "frame_count_mismatch",
                    "video_frames": episode_packets,
                    axis_label: rows,
                }
            )
    result: dict[str, Any] = {
        "source": key,
        "path": path.name,
        "packets": scan.packets,
        "payload_bytes": scan.payload_bytes,
        "file_size": scan.file_size,
        "codec": scan.codec,
        "declared_codec": declared_codec,
        "problems": problems,
    }
    if not span.is_whole_file:
        result["segment"] = {
            "start_s": span.start_s,
            "end_s": span.end_s,
            "packets": episode_packets,
        }
    return result


def _container_problems(
    key: str, scan: _PacketScan, config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Returns the file-level findings of a packet scan.

    Args:
        key: Video key, used to label the findings.
        scan: Packet scan of the video file.
        config: Resolved parameters of the operator.

    Returns:
        The findings in the order they are checked. The header frame count
        is only compared when nothing else is wrong, because a damaged
        file makes the comparison meaningless.
    """
    problems: list[dict[str, Any]] = []
    if not scan.has_video_stream:
        problems.append({"source": key, "kind": "no_video_stream"})
    if scan.error:
        problems.append(
            {"source": key, "kind": "container_unreadable", "error": scan.error}
        )
    if scan.packets_past_eof:
        problems.append(
            {
                "source": key,
                "kind": "packet_overrun",
                "packets_past_eof": scan.packets_past_eof,
                "file_size": scan.file_size,
            }
        )
    if config["verify_payload_sum"] and scan.payload_bytes > scan.file_size:
        problems.append(
            {
                "source": key,
                "kind": "payload_sum_mismatch",
                "sum_sizes": scan.payload_bytes,
                "file_size": scan.file_size,
            }
        )
    if (
        config["require_size_key"]
        and scan.indexed_frames
        and scan.indexed_frames != scan.packets
        and not problems
    ):
        problems.append(
            {
                "source": key,
                "kind": "index_count_mismatch",
                "indexed": scan.indexed_frames,
                "read": scan.packets,
            }
        )
    return problems
