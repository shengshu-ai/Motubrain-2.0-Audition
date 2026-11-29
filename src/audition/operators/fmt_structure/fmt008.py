# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-008: framing information of encoded video sources is intact.

A source check that runs before conversion. Byte accounting follows the
rules of the container: headers, padding and other non-frame data are
accounted for as the container defines, and rules for raw pixel sizes are
never applied to a compressed stream.

Two kinds of source are checked, and every problem is reported with the
reason code `FMT_VIDEO_PACKET_CORRUPTED`:

*   Packed byte sources, reported by a source view through
    `packed_video_sources()` as a list of dictionaries with the keys `name`,
    `data_size`, `sizes` and `encoding`. Problems are a missing size index,
    negative sizes, and a sum of sizes that differs from `data_size`.
*   MCAP topics bound to the `video` role, where each message is one frame
    packet. Problems are a message count in the summary index that differs
    from the number of packets read, empty packets, and an encoding
    declaration (`format`) that is missing or inconsistent.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_structure import _source
from audition.operators.fmt_structure import reasons


class EncodedVideoPacketCheck(protocols.Operator):
    """Checks packet counts, sizes and encodings of encoded video sources.

    The verdict is decided as follows:

    *   pass: every encoded video source has consistent framing information.
    *   fail: any source has a framing problem (reason
        `FMT_VIDEO_PACKET_CORRUPTED`).
    *   not applicable: the episode has no usable source view, or the source
        contains no encoded video.

    Plan parameters (see `params_spec`):
        require_size_key: Whether a per-frame size index is required: the
            size list of a packed source, or a summary message count that
            equals the number of packets read. Defaults to true.
        verify_payload_sum: Whether the accumulated packet bytes are checked
            against the stored data: the sum of sizes of a packed source, or
            the absence of empty packets in a topic. Defaults to true.
    """

    operator_id = "FMT-008"
    variant_id = "source"
    version = "0.1.0"
    supported_formats = _source.SOURCE_FORMATS
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "require_size_key": {
                    "type": "boolean",
                    "default": True,
                    "description": "require a per-frame size index "
                    "(size_key / container index)",
                },
                "verify_payload_sum": {
                    "type": "boolean",
                    "default": True,
                    "description": "check cumulative frame packet bytes "
                    "against actual data length",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that only the source view is read."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="mcap video topic frame packets",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Audits the framing information of every encoded video source.

        Args:
            ctx: Evaluation context holding the source view.

        Returns:
            A passing report when no source has a problem, or a
            `not_applicable` report when there is no usable source view or
            no encoded video source.

        Raises:
            status.DataDefectError: If any source has a framing problem.
        """
        require_size_key = bool(self.params.get("require_size_key", True))
        verify_payload_sum = bool(self.params.get("verify_payload_sum", True))
        thresholds = {
            "require_size_key": require_size_key,
            "verify_payload_sum": verify_payload_sum,
        }
        list_packed = getattr(ctx.source_view, "packed_video_sources", None)
        if callable(list_packed):
            results = [
                _check_packed_source(
                    source, require_size_key, verify_payload_sum
                )
                for source in (list_packed() or [])
            ]
        else:
            index = _source.source_index(ctx)
            if index is None:
                return _source.not_applicable(
                    "no source view; cannot check video frame packets"
                )
            results = _check_video_topics(
                index, require_size_key, verify_payload_sum
            )
        if not results:
            return _source.not_applicable(
                "input has no encoded video source; video frame packet "
                "check not applicable"
            )
        problems = [
            problem for result in results for problem in result.pop("problems")
        ]
        if problems:
            raise status.DataDefectError(
                f"{len(problems)} encoded video frame packet problems: "
                f"{sorted({problem['kind'] for problem in problems})}",
                reason_code=reasons.FMT_VIDEO_PACKET_CORRUPTED,
                observed={"problems": problems, "sources": results},
                thresholds=thresholds,
                impact={"episode_blocked": True},
                suggestion="video bitstream/index corrupted: re-export this "
                "video source from capture",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"frame packets complete for {len(results)} encoded "
            "video sources",
            observed={"sources": results},
            thresholds=thresholds,
        )


def _check_video_topics(
    index: _source.SourceIndex, require_size_key: bool, verify_payload_sum: bool
) -> list[dict[str, Any]]:
    """Audits every existing topic bound to the `video` role.

    Args:
        index: Source inventory of the episode.
        require_size_key: Whether the indexed message count must equal the
            number of packets read.
        verify_payload_sum: Whether empty packets are reported.

    Returns:
        One result per topic, ordered by topic name; see
        `_check_video_topic`.
    """
    roles = index.roles or {}
    topics = sorted(
        {
            topic
            for topic in (roles.get("video") or {}).values()
            if topic in index.sources
        }
    )
    return [
        _check_video_topic(index, topic, require_size_key, verify_payload_sum)
        for topic in topics
    ]


def _check_video_topic(
    index: _source.SourceIndex,
    topic: str,
    require_size_key: bool,
    verify_payload_sum: bool,
) -> dict[str, Any]:
    """Reads one video topic and audits its frame packets.

    Args:
        index: Source inventory of the episode; its view is read.
        topic: Topic whose messages each carry one frame packet.
        require_size_key: Whether the indexed message count must equal the
            number of packets read.
        verify_payload_sum: Whether empty packets are reported.

    Returns:
        The source name, the packet count, the payload bytes, the declared
        encodings and the list of problems found.
    """
    problems: list[dict[str, Any]] = []
    packet_count = 0
    empty_count = 0
    payload_bytes = 0
    formats: set[str] = set()
    for record in index.view.read_topic(topic):
        message = record.message
        data = getattr(message, "data", None)
        size = len(data) if data is not None else 0
        packet_count += 1
        payload_bytes += size
        if size == 0:
            empty_count += 1
        formats.add(str(getattr(message, "format", "") or ""))
    indexed = (index.sources.get(topic) or {}).get("message_count")
    if (
        require_size_key
        and indexed is not None
        and int(indexed) != packet_count
    ):
        problems.append(
            {
                "source": topic,
                "kind": "index_count_mismatch",
                "indexed": int(indexed),
                "read": packet_count,
            }
        )
    if verify_payload_sum and empty_count:
        problems.append(
            {
                "source": topic,
                "kind": "empty_packets",
                "empty_packets": empty_count,
                "packets": packet_count,
            }
        )
    if "" in formats:
        problems.append({"source": topic, "kind": "encoding_undeclared"})
    elif len(formats) > 1:
        problems.append(
            {
                "source": topic,
                "kind": "encoding_inconsistent",
                "formats": sorted(formats),
            }
        )
    return {
        "source": topic,
        "packets": packet_count,
        "payload_bytes": payload_bytes,
        "encodings": sorted(formats - {""}),
        "problems": problems,
    }


def _check_packed_source(
    source: dict[str, Any], require_size_key: bool, verify_payload_sum: bool
) -> dict[str, Any]:
    """Audits the size index of one packed byte source.

    Args:
        source: Description with the keys `name`, `data_size`, `sizes` and
            `encoding`.
        require_size_key: Whether a missing size index is a problem.
        verify_payload_sum: Whether the sum of sizes must equal `data_size`.

    Returns:
        The source name, the packet count (None without a usable size
        index), the payload bytes, the declared encoding and the list of
        problems found.
    """
    name = str(source.get("name"))
    sizes = source.get("sizes")
    data_size = source.get("data_size")
    problems: list[dict[str, Any]] = []
    if sizes is None:
        if require_size_key:
            problems.append({"source": name, "kind": "size_key_missing"})
    else:
        try:
            sizes = [int(size) for size in sizes]
        except (TypeError, ValueError):
            problems.append({"source": name, "kind": "size_key_invalid"})
            sizes = []
        negative = [position for position, size in enumerate(sizes) if size < 0]
        if negative:
            problems.append(
                {
                    "source": name,
                    "kind": "negative_sizes",
                    "frames": negative[:20],
                }
            )
        elif (
            verify_payload_sum
            and data_size is not None
            and sum(sizes) != int(data_size)
        ):
            problems.append(
                {
                    "source": name,
                    "kind": "payload_sum_mismatch",
                    "sum_sizes": sum(sizes),
                    "data_size": int(data_size),
                }
            )
    if not source.get("encoding"):
        problems.append({"source": name, "kind": "encoding_undeclared"})
    return {
        "source": name,
        "packets": len(sizes) if sizes else None,
        "payload_bytes": data_size,
        "encodings": [source.get("encoding")],
        "problems": problems,
    }
