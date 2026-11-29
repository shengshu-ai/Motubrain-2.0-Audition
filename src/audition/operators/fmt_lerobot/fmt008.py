# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-008 (LeRobot variant): packets of the encoded videos are intact.

LeRobot stores camera streams as encoded video; frame `i` of an episode
corresponds to row `i` of the episode in the Parquet data, and
`info.features[key].info` declares `video.codec` and `video.fps`. The two
dataset generations place the frames differently:

*   v2.x keeps one video file per video key and episode, so every packet
    of the file belongs to the episode;
*   v3.0 concatenates the episodes of a video key into shared files. The
    episode metadata gives the time span `[start, end)` of the episode
    inside the file, and only the packets presented in that span belong
    to the episode.

Each video is demuxed without decoding and checked by container rules;
rules for raw pixel buffers do not apply to a compressed stream:

*   the container can be read and has a video stream;
*   no packet extends past the end of the file, and the packet sizes do
    not add up to more than the file size;
*   the frame count in the container header equals the number of packets
    read;
*   the codec is declared and matches `video.codec`;
*   the number of packets of the episode equals the number of rows of the
    episode, within `frame_count_tolerance`.

The file-level rules always cover the whole file, also when the episode
owns only a part of it. A missing video file is the concern of FMT-001 and
is only recorded here.

The check runs before conversion.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_lerobot import _common
from audition.operators.fmt_lerobot import reasons
from audition.tools import video_packets


class LerobotVideoPacketCheck(protocols.Operator):
    """Checks the packet structure of the videos of a LeRobot episode.

    The check fails with `FMT_VIDEO_PACKET_CORRUPTED` when a video cannot
    be read, has packets past the end of the file, declares a frame count
    or codec that differs from the stream, or holds a number of frames for
    the episode that differs from the number of rows. It is not applicable
    when the episode has no video file to read, either because no video
    key is declared or because every file is missing. Otherwise it passes.

    Plan parameters (see `params_spec`):
        require_size_key: Whether the frame count in the container header
            must equal the number of packets read.
        verify_payload_sum: Whether the packet sizes must not add up to
            more than the file size.
        check_declared_codec: Whether the stream codec must match
            `video.codec` of `info.features`.
        frame_count_tolerance: Accepted difference between the number of
            video frames of the episode and the number of rows.
    """

    operator_id = "FMT-008"
    variant_id = "lerobot"
    version = "0.2.1"
    supported_formats = ("lerobot",)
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
                    "description": "require container header frame "
                    "count to match packets actually read",
                },
                "verify_payload_sum": {
                    "type": "boolean",
                    "default": True,
                    "description": "check cumulative packet bytes do "
                    "not exceed file size",
                },
                "check_declared_codec": {
                    "type": "boolean",
                    "default": True,
                    "description": "check video.codec declared in "
                    "info.features",
                },
                "frame_count_tolerance": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "allowed difference between video "
                    "frames and parquet rows",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check reads the source view only."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="LerobotView video paths + parquet rows; reading mp4 "
            "requires av",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Demuxes every available video of the episode and checks it.

        Args:
            ctx: Evaluation context holding the LeRobot source view.

        Returns:
            A passing report with the packet summary of each video, or a
            not-applicable report when the episode has no video file.

        Raises:
            status.DataDefectError: If a video breaks a container rule or
                its frame count differs from the row count. The reason code
                is `FMT_VIDEO_PACKET_CORRUPTED`.
            status.DependencyMissingError: If PyAV is not installed.
            status.InfrastructureError: If the context has no LeRobot
                source view.
        """
        view = _common.lerobot_view(ctx, self.operator_id)
        params = self.params
        config = {
            "require_size_key": bool(params.get("require_size_key", True)),
            "verify_payload_sum": bool(params.get("verify_payload_sum", True)),
            "check_declared_codec": bool(
                params.get("check_declared_codec", True)
            ),
            "frame_count_tolerance": int(
                params.get("frame_count_tolerance", 0) or 0
            ),
        }
        cameras = view.cameras()
        present, missing = _locate_videos(view, cameras)
        if not present:
            return reporting.OperatorReport.make(
                execution_status="not_applicable",
                reason_code=status.NOT_APPLICABLE,
                summary="no usable encoded video in this episode (no video "
                "keys declared or all files missing); frame packet check "
                "not applicable",
                evidence={
                    "declared": sorted(cameras.values()),
                    "missing": missing,
                },
            )
        rows = view.num_rows()
        results = [
            video_packets.check_video_packets(
                key, span, view.video_feature(key), rows, config
            )
            for key, span in sorted(present.items())
        ]
        problems = [
            problem for result in results for problem in result.pop("problems")
        ]
        if problems:
            kinds = sorted({problem["kind"] for problem in problems})
            raise status.DataDefectError(
                f"{len(problems)} encoded video frame packet problems: {kinds}",
                reason_code=reasons.FMT_VIDEO_PACKET_CORRUPTED,
                observed={
                    "problems": problems,
                    "sources": results,
                    "missing_videos": missing,
                    "parquet_rows": rows,
                },
                thresholds=config,
                impact={"episode_blocked": True},
                suggestion="video bitstream/index corrupted or inconsistent "
                "with parquet frame count: re-export this episode's videos "
                "from the source",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"frame packets complete for {len(results)} encoded "
            f"videos, frame-aligned with {rows} rows",
            observed={
                "sources": results,
                "missing_videos": missing,
                "parquet_rows": rows,
            },
            thresholds=config,
        )


def _locate_videos(
    view: Any, cameras: dict[str, str]
) -> tuple[dict[str, video_packets.VideoSpan], list[str]]:
    """Splits the selected video keys into readable and missing ones.

    A video counts as missing when its file does not exist, or when the
    view cannot tell where the episode is stored, for example because the
    episode has no metadata record.

    Args:
        view: LeRobot source view.
        cameras: Selected cameras, as camera name mapped to video key.

    Returns:
        The span of each video whose file exists, keyed by video key, and
        the keys of the missing videos.
    """
    present: dict[str, video_packets.VideoSpan] = {}
    missing: list[str] = []
    for key in cameras.values():
        try:
            span = _common.video_span(view, key)
        except status.DataDefectError:
            missing.append(key)
            continue
        if span.path.is_file():
            present[key] = span
        else:
            missing.append(key)
    return present, missing
