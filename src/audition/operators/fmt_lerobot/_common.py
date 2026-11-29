# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Access to the LeRobot source view shared by the source checks.

The checks read the view by duck typing, so this package does not import
the converter package that implements it. The helpers here cover the two
dataset generations: v2.x keeps one data file and one video file per
episode, v3.0 concatenates the episodes into shared files.
"""

import pathlib
from typing import Any

from audition import protocols
from audition import status
from audition.tools import video_packets

_VIEW_API = ("read_meta", "read_column", "columns", "num_rows")


def lerobot_view(ctx: protocols.EvaluationContext, operator_id: str) -> Any:
    """Returns the LeRobot source view of an evaluation context.

    Args:
        ctx: Evaluation context of a source check.
        operator_id: Identifier of the calling operator, used in the
            message.

    Returns:
        The source view.

    Raises:
        status.InfrastructureError: If the context has no source view, the
            view belongs to another format, or it lacks the read interface.
    """
    view = ctx.source_view
    if (
        view is None
        or getattr(view, "format", None) != "lerobot"
        or not all(hasattr(view, name) for name in _VIEW_API)
    ):
        raise status.InfrastructureError(
            f"{operator_id} (lerobot variant) requires a LerobotView source "
            "view, but source_view is unavailable (input is not lerobot or "
            "the lerobot-to-mbdf converter is not installed)"
        )
    return view


def shares_data_files(view: Any) -> bool:
    """Returns whether the episode rows live in a file shared by episodes.

    Views without layout information, and views whose dataset metadata
    cannot be read, are treated as having one data file per episode.
    """
    try:
        probe = getattr(
            getattr(view, "layout", None), "shares_data_files", None
        )
    except status.DataDefectError:
        return False
    return bool(probe()) if callable(probe) else False


def video_span(view: Any, video_key: str) -> video_packets.VideoSpan:
    """Returns where the frames of the episode are stored for a video key.

    A view that knows the time span of the episode inside a shared video
    file exposes `video_segment`. A view that only exposes `video_path` is
    read as one whole file per episode.

    Args:
        view: LeRobot source view.
        video_key: Feature key of the video.

    Returns:
        The video file and the time span of the episode within it.

    Raises:
        status.DataDefectError: If the view cannot locate the video, for
            example because the episode has no metadata record.
    """
    locate = getattr(view, "video_segment", None)
    if not callable(locate):
        return video_packets.VideoSpan(
            path=pathlib.Path(view.video_path(video_key))
        )
    segment = locate(video_key)
    end_s = getattr(segment, "end_s", None)
    return video_packets.VideoSpan(
        path=pathlib.Path(segment.path),
        start_s=float(getattr(segment, "start_s", 0.0) or 0.0),
        end_s=None if end_s is None else float(end_s),
    )
