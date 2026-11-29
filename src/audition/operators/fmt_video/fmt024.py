# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-024: uniqueness, non-emptiness and frame alignment of video artifacts.

A conversion must write exactly one video per camera, no video may be
empty, and all videos of an episode must have the same number of frames.
The check audits the conversion output without decoding: it reads the frame
count from the stream header and falls back to counting non-empty packets
when the header omits it.

*   Each camera must have exactly one video named ``<camera>.mp4``; file
    names are matched exactly. When ``video_dirs`` is set, only videos in
    those directories count, because an episode may also hold bitrate or
    size variants of the same video in sibling directories, and those are
    not duplicates.
*   The video entries in the artifact list of the conversion report must
    not repeat and must not be zero bytes long.
*   Each video must have at least one frame, and the frame counts of all
    videos must not differ by more than ``max_frame_diff``.

All defects share the reason code ``FMT_VIDEO_ARTIFACT_ZERO_FRAMES``;
``observed["problems"][n]["kind"]`` tells them apart.
"""

import collections
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_video import _media
from audition.operators.fmt_video import reasons


class VideoArtifactFrameAlignmentAudit(protocols.Operator):
    """Checks that each camera has one non-empty, frame-aligned video.

    The verdict is ``pass`` when every camera has exactly one video with at
    least one frame, the artifact list has no duplicate or empty video
    entry, and the frame counts differ by at most ``max_frame_diff``. Any
    violation is a data defect (``FMT_VIDEO_ARTIFACT_ZERO_FRAMES``). When
    the only problem is that videos are missing, the evidence is
    insufficient instead (``MISSING_REQUIRED_ASSET``), which results in a
    warning.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose videos are checked. Required.
        max_frame_diff: Allowed spread of the frame counts; 0 requires
            strict alignment.
        video_dirs: Directories, relative to the episode root, whose videos
            are audited; ``""`` is the root. Empty means any directory.
    """

    operator_id = "FMT-024"
    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["cameras"],
            "properties": {
                "cameras": _media.cameras_spec(),
                "max_frame_diff": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "allowed frame-count spread across videos "
                    "(default 0: exact alignment)",
                },
                "video_dirs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "only audit videos in these directories "
                    "(relative to the MBDF root, '' is the root); "
                    "empty = any directory",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the camera videos and the conversion report."""
        cameras = tuple(self.params.get("cameras") or ())
        return protocols.AssetRequirements(
            videos=cameras,
            conversion_report=True,
            note=(
                "reads output video header frame counts (av) and the "
                "conversion report artifacts"
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Audits the video artifacts of the configured cameras.

        Args:
            ctx: Evaluation context holding the converted episode view and
                the conversion report.

        Returns:
            A passing report with the frame count and the video paths of
            each camera.

        Raises:
            status.InfrastructureError: If ``cameras`` is not configured or
                the context has no view.
            status.DependencyMissingError: If PyAV is not installed.
            status.DataDefectError: If a video is duplicated, empty or
                misaligned, or the artifact list is inconsistent. The reason
                code is ``FMT_VIDEO_ARTIFACT_ZERO_FRAMES``.
            status.EvidenceInsufficientError: If the only problem is that
                videos are missing. The reason code is
                ``MISSING_REQUIRED_ASSET``.
        """
        cameras = _media.required_cameras(self.params, self.operator_id)
        view = _media.require_view(ctx, self.operator_id)
        max_diff = int(self.params.get("max_frame_diff", 0))
        video_dirs = self.params.get("video_dirs") or []
        allowed_dirs = (
            {_normalize_dir(directory) for directory in video_dirs}
            if video_dirs
            else None
        )
        problems: list[dict[str, str]] = []
        frame_counts: dict[str, int] = {}
        videos: dict[str, list[str]] = {}
        for camera in cameras:
            relative_paths = sorted(_media.camera_videos(view, camera))
            if allowed_dirs is not None:
                relative_paths = [
                    relative_path
                    for relative_path in relative_paths
                    if _normalize_dir(pathlib.Path(relative_path).parent)
                    in allowed_dirs
                ]
            videos[camera] = relative_paths
            if not relative_paths:
                problems.append(
                    _media.problem(
                        camera, "missing_video", f"{camera}.mp4 not found"
                    )
                )
                continue
            if len(relative_paths) > 1:
                problems.append(
                    _media.problem(
                        camera,
                        "duplicate_video",
                        f"multiple videos with the same name: {relative_paths}",
                    )
                )
            frames, defect = _count_frames(
                pathlib.Path(view.uri) / relative_paths[0]
            )
            if defect is not None:
                problems.append(_media.problem(camera, "zero_frames", defect))
            frame_counts[camera] = frames
        problems.extend(_artifact_problems(ctx, cameras))
        nonzero = {
            camera: frames
            for camera, frames in frame_counts.items()
            if frames > 0
        }
        spread = max(nonzero.values()) - min(nonzero.values()) if nonzero else 0
        if len(nonzero) > 1 and spread > max_diff:
            problems.append(
                _media.problem(
                    ",".join(sorted(nonzero)),
                    "frame_count_misaligned",
                    f"frame counts {nonzero} spread {spread} > {max_diff}",
                )
            )
        thresholds = {"max_frame_diff": max_diff}
        observed = {
            "frame_counts": frame_counts,
            "videos": videos,
            "frame_spread": spread,
        }
        if problems:
            kinds = sorted({entry["kind"] for entry in problems})
            only_missing = kinds == ["missing_video"]
            error_class = (
                status.EvidenceInsufficientError
                if only_missing
                else status.DataDefectError
            )
            raise error_class(
                f"video artifacts invalid ({', '.join(kinds)}): "
                f"frame counts {frame_counts}",
                reason_code=status.MISSING_REQUIRED_ASSET
                if only_missing
                else reasons.FMT_VIDEO_ARTIFACT_ZERO_FRAMES,
                observed={"problems": problems, **observed},
                thresholds=thresholds,
                impact={"episode_blocked": True},
                suggestion=(
                    "re-convert so each camera has exactly one non-empty "
                    "video and frame counts match"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"{len(cameras)} video artifacts are unique, non-empty and "
                f"frame-aligned ({spread} ≤ {max_diff})"
            ),
            observed=observed,
            thresholds=thresholds,
        )


def _normalize_dir(directory: str | pathlib.Path) -> str:
    """Normalises a relative directory, writing the root as ``""``."""
    normalized = str(pathlib.Path(directory))
    return "" if normalized == "." else normalized


def _count_frames(path: pathlib.Path) -> tuple[int, str | None]:
    """Reads the frame count of a video without decoding it.

    Args:
        path: Path of the video file.

    Returns:
        The frame count and, when the video has no frames or cannot be
        read, a description of the defect. An unreadable video counts as
        zero frames.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    try:
        info = _media.probe(path)
    except _media.MediaReadError as exc:
        return 0, f"video unreadable (counted as 0 frames): {exc}"
    frames = info["header_frames"] or info["packets"]
    if frames == 0:
        return 0, "video has 0 frames"
    return frames, None


def _artifact_problems(
    ctx: protocols.EvaluationContext, cameras: list[str]
) -> list[dict[str, str]]:
    """Finds duplicate and empty video entries in the artifact list.

    Args:
        ctx: Evaluation context holding the conversion report.
        cameras: Cameras whose ``<camera>.mp4`` entries are inspected.

    Returns:
        One problem for each path listed more than once and one for each
        path recorded with a size of zero bytes. Empty when the conversion
        report has no artifact list.
    """
    conversion = ctx.conversion
    artifacts = (
        getattr(conversion, "artifacts", None)
        if conversion is not None
        else None
    )
    if not isinstance(artifacts, list):
        return []
    wanted = set(cameras)
    paths = []
    empty_paths = set()
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        path = pathlib.Path(str(artifact.get("path", "")))
        if path.suffix != ".mp4" or path.stem not in wanted:
            continue
        paths.append(str(artifact["path"]))
        if artifact.get("size") == 0:
            empty_paths.add(str(artifact["path"]))
    problems = [
        _media.problem(
            pathlib.Path(path).stem,
            "duplicate_artifact",
            f"duplicate conversion manifest entry: {path}",
        )
        for path, count in collections.Counter(paths).items()
        if count > 1
    ]
    problems.extend(
        _media.problem(
            pathlib.Path(path).stem,
            "empty_artifact",
            f"conversion manifest records 0 bytes: {path}",
        )
        for path in sorted(empty_paths)
    )
    return problems
