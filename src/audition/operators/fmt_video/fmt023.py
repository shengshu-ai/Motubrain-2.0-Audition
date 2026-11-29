# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-023: end-of-stream consistency of the converted video targets.

A conversion writes one video target per camera. A target that ends before
its declared frame count, or targets that reach the end of the stream at
different frames, mean that the batches of the conversion graph went out of
step. The check decodes each target video to the end of the stream and
compares the result with the declared length:

*   The declared length is taken from
    ``ctx.conversion.mapping["timelines"]["<timeline_prefix><camera>"]``,
    the length of the video timeline written by the converter. When that is
    missing, the frame count in the stream header of the video is used.
*   A target whose decoded frame count differs from the declared length,
    because it is truncated or too long, is a defect
    (``FMT_GRAPH_TARGET_MISMATCH``). So is a target that decodes to no
    frames.
*   Targets without any declared length are driven by the end of the stream
    alone and must all decode to the same number of frames.
"""

import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as mbdf_view
from audition.operators.fmt_video import _media
from audition.operators.fmt_video import reasons


class VideoGraphEofConsistencyAudit(protocols.Operator):
    """Checks that every video target ends at its declared frame count.

    The verdict is ``pass`` when each target decodes to its declared length
    within ``tolerance_frames`` and the targets without a declared length
    agree with each other. A deviating or empty target is a data defect
    (``FMT_GRAPH_TARGET_MISMATCH``), and a missing video is a data defect
    with ``MISSING_REQUIRED_ASSET``. The check has no warning outcome.

    Plan parameters (see `params_spec`):
        cameras: Cameras whose target videos are checked. Required.
        timeline_prefix: Prefix of the video timeline ids in the conversion
            mapping.
        tolerance_frames: Allowed difference between decoded and declared
            frame count.
    """

    operator_id = "FMT-023"
    variant_id = "mbdf"
    version = "0.2.0"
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
                "timeline_prefix": {
                    "type": "string",
                    "default": "video_",
                    "description": "video timeline id prefix in the mapping",
                },
                "tolerance_frames": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": (
                        "allowed deviation of decoded frames from the "
                        "declared length"
                    ),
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
                "decodes output videos frame by frame (av) and compares "
                "with the length declared in the conversion mapping"
            ),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decodes each target video and compares it with its declaration.

        Args:
            ctx: Evaluation context holding the converted episode view and
                the conversion report.

        Returns:
            A passing report with the declared and decoded frame count of
            each target.

        Raises:
            status.InfrastructureError: If ``cameras`` is not configured or
                the context has no view.
            status.DependencyMissingError: If PyAV is not installed.
            status.DataDefectError: If a target deviates from its declared
                length or the undeclared targets disagree
                (``FMT_GRAPH_TARGET_MISMATCH``), or a video is missing
                (``MISSING_REQUIRED_ASSET``).
        """
        cameras = _media.required_cameras(self.params, self.operator_id)
        view = _media.require_view(ctx, self.operator_id)
        tolerance = int(self.params.get("tolerance_frames", 0))
        prefix = self.params.get("timeline_prefix", "video_")
        timelines = _conversion_timelines(ctx)
        targets = {
            camera: _audit_target(
                view,
                _media.resolve_video(view, camera),
                timelines.get(f"{prefix}{camera}"),
            )
            for camera in cameras
        }
        mismatched = sorted(
            camera
            for camera, target in targets.items()
            if target["decoded"] == 0
            or (
                target["declared"] is not None
                and abs(target["decoded"] - target["declared"]) > tolerance
            )
        )
        undeclared = {
            camera: target["decoded"]
            for camera, target in targets.items()
            if target["declared"] is None
        }
        eof_diverged = len(set(undeclared.values())) > 1
        thresholds = {"tolerance_frames": tolerance}
        if mismatched or eof_diverged:
            frame_counts = ", ".join(
                f"{camera}: {target['decoded']}/{target['declared']}"
                for camera, target in targets.items()
            )
            raise status.DataDefectError(
                f"video targets reach EOF at a different frame count "
                f"(decoded/declared): {frame_counts}",
                reason_code=reasons.FMT_GRAPH_TARGET_MISMATCH,
                observed={
                    "targets": targets,
                    "mismatched": mismatched,
                    "eof_diverged": sorted(undeclared) if eof_diverged else [],
                },
                thresholds=thresholds,
                impact={"affected_cameras": mismatched or sorted(undeclared)},
                suggestion="video truncated or off its declared timeline: "
                "re-convert and verify the encoder output is complete",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"{len(cameras)} video targets all reach EOF at the "
                "declared frame count"
            ),
            observed={"targets": targets},
            thresholds=thresholds,
        )


def _audit_target(
    view: protocols.EpisodeView, path: pathlib.Path, timeline: Any
) -> dict[str, Any]:
    """Decodes one target video and looks up its declared length.

    Args:
        view: Episode view that may have already decoded the target.
        path: Path of the target video.
        timeline: Entry of the video timeline in the conversion mapping, or
            None when the mapping has none.

    Returns:
        A dict with ``declared`` (declared frame count or None),
        ``declared_source`` (``"conversion.mapping"``, ``"header"`` or
        None), ``decoded`` (decoded frame count), ``error`` (error that
        stopped decoding, or None) and ``path``.

    Raises:
        status.DependencyMissingError: If PyAV is not installed.
    """
    declared = _declared_length(timeline)
    source = "conversion.mapping"
    if declared is None:
        source = "header"
        try:
            declared = _media.probe(path)["header_frames"] or None
        except _media.MediaReadError:
            declared = None
        if declared is None:
            source = None
    cached_count = (
        view.cached_video_frame_count(path)
        if isinstance(view, mbdf_view.MbdfView)
        else None
    )
    decoded, error = (
        (cached_count, None)
        if cached_count is not None
        else _media.decode_count(path)
    )
    return {
        "declared": declared,
        "declared_source": source,
        "decoded": decoded,
        "error": error,
        "path": str(path),
    }


def _conversion_timelines(ctx: protocols.EvaluationContext) -> dict[str, Any]:
    """Returns the timelines of the conversion mapping, or an empty dict."""
    conversion = ctx.conversion
    mapping = (
        getattr(conversion, "mapping", None) if conversion is not None else None
    )
    timelines = mapping.get("timelines") if isinstance(mapping, dict) else None
    return timelines if isinstance(timelines, dict) else {}


def _declared_length(timeline: Any) -> int | None:
    """Reads the frame count from a timeline entry of the mapping.

    The entry may be the length itself, a sequence of timestamps, or a
    mapping with an integer ``length``. Anything else, including a boolean,
    declares no length.
    """
    if isinstance(timeline, bool):
        return None
    if isinstance(timeline, int):
        return timeline
    if isinstance(timeline, (list, tuple)):
        return len(timeline)
    if isinstance(timeline, dict) and isinstance(timeline.get("length"), int):
        return timeline["length"]
    return None
