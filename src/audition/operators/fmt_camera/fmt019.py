# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-019: constructibility of camera extrinsics and timeline coverage.

Decides whether per-frame extrinsics on a reference timeline can be built
from what the converter wrote for each camera:

- the extrinsics must have the shape ``(4, 4)`` or ``(T, 4, 4)`` with
  ``T >= 1``, otherwise ``FMT_EXTRINSIC_INVALID_SHAPE``;
- missing extrinsics are ``MISSING_REQUIRED_ASSET``;
- the target frame count comes from the reference timeline. With
  ``reference_timeline="video"`` that is ``timestamps/video_<camera>.json``,
  falling back to the frame count of the video; any other value names
  ``timestamps/<id>.json``;
- the extrinsics are then matched to the target, in this order:

  1. ``T`` equals the target frame count: ``per_frame``;
  2. ``T == 1`` and ``allow_broadcast_static``: ``broadcast_static``;
  3. a timeline of length ``T`` exists (through a mapping, ``state`` or the
     timelines of the manifest) and overlaps the reference timeline in time:
     ``mapped``, since nearest-timestamp resampling always yields the target
     frame count;

  otherwise ``FMT_EXTRINSIC_TIME_MISMATCH``;
- an unavailable reference timeline gives a warn with
  ``FMT_REFERENCE_TIMELINE_UNAVAILABLE``; a corrupt reference timeline file
  fails with the same code.
"""

import copy
import dataclasses
import logging
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_camera import _common

_LOGGER = logging.getLogger(__name__)

FMT_EXTRINSIC_TIME_MISMATCH = "FMT_EXTRINSIC_TIME_MISMATCH"
FMT_EXTRINSIC_INVALID_SHAPE = "FMT_EXTRINSIC_INVALID_SHAPE"
FMT_REFERENCE_TIMELINE_UNAVAILABLE = "FMT_REFERENCE_TIMELINE_UNAVAILABLE"

_DEFAULT_REFERENCE_TIMELINE = "video"


@dataclasses.dataclass(frozen=True)
class _Reference:
    """Reference timeline that the extrinsics of a camera must cover.

    Attributes:
        timeline_id: Identifier of the reference timeline.
        frames: Target frame count, or None when it cannot be determined.
        source: ``"timestamps"``, ``"video_info"`` or ``"unavailable"``.
        timestamps: Timestamps in nanoseconds when read from a timeline file.
    """

    timeline_id: str
    frames: int | None
    source: str
    timestamps: list[int] | None


def _load_timestamps(
    view: protocols.EpisodeView, timeline_id: str
) -> list[int] | None:
    """Loads the nanosecond timestamps of a timeline.

    Args:
        view: Episode view.
        timeline_id: Identifier of the timeline.

    Returns:
        The timestamps, or None when the timeline file does not exist.

    Raises:
        status.DependencyMissingError: If a required dependency is not
            installed.
        status.DataDefectError: If the file exists but is corrupt. The reason
            code is ``FMT_REFERENCE_TIMELINE_UNAVAILABLE``.
    """
    try:
        payload = view.load_timestamps(timeline_id)
    except status.DependencyMissingError:
        raise
    except status.InfrastructureError:
        return None
    except (ValueError, OSError) as exc:
        # A JSON decoding error is a ValueError.
        raise _corrupt_timeline(timeline_id, exc) from exc
    timestamps = (
        payload.get("timestamp_ns") if isinstance(payload, dict) else None
    )
    if not isinstance(timestamps, list) or not all(
        isinstance(value, int) for value in timestamps
    ):
        raise _corrupt_timeline(
            timeline_id, "timestamp_ns is missing or not a list of integers"
        )
    return timestamps


def _corrupt_timeline(
    timeline_id: str, cause: object
) -> status.DataDefectError:
    """Builds the data defect for a corrupt timeline file."""
    return status.DataDefectError(
        f"timeline {timeline_id} is corrupt: {cause}",
        reason_code=FMT_REFERENCE_TIMELINE_UNAVAILABLE,
        observed={"timeline_id": timeline_id, "error": str(cause)},
        suggestion="re-export timestamps/*.json",
    )


def _load_manifest(view: protocols.EpisodeView) -> dict[str, Any]:
    """Loads ``quality_manifest.json``, or an empty dict when unusable.

    The manifest is only used to discover candidate timelines, so a missing
    or corrupt manifest simply means there are no candidates.
    """
    try:
        manifest = view.load_json("quality_manifest.json")
    except status.DependencyMissingError:
        raise
    # Views are plugins, so any failure only means there are no candidates.
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "quality_manifest.json unreadable; skipped", exc_info=True
        )
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _load_mapping(
    view: protocols.EpisodeView, mapping_id: str
) -> dict[str, Any] | None:
    """Loads a timeline mapping, or None when it is missing or corrupt.

    Mappings are only hints for candidate timelines; a defective mapping is
    not judged here.
    """
    try:
        mapping = view.load_mapping(mapping_id)
    except status.DependencyMissingError:
        raise
    # Views are plugins, so any failure only means there is no hint.
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "mapping %s unreadable; skipped", mapping_id, exc_info=True
        )
        return None
    return mapping if isinstance(mapping, dict) else None


def _extrinsic_frames(array: Any) -> tuple[int, bool] | None:
    """Returns the frame count of an extrinsic array and whether it is static.

    Returns:
        A tuple ``(frames, static)``, or None when the array is not numeric
        or not of shape ``(4, 4)`` or ``(T, 4, 4)`` with ``T >= 1``.
    """
    if array is not None and array.shape == (4, 4):
        return 1, True
    if (
        array is not None
        and array.ndim == 3
        and array.shape[1:] == (4, 4)
        and array.shape[0] >= 1
    ):
        return int(array.shape[0]), array.shape[0] == 1
    return None


class ExtrinsicConstructibilityCheck(protocols.Operator):
    """Checks that camera extrinsics can cover the reference timeline.

    The extrinsics of every configured camera must be ``(4, 4)`` or
    ``(T, 4, 4)`` and must match the frame count of the reference timeline
    directly, by broadcasting a static transform, or by mapping from another
    timeline of length ``T`` that overlaps the reference in time.

    The check passes when all cameras can be built. It fails when a camera,
    its calibration payload or its extrinsics are missing, the shape is
    wrong, the extrinsics cannot be aligned with the reference timeline, or
    the reference timeline file is corrupt; the first failing camera decides
    the reason code and all failing cameras are listed. The verdict is warn
    when the reference timeline of a camera is unavailable.

    Plan parameters (see `params_spec`):
        cameras: Cameras to check. Required, at least one.
        reference_timeline: ``"video"`` for the video timeline of each
            camera, or the identifier of a timeline shared by all cameras.
        allow_broadcast_static: Whether a single transform may be repeated
            for every reference frame.
    """

    operator_id = "FMT-019"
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
                "cameras": copy.deepcopy(_common.CAMERAS_SPEC),
                "reference_timeline": {
                    "type": "string",
                    "default": _DEFAULT_REFERENCE_TIMELINE,
                },
                "allow_broadcast_static": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the cameras and the calibration modality this reads."""
        return protocols.AssetRequirements(
            cameras=tuple(self.params.get("cameras") or ()),
            modalities=(protocols.MODALITY_CAMERA_CALIBRATION,),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Matches the extrinsics of every camera to its reference timeline.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the construction mode of each camera.

        Raises:
            status.InfrastructureError: If the context has no episode view.
            status.DependencyMissingError: If a required dependency is not
                installed.
            status.DataDefectError: If a camera or its extrinsics are missing
                or malformed, the extrinsics cannot be aligned with the
                reference timeline, or a timeline file is corrupt.
            status.EvidenceInsufficientError: If the reference timeline of a
                camera is unavailable.
        """
        view = _common.require_view(ctx)
        cameras = _common.require_cameras(self.params, view)
        allow_broadcast = bool(self.params.get("allow_broadcast_static", True))
        manifest: dict[str, Any] | None = None

        details: dict[str, Any] = {}
        failures: dict[str, dict[str, Any]] = {}
        unavailable: dict[str, dict[str, Any]] = {}
        for camera in cameras:
            payload = _common.load_camera(view, camera)
            if payload.extrinsic is None:
                failures[camera] = {
                    "reason_code": status.MISSING_REQUIRED_ASSET,
                    "extrinsic": None,
                }
                continue
            array, shape = _common.as_array(payload.extrinsic)
            frames = _extrinsic_frames(array)
            if frames is None:
                failures[camera] = {
                    "reason_code": FMT_EXTRINSIC_INVALID_SHAPE,
                    "shape": shape,
                }
                continue
            n_extrinsic, static = frames

            reference = self._reference(view, camera)
            info: dict[str, Any] = {
                "shape": shape,
                "extrinsic_frames": n_extrinsic,
                "reference_timeline_id": reference.timeline_id,
                "reference_source": reference.source,
                "target_frames": reference.frames,
            }
            if reference.frames is None:
                unavailable[camera] = info
                continue
            if n_extrinsic == reference.frames:
                info["mode"] = "per_frame"
            elif static and allow_broadcast:
                info["mode"] = "broadcast_static"
            else:
                if manifest is None:
                    manifest = _load_manifest(view)
                # A static transform has no timeline of its own to map from.
                mapped_axis = (
                    None
                    if static
                    else _find_extrinsic_axis(
                        view, manifest, reference, n_extrinsic
                    )
                )
                if mapped_axis is not None and mapped_axis[1]:
                    info["mode"] = "mapped"
                    info["extrinsic_timeline_id"] = mapped_axis[0]
                else:
                    info["reason_code"] = FMT_EXTRINSIC_TIME_MISMATCH
                    info["allow_broadcast_static"] = allow_broadcast
                    if mapped_axis is not None:
                        info["extrinsic_timeline_id"] = mapped_axis[0]
                        info["time_overlap"] = False
                    failures[camera] = info
                    continue
            details[camera] = info

        if failures:
            raise self._failure_error(failures, len(cameras), allow_broadcast)
        if unavailable:
            raise status.EvidenceInsufficientError(
                "reference timeline unavailable for cameras "
                f"{list(unavailable)}; "
                "cannot confirm extrinsics time coverage",
                reason_code=FMT_REFERENCE_TIMELINE_UNAVAILABLE,
                observed={"cameras": unavailable},
                suggestion=(
                    "provide timestamps/<reference>.json or a video, "
                    "or adjust reference_timeline"
                ),
            )

        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary=(
                f"{len(cameras)} camera extrinsics can be built and cover "
                "the reference timeline"
            ),
            observed={
                camera: {
                    "mode": entry["mode"],
                    "extrinsic_frames": entry["extrinsic_frames"],
                    "target_frames": entry["target_frames"],
                }
                for camera, entry in details.items()
            },
            thresholds={"allow_broadcast_static": allow_broadcast},
            details={"cameras": details},
        )

    def _reference(
        self, view: protocols.EpisodeView, camera: str
    ) -> _Reference:
        """Resolves the reference timeline of a camera.

        The timeline file is preferred. For the ``"video"`` reference the
        frame count of the video is the fallback when the file is absent.

        Args:
            view: Episode view.
            camera: Camera name.

        Returns:
            The reference timeline; its frame count is None when neither
            source is available.

        Raises:
            status.DependencyMissingError: If the video decoder is not
                installed.
            status.DataDefectError: If the timeline file is corrupt.
        """
        configured = (
            self.params.get("reference_timeline", _DEFAULT_REFERENCE_TIMELINE)
            or _DEFAULT_REFERENCE_TIMELINE
        )
        uses_video = configured == _DEFAULT_REFERENCE_TIMELINE
        timeline_id = f"video_{camera}" if uses_video else configured
        timestamps = _load_timestamps(view, timeline_id)
        if timestamps is not None:
            return _Reference(
                timeline_id, len(timestamps), "timestamps", timestamps
            )
        if uses_video:
            try:
                info = view.video_info(camera)
            except status.DependencyMissingError:
                raise
            except (status.InfrastructureError, OSError, ValueError):
                info = None
            n_frames = None
            if isinstance(info, dict):
                n_frames = info.get("n_frames")
            elif info is not None:
                n_frames = getattr(info, "n_frames", None)
            if isinstance(n_frames, int) and n_frames > 0:
                return _Reference(timeline_id, n_frames, "video_info", None)
        return _Reference(timeline_id, None, "unavailable", None)

    def _failure_error(
        self,
        failures: dict[str, dict[str, Any]],
        n_cameras: int,
        allow_broadcast: bool,
    ) -> status.DataDefectError:
        """Builds the data defect for cameras whose extrinsics cannot be built.

        Args:
            failures: Failure entry per camera, in check order. The first
                entry supplies the reason code and the message.
            n_cameras: Number of configured cameras.
            allow_broadcast: Value of `allow_broadcast_static`.

        Returns:
            The exception to raise.
        """
        first_camera, first = next(iter(failures.items()))
        code = first["reason_code"]
        if code == status.MISSING_REQUIRED_ASSET:
            message = f"camera {first_camera} has no extrinsics"
            suggestion = "converter must emit extrinsics or static calibration"
        elif code == FMT_EXTRINSIC_INVALID_SHAPE:
            message = (
                f"camera {first_camera} extrinsics must have shape (4,4) or "
                f"(T,4,4), got {first.get('shape')}"
            )
            suggestion = "fix converter extrinsics output to [4,4] or [T,4,4]"
        else:
            message = (
                f"camera {first_camera} extrinsics "
                f"({first.get('extrinsic_frames')} frames) "
                "cannot be aligned by broadcast/mapping to reference timeline "
                f"{first.get('reference_timeline_id')}"
                f" ({first.get('target_frames')} frames)"
            )
            suggestion = (
                "check the extrinsics timeline against the reference axis "
                "(frames/time span), or allow static broadcast"
            )
        return status.DataDefectError(
            message,
            reason_code=code,
            observed={"cameras": failures},
            thresholds={
                "shapes": ["4x4", "Tx4x4"],
                "reference_timeline": self.params.get(
                    "reference_timeline", _DEFAULT_REFERENCE_TIMELINE
                ),
                "allow_broadcast_static": allow_broadcast,
            },
            impact={
                "affected_cameras": len(failures),
                "total_cameras": n_cameras,
                "ratio": len(failures) / n_cameras,
            },
            suggestion=suggestion,
        )


def _find_extrinsic_axis(
    view: protocols.EpisodeView,
    manifest: dict[str, Any],
    reference: _Reference,
    n_extrinsic: int,
) -> tuple[str, bool] | None:
    """Finds a timeline that the extrinsics may be sampled on.

    Candidates are, in order: the other end of every mapping that involves
    the reference timeline (those listed in the manifest and
    ``<reference>_to_state``), the ``state`` timeline, and the timelines
    listed in the manifest. The first candidate with exactly `n_extrinsic`
    timestamps is chosen.

    Args:
        view: Episode view.
        manifest: Quality manifest, possibly empty.
        reference: Reference timeline of the camera.
        n_extrinsic: Number of extrinsic frames.

    Returns:
        A tuple ``(timeline_id, overlaps)`` where ``overlaps`` tells whether
        the timeline overlaps the reference timeline in time (assumed true
        when the reference has no timestamps), or None when no candidate has
        the right length.
    """
    reference_id = reference.timeline_id
    candidates: list[str] = []
    for mapping_id in list(manifest.get("mappings") or []) + [
        f"{reference_id}_to_state"
    ]:
        if not isinstance(mapping_id, str):
            continue
        mapping = _load_mapping(view, mapping_id)
        if mapping is None:
            continue
        source = mapping.get("source_axis")
        target = mapping.get("target_axis")
        if source == reference_id and isinstance(target, str):
            candidates.append(target)
        elif target == reference_id and isinstance(source, str):
            candidates.append(source)
    candidates.append("state")
    timelines = manifest.get("timelines")
    if isinstance(timelines, dict):
        candidates.extend(key for key in timelines if isinstance(key, str))

    seen: set[str] = set()
    for axis in candidates:
        if axis in seen or axis == reference_id:
            continue
        seen.add(axis)
        timestamps = _load_timestamps(view, axis)
        if (
            timestamps is None
            or len(timestamps) != n_extrinsic
            or not timestamps
        ):
            continue
        overlaps = True
        if reference.timestamps:
            overlaps = not (
                max(timestamps) < min(reference.timestamps)
                or max(reference.timestamps) < min(timestamps)
            )
        return axis, overlaps
    return None
