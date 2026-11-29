# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Rigid-transform helpers shared by the camera geometry operators.

Contains the lookup of the frame axis that camera extrinsics are sampled on,
shape and rigidity checks for ``[T, 4, 4]`` transform sequences, and the
resolution of a camera's mounting transform from the extrinsic semantics
declared in the episode metadata.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import status
from audition.operators.cam_geometry import reasons

# Largest accepted deviation of the last row from [0, 0, 0, 1].
LAST_ROW_ATOL = 1e-6

# Default tolerance for the orthogonality error and for |det(R) - 1|.
_RIGID_TOLERANCE = 1e-3


def extrinsic_frame_axis(
    ctx: protocols.EvaluationContext, camera: str
) -> tuple[int, str, str]:
    """Returns the frame axis that the extrinsics of a camera are sampled on.

    In a multi-rate episode the extrinsics are sampled with the video frames,
    which can be several times fewer than the state rows, so they are bound
    to the video frame axis of the camera whenever it has a video. Without a
    video they stay on the state axis.

    Args:
        ctx: Evaluation context holding the episode view.
        camera: Camera name.

    Returns:
        A tuple ``(length, mask_domain, timeline_id)``.

    Raises:
        status.DependencyMissingError: If the video decoder is not installed.
    """
    try:
        n_video_frames = int(ctx.view.video_info(camera)["n_frames"])
    except status.DependencyMissingError:
        raise
    except (status.InfrastructureError, OSError):
        n_video_frames = 0
    if n_video_frames > 0:
        return n_video_frames, "video_frame", f"video_{camera}"
    return ctx.view.frame_count(), "state_frame", "state"


def ensure_extrinsic_shape(value: Any, length: int | None = None) -> np.ndarray:
    """Returns the extrinsics as a ``[T, 4, 4]`` array.

    Args:
        value: A single ``[4, 4]`` transform or a ``[T, 4, 4]`` sequence.
        length: Expected number of frames. A single transform is repeated to
            this length; a sequence must already have it.

    Returns:
        The transforms as a float array of shape ``[T, 4, 4]``.

    Raises:
        status.DataDefectError: If the value is not a non-empty sequence of
            4x4 matrices or its length differs from `length`. The reason code
            is ``EXTRINSIC_SHAPE_INVALID``.
    """
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim == 2 and matrix.shape == (4, 4):
        if length is not None:
            matrix = np.tile(matrix[None, ...], (length, 1, 1))
        else:
            matrix = matrix[None, ...]
    if matrix.ndim != 3 or matrix.shape[1:] != (4, 4) or not len(matrix):
        raise status.DataDefectError(
            f"extrinsics must be a non-empty [T, 4, 4] matrix sequence, "
            f"got {matrix.shape}",
            reason_code=reasons.EXTRINSIC_SHAPE_INVALID,
        )
    if length is not None and len(matrix) != length:
        raise status.DataDefectError(
            f"extrinsics length ({len(matrix)}) does not match the "
            f"video/state length ({length})",
            reason_code=reasons.EXTRINSIC_SHAPE_INVALID,
        )
    return matrix


def rigid_errors(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measures how far each transform is from a rigid transform.

    Args:
        matrix: Transforms of shape ``[T, 4, 4]``.

    Returns:
        A tuple ``(valid, orthogonality_error, determinant, last_row_error)``
        of per-frame arrays. ``valid`` is true where the transform is finite,
        its rotation block is orthonormal with determinant 1 within 1e-3, and
        its last row equals ``[0, 0, 0, 1]`` within 1e-6.
    """
    rotation = matrix[:, :3, :3]
    orthogonality_error = np.linalg.norm(
        rotation.swapaxes(1, 2) @ rotation - np.eye(3), axis=(1, 2)
    )
    determinant = np.linalg.det(rotation)
    last_row_error = np.max(
        np.abs(matrix[:, 3, :] - [0.0, 0.0, 0.0, 1.0]), axis=1
    )
    finite = np.isfinite(matrix).all(axis=(1, 2))
    valid = (
        finite
        & (orthogonality_error <= _RIGID_TOLERANCE)
        & (np.abs(determinant - 1.0) <= _RIGID_TOLERANCE)
        & (last_row_error <= LAST_ROW_ATOL)
    )
    return valid, orthogonality_error, determinant, last_row_error


def to_direction(
    matrix: np.ndarray,
    semantics: dict[str, Any],
    source: str,
    target: str,
) -> np.ndarray:
    """Orients a transform so that it maps `source` to `target`.

    Args:
        matrix: Transforms of shape ``[T, 4, 4]``.
        semantics: Declaration with the ``maps_from`` and ``maps_to`` frames
            of `matrix`.
        source: Frame the result maps from.
        target: Frame the result maps to.

    Returns:
        `matrix` when it is already declared as `source` to `target`, or its
        inverse when it is declared the other way round.

    Raises:
        status.EvidenceInsufficientError: If the declared frames are not the
            requested pair.
    """
    maps_from = semantics.get("maps_from")
    maps_to = semantics.get("maps_to")
    if maps_from == source and maps_to == target:
        return matrix
    if maps_from == target and maps_to == source:
        return np.linalg.inv(matrix)
    raise status.EvidenceInsufficientError(
        f"cannot resolve the declared extrinsics direction "
        f"({maps_from} -> {maps_to}) into "
        f"{source} -> {target}",
        observed={"semantics": semantics, "requested": f"{source} -> {target}"},
    )


def mounting_transform(
    ctx: protocols.EvaluationContext,
    name: str,
    matrix: np.ndarray,
    context: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolves the mounting transform ``T_parent_camera`` of a camera.

    When the extrinsics are declared directly between the mount parent and
    the camera they are only re-oriented. Otherwise they are taken to be
    relative to ``world`` and composed with the pose signal of the parent
    frame declared under ``quality_context.frame_poses`` in the metadata.

    Args:
        ctx: Evaluation context holding the episode view.
        name: Camera name.
        matrix: Camera extrinsics of shape ``[T, 4, 4]``.
        context: Camera entry of ``quality_context.cameras`` in the metadata.
        options: Per-camera plan options. ``parent_frame`` and ``child_frame``
            override the frames declared in `context`.

    Returns:
        A tuple ``(mount, provenance)`` with the ``[T, 4, 4]`` mounting
        transforms and a description of the frames they were resolved from.

    Raises:
        status.EvidenceInsufficientError: If the frames, the direction of the
            extrinsics or a valid parent pose cannot be determined.
        status.DataDefectError: If the parent pose signal is not a sequence
            of 4x4 matrices with one entry per extrinsic frame.
    """
    options = options or {}
    semantics = context.get("extrinsic", {})
    parent = options.get("parent_frame") or semantics.get("mount_parent_frame")
    child = options.get("child_frame") or context.get("optical_frame")
    if not child:
        endpoints = (semantics.get("maps_from"), semantics.get("maps_to"))
        child = name if name in endpoints else None

    if not parent or not child:
        raise status.EvidenceInsufficientError(
            f"camera {name} lacks explicit mount parent/optical frames: "
            f"parent={parent}, child={child}",
            observed={"camera": name, "parent": parent, "child": child},
        )

    provenance = {
        "parent_frame": parent,
        "child_frame": child,
        "direction": "T_parent_camera",
    }
    if {semantics.get("maps_from"), semantics.get("maps_to")} == {
        parent,
        child,
    }:
        return to_direction(matrix, semantics, child, parent), provenance

    world_camera = to_direction(matrix, semantics, child, "world")
    parent_pose, pose_context = _parent_pose(ctx, parent, len(matrix))
    world_parent = to_direction(parent_pose, pose_context, parent, "world")
    provenance.update(pose_context)
    mount = np.linalg.inv(world_parent) @ world_camera
    return mount, provenance


def _parent_pose(
    ctx: protocols.EvaluationContext, parent: str, length: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Loads the pose sequence of a mount parent frame.

    Args:
        ctx: Evaluation context holding the episode view.
        parent: Name of the parent frame.
        length: Number of extrinsic frames the pose must cover.

    Returns:
        A tuple ``(pose, pose_context)`` with the ``[T, 4, 4]`` poses and
        their declaration from ``quality_context.frame_poses``.

    Raises:
        status.EvidenceInsufficientError: If the view, the declaration or the
            signal is missing, or the poses are not rigid transforms.
        status.DataDefectError: If the signal does not have the shape
            ``[length, 4, 4]``.
    """
    if ctx.view is None:
        raise status.EvidenceInsufficientError(
            "no data view to resolve the parent frame pose"
        )

    frame_poses = (
        (ctx.view.meta or {}).get("quality_context", {}).get("frame_poses", {})
    )
    pose_context = frame_poses.get(parent)
    if not pose_context:
        raise status.EvidenceInsufficientError(
            f"missing pose context metadata for parent frame {parent}",
            observed={"parent": parent},
        )

    signal_name = pose_context.get("key", f"frame_pose.{parent}")
    if signal_name not in ctx.view.list_signals():
        raise status.EvidenceInsufficientError(
            f"parent frame signal {signal_name} not found in the dataset",
            observed={"signal": signal_name},
        )

    raw_pose = np.asarray(
        ctx.view.load_signal(signal_name).numpy(), dtype=float
    )
    pose = ensure_extrinsic_shape(raw_pose, length)
    if not rigid_errors(pose)[0].all():
        raise status.EvidenceInsufficientError(
            f"pose of parent frame {parent} is not a valid rigid transform"
        )
    return pose, pose_context
