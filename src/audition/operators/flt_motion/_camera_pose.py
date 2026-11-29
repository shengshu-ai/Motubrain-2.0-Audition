# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Camera poses addressed as ``camera.<name>`` signals.

A ``camera.<name>`` signal is the extrinsic matrix of that camera in the
camera container, read as the pose of the camera in the world frame.

The extrinsic convention comes from
``quality_context.cameras.<name>.extrinsic.convention`` in the episode
metadata. ``w2c`` matrices are inverted to obtain camera-to-world poses. An
undeclared convention is treated as ``c2w``, which is the convention the
camera container stores by default.
"""

import numpy as np

from audition import protocols

CAMERA_SIGNAL_PREFIX = "camera."


def is_camera_signal(name: str) -> bool:
    """Returns whether a signal name addresses a camera pose."""
    return name.startswith(CAMERA_SIGNAL_PREFIX)


def camera_convention(view: protocols.EpisodeView, camera: str) -> str:
    """Returns the declared extrinsic convention of a camera.

    Args:
        view: Episode view whose metadata is consulted.
        camera: Camera name without the ``camera.`` prefix.

    Returns:
        The declared convention, or ``"c2w"`` when none is declared.
    """
    meta = getattr(view, "meta", None) or {}
    extrinsic = (
        (meta.get("quality_context") or {})
        .get("cameras", {})
        .get(camera, {})
        .get("extrinsic", {})
    )
    return str(extrinsic.get("convention") or "c2w")


def available(view: protocols.EpisodeView, name: str) -> bool:
    """Returns whether the camera behind a ``camera.<name>`` signal exists."""
    camera = name[len(CAMERA_SIGNAL_PREFIX) :]
    try:
        return camera in view.list_cameras()
    except Exception:  # noqa: BLE001
        # A view that cannot list its cameras has no camera pose to offer.
        return False


def load_camera_pose(view: protocols.EpisodeView, name: str) -> np.ndarray:
    """Loads the camera-to-world poses behind a ``camera.<name>`` signal.

    Args:
        view: Episode view that holds the camera container.
        name: Signal name including the ``camera.`` prefix.

    Returns:
        The poses as an array of shape [T, 4, 4]. A single static matrix is
        returned with T equal to 1.

    Raises:
        ValueError: If the camera has no extrinsics or their shape is not
            [T, 4, 4].
    """
    camera = name[len(CAMERA_SIGNAL_PREFIX) :]
    payload = view.load_camera(camera)
    extrinsic = getattr(payload, "extrinsic", None)
    if extrinsic is None:
        raise ValueError(f"camera {camera} has no extrinsics")
    matrices = np.asarray(
        extrinsic.numpy() if hasattr(extrinsic, "numpy") else extrinsic,
        dtype=np.float64,
    )
    if matrices.ndim == 2:
        matrices = matrices[None]
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(
            f"camera {camera} extrinsics must have shape [T,4,4], got "
            f"{matrices.shape}"
        )
    if camera_convention(view, camera) == "w2c":
        matrices = np.linalg.inv(matrices)
    return matrices
