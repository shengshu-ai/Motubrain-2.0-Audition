# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Conversions between rotation representations.

Two pose layouts are common. One is `[x, y, z, rot6d]`, where rot6d holds the
first two columns of the rotation matrix flattened column by column:
`[r00, r10, r20, r01, r11, r21]`. The other is `[x, y, z, qw, qx, qy, qz]`.
Operators select the parser through a layout parameter and always obtain
`(xyz[T, 3], R[T, 3, 3])`.
"""

import numpy as np

POSE_LAYOUTS = ("xyz_rot6d", "xyz_quat_wxyz", "xyz_quat_xyzw", "matrix_4x4")


def rot6d_to_rotmat(
    r6: np.ndarray, *, atol: float = 1e-4, validate: bool = True
) -> np.ndarray:
    """Converts rot6d of shape `[..., 6]` to matrices of shape `[..., 3, 3]`.

    Args:
        r6: First two columns of the rotation matrices, flattened column by
            column.
        atol: Absolute tolerance of the unit-length and orthogonality checks.
        validate: Whether to check that the two columns are orthonormal.

    Returns:
        Rotation matrices whose third column is the cross product of the
        first two.

    Raises:
        ValueError: If `validate` is set and the two columns are not of unit
            length and orthogonal within `atol`.
    """
    r6 = np.asarray(r6, dtype=np.float64)
    first, second = r6[..., 0:3], r6[..., 3:6]
    if validate:
        first_norm = np.linalg.norm(first, axis=-1)
        second_norm = np.linalg.norm(second, axis=-1)
        dot = np.sum(first * second, axis=-1)
        if not (
            np.allclose(first_norm, 1, atol=atol)
            and np.allclose(second_norm, 1, atol=atol)
            and np.allclose(dot, 0, atol=atol)
        ):
            raise ValueError(
                f"rot6d columns are not unit-orthogonal (atol={atol:g})"
            )
    third = np.cross(first, second)
    return np.stack([first, second, third], axis=-1)


def rotmat_to_rot6d(r: np.ndarray) -> np.ndarray:
    """Converts matrices of shape `[..., 3, 3]` to rot6d of shape `[..., 6]`.

    Args:
        r: Rotation matrices.

    Returns:
        The first two columns of each matrix, flattened column by column.
    """
    r = np.asarray(r, dtype=np.float64)
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def quat_wxyz_to_rotmat(q: np.ndarray, *, atol: float = 1e-3) -> np.ndarray:
    """Converts `(w, x, y, z)` quaternions to rotation matrices.

    Args:
        q: Quaternions of shape `[..., 4]` in `(w, x, y, z)` order.
        atol: Absolute tolerance of the unit-norm check.

    Returns:
        Rotation matrices of shape `[..., 3, 3]`.

    Raises:
        ValueError: If a quaternion norm is not finite or differs from 1 by
            more than `atol`.
    """
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1)
    if np.any(~np.isfinite(norm)) or not np.allclose(norm, 1, atol=atol):
        raise ValueError(f"quaternion is not unit length (atol={atol:g})")
    q = q / norm[..., None]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack(
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - w * z),
                    2 * (x * z + w * y),
                ],
                -1,
            ),
            np.stack(
                [
                    2 * (x * y + w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - w * x),
                ],
                -1,
            ),
            np.stack(
                [
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ],
                -1,
            ),
        ],
        axis=-2,
    )


def split_pose(arr: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray]:
    """Splits poses into positions and rotation matrices.

    Args:
        arr: Poses of shape `[T, D]`, or `[T, 4, 4]` for `matrix_4x4`.
        layout: One of `POSE_LAYOUTS`.

    Returns:
        A `(xyz, rotations)` pair of shapes `[T, 3]` and `[T, 3, 3]`.

    Raises:
        ValueError: If the shape does not fit the layout, the rotation part is
            invalid or the layout is unknown.
    """
    poses = np.asarray(arr, dtype=np.float64)
    if layout == "xyz_rot6d":
        if poses.ndim != 2 or poses.shape[1] < 9:
            raise ValueError(f"xyz_rot6d requires [T,>=9], got {poses.shape}")
        return poses[:, 0:3], rot6d_to_rotmat(poses[:, 3:9])
    if layout == "xyz_quat_wxyz":
        if poses.ndim != 2 or poses.shape[1] < 7:
            raise ValueError(
                f"xyz_quat_wxyz requires [T,>=7], got {poses.shape}"
            )
        return poses[:, 0:3], quat_wxyz_to_rotmat(poses[:, 3:7])
    if layout == "xyz_quat_xyzw":
        # ROS geometry_msgs order (x, y, z, w).
        if poses.ndim != 2 or poses.shape[1] < 7:
            raise ValueError(
                f"xyz_quat_xyzw requires [T,>=7], got {poses.shape}"
            )
        return poses[:, 0:3], quat_wxyz_to_rotmat(poses[:, [6, 3, 4, 5]])
    if layout == "matrix_4x4":
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError(f"matrix_4x4 requires [T,4,4], got {poses.shape}")
        return poses[:, :3, 3], poses[:, :3, :3]
    raise ValueError(f"unknown pose layout: {layout} (allowed {POSE_LAYOUTS})")


def to_legacy_pose9(arr: np.ndarray, layout: str) -> np.ndarray:
    """Converts poses of any layout to `[T, 9]`: xyz followed by rot6d.

    Args:
        arr: Poses in the given layout.
        layout: One of `POSE_LAYOUTS`.

    Returns:
        Poses of shape `[T, 9]`.

    Raises:
        ValueError: If `split_pose` rejects the input.
    """
    xyz, rotations = split_pose(arr, layout)
    return np.concatenate([xyz, rotmat_to_rot6d(rotations)], axis=1)


def geodesic_angle(r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
    """Returns the geodesic angle between paired rotations, in radians.

    The angle is `acos((trace(r_a^T r_b) - 1) / 2)`, with the cosine clipped
    to [-1, 1].

    Args:
        r_a: Rotation matrices of shape `[..., 3, 3]`.
        r_b: Rotation matrices broadcastable to `r_a`.

    Returns:
        One angle per pair of matrices.
    """
    relative = np.einsum("...ji,...jk->...ik", r_a, r_b)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))


def invert_rigid(m: np.ndarray) -> np.ndarray:
    """Inverts rigid transforms of shape `[..., 4, 4]`.

    Typical use is switching between camera-to-world and world-to-camera.

    Args:
        m: Homogeneous rigid transforms.

    Returns:
        The inverse transforms, with the same shape.
    """
    m = np.asarray(m, dtype=np.float64)
    rotation, translation = m[..., :3, :3], m[..., :3, 3]
    rotation_t = np.swapaxes(rotation, -1, -2)
    inverse = np.zeros_like(m)
    inverse[..., :3, :3] = rotation_t
    inverse[..., :3, 3] = -np.einsum(
        "...ij,...j->...i", rotation_t, translation
    )
    inverse[..., 3, 3] = 1.0
    return inverse
