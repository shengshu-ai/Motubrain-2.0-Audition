# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the rotation, run-length and robust statistics helpers."""

import numpy as np
import pytest

from audition.mathutils import rotations
from audition.mathutils import runs
from audition.mathutils import stats


def _rz(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_rot6d_roundtrip() -> None:
    rotation = _rz(0.7)
    rot6d = rotations.rotmat_to_rot6d(rotation)
    assert np.allclose(rotations.rot6d_to_rotmat(rot6d), rotation)


def test_rot6d_rejects_non_orthonormal() -> None:
    with pytest.raises(ValueError):
        rotations.rot6d_to_rotmat(np.array([1.0, 0, 0, 1.0, 0, 0]))


def test_quat_matches_rz() -> None:
    theta = 0.9
    quat = np.array([np.cos(theta / 2), 0, 0, np.sin(theta / 2)])
    assert np.allclose(rotations.quat_wxyz_to_rotmat(quat), _rz(theta))
    with pytest.raises(ValueError):
        rotations.quat_wxyz_to_rotmat(np.array([2.0, 0, 0, 0]))


def test_split_pose_layouts_agree() -> None:
    theta = np.linspace(0, 1, 5)
    quat = np.stack(
        [np.cos(theta / 2), 0 * theta, 0 * theta, np.sin(theta / 2)], 1
    )
    xyz = np.arange(15.0).reshape(5, 3)
    quat_pose = np.concatenate([xyz, quat], 1)
    a_xyz, a_rot = rotations.split_pose(quat_pose, "xyz_quat_wxyz")
    pose9 = rotations.to_legacy_pose9(quat_pose, "xyz_quat_wxyz")
    b_xyz, b_rot = rotations.split_pose(pose9, "xyz_rot6d")
    assert np.allclose(a_xyz, b_xyz) and np.allclose(a_rot, b_rot)
    matrices = np.tile(np.eye(4), (5, 1, 1))
    matrices[:, :3, :3], matrices[:, :3, 3] = a_rot, xyz
    c_xyz, c_rot = rotations.split_pose(matrices, "matrix_4x4")
    assert np.allclose(c_xyz, xyz) and np.allclose(c_rot, a_rot)
    assert np.allclose(rotations.geodesic_angle(a_rot[:-1], a_rot[1:]), 0.25)
    with pytest.raises(ValueError):
        rotations.split_pose(np.zeros((5, 4)), "xyz_quat_wxyz")


def test_invert_rigid() -> None:
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = _rz(0.3), [1, 2, 3]
    assert np.allclose(rotations.invert_rigid(transform) @ transform, np.eye(4))


def test_runs_and_rle() -> None:
    mask = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    assert runs.true_runs(mask) == [(1, 3), (4, 5), (7, 8)]
    assert runs.bool_to_rle(mask) == [[1, 2], [4, 4], [7, 7]]
    assert np.array_equal(runs.rle_to_bool(runs.bool_to_rle(mask), 8), mask)
    assert runs.true_runs(np.zeros(0, bool)) == []
    assert runs.drop_short_runs(mask, 2).tolist() == [0, 1, 1, 0, 0, 0, 0, 0]


def test_stats() -> None:
    scores = stats.robust_z(np.array([1.0, 1, 1, 1, 10]))
    assert scores[-1] > 1e6 and scores[0] == 0
    assert stats.nearest_rank_percentile(np.arange(1, 101), 99) == 99
    with pytest.raises(ValueError):
        stats.nearest_rank_percentile(np.array([]), 50)


def test_split_pose_xyz_quat_xyzw_matches_wxyz() -> None:
    wxyz = np.array([[1.0, 2.0, 3.0, np.cos(0.3), 0.0, 0.0, np.sin(0.3)]])
    xyzw = wxyz[:, [0, 1, 2, 4, 5, 6, 3]]
    xyz_a, rot_a = rotations.split_pose(wxyz, "xyz_quat_wxyz")
    xyz_b, rot_b = rotations.split_pose(xyzw, "xyz_quat_xyzw")
    assert np.allclose(xyz_a, xyz_b) and np.allclose(rot_a, rot_b)
