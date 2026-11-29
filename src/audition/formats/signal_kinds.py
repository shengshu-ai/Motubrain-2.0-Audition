# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Semantic kinds a converter may attach to a signal.

A kind states what the columns of a signal mean, independent of how the
dataset names the signal. Converters record it in `meta.json` under
`signal_specs.<name>.kind`; the automatic profile uses it to bind checks to
signals.
"""

POSE = "pose"  # [x, y, z, qx, qy, qz, qw]
POSE_ROT6D = "pose_rot6d"  # xyz followed by the first two rotation columns
POSITION = "position"  # [x, y, z]
QUATERNION = "quaternion"  # [qx, qy, qz, qw]
JOINT_POSITION = "joint_position"
JOINT_VELOCITY = "joint_velocity"
JOINT_EFFORT = "joint_effort"
GRIPPER = "gripper"
ACTION = "action"
STATE_VECTOR = "state_vector"
IMU_ACCELERATION = "imu_acceleration"
IMU_ANGULAR_VELOCITY = "imu_angular_velocity"
OTHER = "other"

ALL = (
    POSE,
    POSE_ROT6D,
    POSITION,
    QUATERNION,
    JOINT_POSITION,
    JOINT_VELOCITY,
    JOINT_EFFORT,
    GRIPPER,
    ACTION,
    STATE_VECTOR,
    IMU_ACCELERATION,
    IMU_ANGULAR_VELOCITY,
    OTHER,
)
