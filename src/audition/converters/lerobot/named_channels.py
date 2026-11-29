# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Recognise explicitly named robot channels in packed observation vectors."""

from collections.abc import Iterator
import re

from audition.formats import signal_kinds

_POSE_COLUMNS = ("x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21")


def groups(
    column: str, names: list[str]
) -> Iterator[tuple[str, str, list[int]]]:
    """Yields names, kinds and ordered indices for complete channel groups."""
    if (
        column not in ("observation.state", "observation.eef")
        or not all(isinstance(n, str) for n in names)
        or len(set(names)) != len(names)
    ):
        return
    index = {label: i for i, label in enumerate(names)}
    if column == "observation.eef":
        for label in names:
            if label.endswith("_x"):
                arm = label.removesuffix("_x")
                fields = [f"{arm}_{component}" for component in _POSE_COLUMNS]
                if all(field in index for field in fields):
                    yield (
                        arm,
                        signal_kinds.POSE_ROT6D,
                        [index[field] for field in fields],
                    )
        return
    joints: dict[str, list[tuple[int, int]]] = {}
    for label, i in index.items():
        if label.endswith("_gripper"):
            yield label, signal_kinds.GRIPPER, [i]
        match = re.fullmatch(r"(.+)_joint_(\d+)", label)
        if match:
            joints.setdefault(match[1], []).append((int(match[2]), i))
    for group, indices in joints.items():
        yield (
            f"{group}_joints",
            signal_kinds.JOINT_POSITION,
            [i for _, i in sorted(indices)],
        )
