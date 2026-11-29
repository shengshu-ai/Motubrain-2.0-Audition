# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Sensor clock and structured numeric field extraction for MCAP messages."""

import numpy as np
import pytest

from audition.converters.mcap import messages
from audition.formats import signal_kinds


@pytest.mark.parametrize(
    "payload",
    [
        {"timestamp": {"seconds": 2, "nanos": 37}},
        {"header": {"stamp": {"sec": 2, "nanosec": 37}}},
    ],
)
def test_sensor_clock_normalizes_foxglove_and_ros_headers(payload):
    assert messages.header_stamp_ns(payload) == 2_000_000_037


def test_missing_sensor_stamp_does_not_become_zero():
    assert messages.header_stamp_ns({"header": {"stamp": {"sec": 0}}}) is None


def test_structured_and_ragged_fields_keep_paths_and_component_names():
    payload = {
        "orientation": {"x": 0, "y": 0, "z": 0.5, "w": 0.5},
        "scales": {"horizontal": 2.0, "vertical": 3.0},
        "samples": [[1.0, 2.0], [3.0]],
        "empty": [],
        "header": {"stamp": {"sec": 1, "nanosec": 0}},
    }
    leaves = {leaf.path: leaf for leaf in messages.numeric_leaves(payload)}
    assert set(leaves) == {
        ("orientation",),
        ("scales",),
        ("samples", 0),
        ("samples", 1),
    }
    assert leaves["orientation",].kind == signal_kinds.QUATERNION
    assert leaves["scales",].names == ("horizontal", "vertical")
    np.testing.assert_equal(leaves["samples", 0].value, [1.0, 2.0])
    np.testing.assert_equal(leaves["samples", 1].value, [3.0])
