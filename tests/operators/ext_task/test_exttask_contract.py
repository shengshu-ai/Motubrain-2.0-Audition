# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests of the task and sample validity operators.

Covers entry-point registration, class metadata and that the reports pass
the framework validation.
"""

from importlib import metadata
import pathlib
from typing import Any

import numpy as np
import pytest

from audition import protocols
from audition.operators.ext_task import ext020
from audition.operators.ext_task import ext022
from tests.operators.ext_task import exttask_helpers as helpers

EXPECTED = {
    "ext020": (ext020.TaskTextContractCheck, "EXT-020"),
    "ext022": (ext022.IdleBoundaryCheck, "EXT-022"),
}


def test_entry_points_registered() -> None:
    registered = {
        entry_point.name: entry_point
        for entry_point in metadata.entry_points(group="audition.operators")
        if entry_point.value.startswith("audition.operators.ext_task.")
    }
    assert set(registered) == set(EXPECTED)
    for name, (operator_class, operator_id) in EXPECTED.items():
        assert (
            registered[name].load() is operator_class
            and operator_class.operator_id == operator_id
        )
        assert operator_class.stage == "post_convert"
        assert operator_class.scope == "episode"
        assert operator_class.supported_formats == ("mbdf",)


@pytest.mark.parametrize(
    ("operator_class", "params", "arm"),
    [
        (ext020.TaskTextContractCheck, {}, None),
        (
            ext022.IdleBoundaryCheck,
            {"signals": ["arm"]},
            helpers.ramp(30, 2, 28),
        ),
        (
            ext022.IdleBoundaryCheck,
            {"signals": ["arm"]},
            helpers.ramp(30, 10, 20),
        ),
        (ext022.IdleBoundaryCheck, {"signals": ["arm"]}, np.zeros((30, 2))),
    ],
)
def test_reports_validate(
    tmp_path: pathlib.Path,
    operator_class: type[protocols.Operator],
    params: dict[str, Any],
    arm: np.ndarray | None,
) -> None:
    episode = helpers.build_episode(
        tmp_path, n_frames=30, signals={"arm": arm} if arm is not None else None
    )
    report = helpers.run(operator_class, episode, params)
    assert report.validate() == []
