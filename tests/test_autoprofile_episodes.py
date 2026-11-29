# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Episode-local automatic profiles at the public inspection boundary."""

import pytest

import audition
from audition import status
from audition.tools import testing


@pytest.mark.parametrize(("bad_first", "workers"), [(False, 1), (True, 2)])
def test_mixed_calibration_is_order_independent(tmp_path, bad_first, workers):
    bad = testing.make_mbdf_episode(
        tmp_path / ("a" if bad_first else "b"),
        episode_id="bad",
        cameras={"cam": {"intrinsic": [[-100, 0, 0], [0, 100, 0], [0, 0, 1]]}},
    )
    testing.make_mbdf_episode(
        tmp_path / ("b" if bad_first else "a"), episode_id="absent", cameras={}
    )
    report = audition.inspect(str(tmp_path), mode="filter", workers=workers)
    cameras = {
        episode.episode_id: next(
            row for row in episode.operators if row.operator_id == "CAM-001"
        )
        for episode in report.episodes
    }
    assert cameras["bad"].verdict == "fail"
    assert cameras["bad"].resolved_params["cameras"] == ["cam"]
    assert cameras["absent"].execution_status == "not_applicable"
    assert audition.suggest_profile(str(bad))["params"]["CAM-001"] == {
        "cameras": ["cam"]
    }
    with pytest.raises(status.PlanResolutionError, match="different profiles"):
        audition.suggest_profile(str(tmp_path))


def test_unreadable_inventory_is_reported_for_its_episode(tmp_path):
    broken = testing.make_mbdf_episode(tmp_path / "a", episode_id="broken")
    (broken / "camera.pt").write_bytes(b"incomplete camera payload")
    testing.make_mbdf_episode(tmp_path / "b", episode_id="healthy", cameras={})
    report = audition.inspect(str(tmp_path), mode="filter")
    errors = [
        (episode.episode_id, row)
        for episode in report.episodes
        for row in episode.operators
        if row.reason_code == status.AUTO_PROFILE_FAILED
    ]
    assert len(errors) == 1
    episode_id, error = errors[0]
    assert episode_id == "broken"
    assert error.execution_status == "error"
    assert error.validate() == []
