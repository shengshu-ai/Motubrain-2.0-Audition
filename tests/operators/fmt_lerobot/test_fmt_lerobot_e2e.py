# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""End-to-end tests: one `inspect` run over a synthetic LeRobot dataset.

The LeRobot source checks, the LeRobot to MBDF conversion and checks of the
converted episode run in one chain. The plugins are installed through fake
entry points, so the tests see a fixed set whatever else is installed.
"""

import pathlib

import pytest

import audition
from audition import reporting
from audition.converters.lerobot import lerobot_fixtures as fixtures
from audition.quality import plan as plan_lib
from audition.tools import testing
from tests.operators.fmt_lerobot import helpers

SOURCE_INSTANCES = ("ext-050", "fmt-001", "fmt-006", "fmt-008", "fmt-010")
POST_INSTANCES = ("flt-001", "cam-001", "fmt-011", "fmt-024")
POST_OPS = {
    "flt001": ("audition.operators.flt_assets.check", "AssetIntegrityCheck"),
    "cam001": (
        "audition.operators.cam_intrinsics.check",
        "CameraIntrinsicValidityCheck",
    ),
    "fmt011": (
        "audition.operators.fmt_timeline.fmt011",
        "MultiSourceCommonTimeRangeCheck",
    ),
    "fmt024": (
        "audition.operators.fmt_video.fmt024",
        "VideoArtifactFrameAlignmentAudit",
    ),
}
# The MBDF variant of FMT-010 shares its operator id with the LeRobot
# variant; plans that name a variant explicitly need both installed.
MBDF_FMT010 = {
    "fmt010": (
        "audition.operators.fmt_timeline.fmt010",
        "TimestampMonotonicityCheck",
    )
}
OPS = [
    "EXT-050",
    "FMT-001",
    "FMT-006",
    "FMT-008",
    "FMT-010",
    "FLT-001",
    "CAM-001",
    "FMT-011",
    "FMT-024",
]
PARAMS = {
    "FMT-001": {"required_sources": ["data", "video", "observation.state"]},
    "FLT-001": {
        "required_signals": ["observation.state", "action"],
        "required_videos": ["head_rgb.mp4"],
    },
    "CAM-001": {"cameras": ["head_rgb"]},
    "FMT-011": {"master_stream": "state"},
    "FMT-024": {"cameras": ["head_rgb"]},
}


@pytest.fixture
def plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installs the LeRobot checks, the converter and the MBDF checks."""
    testing.install_fake_entry_points(
        monkeypatch,
        operators={**POST_OPS, **helpers.LEROBOT_OPS},
        converters=helpers.LEROBOT_CONVERTER,
    )


@pytest.fixture
def plugins_with_both_fmt010(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installs the plugins plus the MBDF variant of FMT-010."""
    testing.install_fake_entry_points(
        monkeypatch,
        operators={**POST_OPS, **helpers.LEROBOT_OPS, **MBDF_FMT010},
        converters=helpers.LEROBOT_CONVERTER,
    )


def _by_instance(
    episode: reporting.EpisodeReport,
) -> dict[str, reporting.OperatorReport]:
    return {report.instance_id: report for report in episode.operators}


def _fmt010_plan(
    plan_id: str, variants: dict[str, str]
) -> plan_lib.InspectionPlan:
    """Builds a plan of FMT-010 instances, one per `instance id: variant`."""
    return plan_lib.InspectionPlan(
        plan_id=plan_id,
        version="1",
        purpose="unspecified",
        operators=[
            plan_lib.PlannedOperator(
                instance_id=instance_id,
                operator_id="FMT-010",
                variant=variant,
            )
            for instance_id, variant in variants.items()
        ],
    )


@pytest.mark.usefixtures("plugins")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_inspect_lerobot_full_chain(
    tmp_path: pathlib.Path, version: str
) -> None:
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, n_episodes=2
    )
    report = audition.inspect(
        str(root),
        format="lerobot",
        ops=OPS,
        params=PARAMS,
        convert_params={
            "lerobot": {"calibration": fixtures.SAMPLE_CALIBRATION}
        },
        cache_dir=str(tmp_path / "cache"),
    )
    assert len(report.episodes) == 2 and report.report_complete
    for episode in report.episodes:
        assert episode.conversion.execution_status == "completed"
        assert episode.conversion.converter["converter_id"] == (
            "lerobot-to-mbdf"
        )
        reports = _by_instance(episode)
        assert set(reports) >= {operator.lower() for operator in OPS}
        for instance in SOURCE_INSTANCES:
            assert reports[instance].verdict == "pass", (
                instance,
                reports[instance].summary,
            )
        for instance in POST_INSTANCES:
            assert reports[instance].execution_status == "completed", (
                instance,
                reports[instance].summary,
            )
            assert reports[instance].verdict == "pass", (
                instance,
                reports[instance].summary,
            )
    assert report.summary["overall_status"] == "pass"
    document = report.to_json_dict()
    conversion = document["episodes"][0]["conversion"]
    assert conversion["execution_status"] == "completed"


@pytest.mark.usefixtures("plugins")
def test_inspect_v3_episodes_are_checked_separately(
    tmp_path: pathlib.Path,
) -> None:
    # The episodes share one data file and one video file. A defect in the
    # metadata of one episode must not leak into the verdicts of the other.
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version="v3.0", n_episodes=3
    )
    helpers.edit_v3_episode_records(root, 1, {"length": 7})
    report = audition.inspect(
        str(root),
        format="lerobot",
        ops=["FMT-006", "FMT-008"],
        cache_dir=str(tmp_path / "cache"),
    )
    assert [episode.episode_id for episode in report.episodes] == [
        "episode_000000",
        "episode_000001",
        "episode_000002",
    ]
    verdicts = [
        {
            instance: operator.verdict
            for instance, operator in _by_instance(episode).items()
        }
        for episode in report.episodes
    ]
    assert verdicts == [
        {"fmt-006": "pass", "fmt-008": "pass"},
        {"fmt-006": "fail", "fmt-008": "pass"},
        {"fmt-006": "pass", "fmt-008": "pass"},
    ]


@pytest.mark.usefixtures("plugins")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_inspect_without_calibration_gates_camera(
    tmp_path: pathlib.Path, version: str
) -> None:
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
    report = audition.inspect(
        str(root), format="lerobot", ops=OPS, params=PARAMS
    )
    reports = _by_instance(report.episodes[0])
    assert reports["cam-001"].execution_status == "completed"
    assert reports["cam-001"].verdict == "warn"
    assert reports["cam-001"].evidence["verification_performed"] is False
    assert reports["cam-001"].evidence["acceptance_status"] == "incomplete"
    assert reports["fmt-010"].verdict == "pass"


@pytest.mark.usefixtures("plugins")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_pre_convert_fail_breaks_circuit(
    tmp_path: pathlib.Path, version: str
) -> None:
    # A truncated Parquet file fails EXT-050 with quarantine, which stops
    # the chain before the checks of the converted episode.
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, truncate_parquet=True
    )
    report = audition.inspect(
        str(root), format="lerobot", ops=["EXT-050", "FLT-001"]
    )
    reports = _by_instance(report.episodes[0])
    assert reports["ext-050"].verdict == "fail"
    assert reports["ext-050"].disposition == "quarantine"
    assert reports["flt-001"].execution_status == "skipped"
    assert report.summary["overall_status"] == "fail"


@pytest.mark.usefixtures("plugins")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_conversion_failure_structured(
    tmp_path: pathlib.Path, version: str
) -> None:
    # A conversion that fails, here on a column that does not exist, yields
    # a structured conversion report and skips the later checks.
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
    report = audition.inspect(
        str(root),
        format="lerobot",
        ops=["FMT-010", "FLT-001"],
        convert_params={"lerobot": {"state_columns": ["nope"]}},
    )
    episode = report.episodes[0]
    assert episode.conversion.execution_status == "error"
    assert episode.conversion.error["kind"] == "data_defect"
    reports = _by_instance(episode)
    # The source check runs before the conversion and is unaffected.
    assert reports["fmt-010"].verdict == "pass"
    assert reports["flt-001"].execution_status == "skipped"


@pytest.mark.usefixtures("plugins_with_both_fmt010")
def test_same_operator_id_pre_and_post_via_explicit_variant(
    tmp_path: pathlib.Path,
) -> None:
    # Both variants of FMT-010 in one plan: the LeRobot variant before the
    # conversion and the MBDF variant after it, told apart by `variant`.
    root = fixtures.make_lerobot_dataset(tmp_path / "ds")
    report = audition.inspect(
        str(root),
        format="lerobot",
        plan=_fmt010_plan(
            "lerobot-e2e",
            {"fmt-010-src": "lerobot", "fmt-010-mbdf": "mbdf"},
        ),
    )
    reports = _by_instance(report.episodes[0])
    # The reports do not carry the variant id; the thresholds only the
    # LeRobot variant records tell the two apart.
    assert reports["fmt-010-src"].verdict == "pass"
    assert reports["fmt-010-src"].thresholds["timestamp_column"] == "timestamp"
    assert reports["fmt-010-mbdf"].verdict == "pass"
    assert "timestamp_column" not in reports["fmt-010-mbdf"].thresholds


@pytest.mark.usefixtures("plugins_with_both_fmt010")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_variant_selected_by_input_format_without_explicit_variant(
    tmp_path: pathlib.Path, version: str
) -> None:
    # With several variants of one operator id installed and no variant
    # named in the plan, the input format selects the LeRobot variant.
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, with_video=False
    )
    report = audition.inspect(str(root), format="lerobot", ops=["FMT-010"])
    operator = next(
        operator
        for operator in report.episodes[0].operators
        if operator.operator_id == "FMT-010"
    )
    assert operator.execution_status == "completed"
    assert operator.verdict == "pass"


@pytest.mark.usefixtures("plugins_with_both_fmt010")
@pytest.mark.parametrize("version", helpers.VERSIONS)
def test_timestamp_defect_seen_pre_and_post(
    tmp_path: pathlib.Path, version: str
) -> None:
    # A timestamp that goes backwards is seen by the LeRobot variant, which
    # reads the Parquet data directly, and fails the episode.
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, ts_backward=4
    )
    report = audition.inspect(
        str(root),
        format="lerobot",
        plan=_fmt010_plan("p", {"fmt-010-src": "lerobot"}),
    )
    operator = _by_instance(report.episodes[0])["fmt-010-src"]
    assert operator.verdict == "fail"
    assert operator.reason_code == "FMT_TIMESTAMP_NON_MONOTONIC"
