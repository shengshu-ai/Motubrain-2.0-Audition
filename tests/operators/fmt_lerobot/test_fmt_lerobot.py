# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Unit tests for the LeRobot source checks.

Each operator is called directly, so failures and warnings surface as
exceptions. Tests that hold for both dataset generations run against a
v2.1 dataset and a v3.0 dataset through the `version` fixture; tests named
`v3` cover what only shared files can exhibit.
"""

import json
import pathlib
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from audition import protocols
from audition import status
from audition.converters.lerobot import lerobot_fixtures as fixtures
from audition.converters.lerobot import view as view_lib
from audition.operators.fmt_lerobot import ext050
from audition.operators.fmt_lerobot import fmt001
from audition.operators.fmt_lerobot import fmt006
from audition.operators.fmt_lerobot import fmt008
from audition.operators.fmt_lerobot import fmt010
from audition.operators.fmt_lerobot import reasons
from audition.tools import testing
from tests.operators.fmt_lerobot import helpers

ALL = [
    (ext050.LerobotContainerIntegrityCheck, {}),
    (fmt001.LerobotSourceMatchCheck, {"required_sources": ["data"]}),
    (fmt006.LerobotLengthShapeCheck, {}),
    (fmt008.LerobotVideoPacketCheck, {}),
    (fmt010.LerobotTimestampMonotonicityCheck, {}),
]


@pytest.mark.parametrize("cls,params", ALL)
def test_contract(
    cls: type[protocols.Operator], params: dict[str, Any]
) -> None:
    testing.assert_valid_operator(cls, params)
    assert cls.variant_id == "lerobot"
    assert cls.supported_formats == ("lerobot",)
    assert cls.stage == "pre_convert" and cls.scope == "episode"


@pytest.mark.parametrize("cls,params", ALL)
def test_no_source_view_is_infrastructure(
    cls: type[protocols.Operator], params: dict[str, Any]
) -> None:
    with pytest.raises(status.InfrastructureError):
        cls(params).evaluate(protocols.EvaluationContext(params=params))


@pytest.fixture(params=helpers.VERSIONS)
def version(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def good(tmp_path: pathlib.Path, version: str) -> pathlib.Path:
    return fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, n_frames=12
    )


@pytest.fixture
def shared(tmp_path: pathlib.Path) -> pathlib.Path:
    """A v3.0 dataset of three episodes that share their files."""
    return fixtures.make_lerobot_dataset(
        tmp_path / "shared", version="v3.0", n_episodes=3, n_frames=12
    )


def _set_info(root: pathlib.Path, edit: Any) -> None:
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    edit(info)
    path.write_text(json.dumps(info), encoding="utf-8")


def _drop_episode_rows(root: pathlib.Path, episode: int) -> None:
    """Removes the rows of one episode from the shared v3.0 data file."""
    path = fixtures.episode_parquet(root)
    table = pq.read_table(str(path))
    keep = [
        index != episode for index in table.column("episode_index").to_pylist()
    ]
    pq.write_table(table.filter(pa.array(keep)), str(path))


def _assert_missing_meta_fails(
    tmp_path: pathlib.Path, version: str, table: str
) -> None:
    """Checks EXT-050 on a dataset that lacks one metadata table."""
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, with_video=False
    )
    helpers.remove_meta(root, table)
    with pytest.raises(status.DataDefectError) as caught:
        helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
    error = caught.value
    assert error.reason_code == reasons.EXT_CONTAINER_META_CORRUPTED
    problem = error.observed["problems"][0]
    assert problem["meta"] == table and problem["present"] is False
    # The messages name the table of the layout at hand, not a file of the
    # other dataset generation.
    other_layout_file = (
        f"{table}.jsonl" if version == "v3.0" else f"{table}.parquet"
    )
    assert other_layout_file not in problem["error"]
    assert table in error.suggestion
    assert "jsonl" not in error.suggestion
    # The check passes once the table is no longer required.
    report = helpers.run_op(
        ext050.LerobotContainerIntegrityCheck,
        root,
        {"required_meta": ["info"]},
    )
    assert report.verdict == "pass"


class _ViewWithoutSegments:
    """A LeRobot view that locates videos by path only."""

    format = "lerobot"

    def __init__(self, view: Any):
        self._view = view

    def __getattr__(self, name: str) -> Any:
        if name in ("video_segment", "layout"):
            raise AttributeError(name)
        return getattr(self._view, name)


class TestExt050:
    def test_pass(self, good: pathlib.Path, version: str) -> None:
        report = helpers.run_op(ext050.LerobotContainerIntegrityCheck, good)
        assert report.verdict == "pass" and report.observed["num_rows"] == 12
        assert report.observed["codebase_version"] == version
        assert report.thresholds["supported_versions"] == ["v2", "v3"]

    def test_v3_counts_rows_of_the_episode(self, shared: pathlib.Path) -> None:
        for episode in range(3):
            report = helpers.run_op(
                ext050.LerobotContainerIntegrityCheck, shared, episode=episode
            )
            assert report.verdict == "pass"
            assert report.observed["num_rows"] == 12

    def test_truncated(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            truncate_parquet=True,
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        assert caught.value.reason_code == status.CONTAINER_CORRUPTED

    def test_missing_parquet(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        fixtures.episode_parquet(root).unlink()
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        assert caught.value.reason_code == status.CONTAINER_CORRUPTED

    def test_info_corrupted(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        (root / "meta" / "info.json").write_text("{bad", encoding="utf-8")
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        assert caught.value.reason_code == reasons.EXT_CONTAINER_META_CORRUPTED

    def test_missing_episodes_meta(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        _assert_missing_meta_fails(tmp_path, version, "episodes")

    def test_missing_tasks_meta(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        _assert_missing_meta_fails(tmp_path, version, "tasks")

    def test_unparsable_meta(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        helpers.view_of(root).meta_paths()["tasks"].write_bytes(b"\x00{bad")
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        assert caught.value.reason_code == reasons.EXT_CONTAINER_META_CORRUPTED
        problem = caught.value.observed["problems"][0]
        assert problem["meta"] == "tasks" and problem["present"] is True

    def test_version_unsupported_review(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", with_video=False, version="v1.6"
        )
        with pytest.raises(status.EvidenceInsufficientError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        error = caught.value
        assert error.reason_code == reasons.EXT_CONTAINER_VERSION_UNSUPPORTED
        assert error.observed == {"codebase_version": "v1.6"}
        assert "v2 / v3" in error.suggestion

    def test_version_outside_plan_whitelist_review(
        self, good: pathlib.Path, version: str
    ) -> None:
        other = "v2" if version == "v3.0" else "v3"
        with pytest.raises(status.EvidenceInsufficientError) as caught:
            helpers.run_op(
                ext050.LerobotContainerIntegrityCheck,
                good,
                {"supported_versions": [other]},
            )
        error = caught.value
        assert error.reason_code == reasons.EXT_CONTAINER_VERSION_UNSUPPORTED
        assert error.observed == {"codebase_version": version}

    def test_version_undeclared_review(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        _set_info(root, lambda info: info.pop("codebase_version"))
        with pytest.raises(status.EvidenceInsufficientError) as caught:
            helpers.run_op(ext050.LerobotContainerIntegrityCheck, root)
        assert (
            caught.value.reason_code
            == reasons.EXT_CONTAINER_VERSION_UNSUPPORTED
        )

    def test_too_few_rows(self, good: pathlib.Path) -> None:
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                ext050.LerobotContainerIntegrityCheck, good, {"min_rows": 100}
            )
        assert caught.value.reason_code == reasons.EXT_CONTAINER_TOO_FEW_ROWS

    def test_v3_episode_without_rows_has_too_few_rows(
        self, shared: pathlib.Path
    ) -> None:
        _drop_episode_rows(shared, 1)
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                ext050.LerobotContainerIntegrityCheck, shared, episode=1
            )
        assert caught.value.reason_code == reasons.EXT_CONTAINER_TOO_FEW_ROWS
        assert caught.value.observed == {"num_rows": 0}
        report = helpers.run_op(
            ext050.LerobotContainerIntegrityCheck, shared, episode=2
        )
        assert report.verdict == "pass"


class TestFmt001:
    def test_pass(self, good: pathlib.Path) -> None:
        report = helpers.run_op(
            fmt001.LerobotSourceMatchCheck,
            good,
            {
                "required_sources": [
                    "info",
                    "episodes",
                    "tasks",
                    "data",
                    "video",
                    "observation.state",
                    "action",
                    "head_rgb",
                ]
            },
        )
        assert report.verdict == "pass"
        assert report.observed["matched"] == [
            "action",
            "data",
            "meta:episodes",
            "meta:info",
            "meta:tasks",
            helpers.HEAD_KEY,
            "observation.state",
        ]

    def test_v3_every_episode_of_shared_files_matches(
        self, shared: pathlib.Path
    ) -> None:
        for episode in range(3):
            report = helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                shared,
                {"required_sources": ["data", "video", "action"]},
                episode=episode,
            )
            assert report.verdict == "pass"

    def test_missing_column(self, good: pathlib.Path) -> None:
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                good,
                {"required_sources": ["observation.effort"]},
            )
        assert caught.value.reason_code == reasons.FMT_SOURCE_MISSING_REQUIRED
        assert caught.value.observed["missing"] == [
            {
                "source": "observation.effort",
                "kind": "column",
                "unmatched": ["observation.effort"],
            }
        ]

    def test_missing_video(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, drop_video=("head_rgb",)
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                root,
                {"required_sources": ["video"]},
            )
        assert caught.value.reason_code == reasons.FMT_SOURCE_MISSING_REQUIRED
        missing = caught.value.observed["missing"][0]
        assert missing["source"] == helpers.HEAD_KEY
        assert missing["unmatched"] == [
            str(helpers.view_of(root).video_path(helpers.HEAD_KEY))
        ]

    def test_missing_video_by_camera_name(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, drop_video=("head_rgb",)
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                root,
                {"required_sources": ["head_rgb"]},
            )
        missing = caught.value.observed["missing"][0]
        assert missing["source"] == "head_rgb" and missing["kind"] == "video"

    def test_missing_meta_and_parquet(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        helpers.remove_meta(root, "tasks")
        fixtures.episode_parquet(root).unlink()
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                root,
                {"required_sources": ["tasks", "data"]},
            )
        kinds = {entry["kind"] for entry in caught.value.observed["missing"]}
        assert kinds == {"meta", "parquet"}

    def test_column_of_missing_parquet_is_parquet_kind(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        fixtures.episode_parquet(root).unlink()
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                root,
                {"required_sources": ["action"]},
            )
        assert caught.value.observed["missing"] == [
            {"source": "action", "kind": "parquet", "unmatched": ["action"]}
        ]

    def test_unexpected(self, good: pathlib.Path) -> None:
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                good,
                {
                    "required_sources": ["observation.state"],
                    "allow_extra_sources": False,
                },
            )
        assert caught.value.reason_code == reasons.FMT_SOURCE_UNEXPECTED
        assert "action" in caught.value.observed["extra"]
        assert helpers.HEAD_KEY in caught.value.observed["extra"]

    def test_params_required(self) -> None:
        spec = fmt001.LerobotSourceMatchCheck.params_spec()
        assert protocols.validate_params_against_spec({}, spec)
        assert protocols.validate_params_against_spec(
            {"required_sources": []}, spec
        )

    def test_v3_episode_without_rows_in_shared_file(
        self, shared: pathlib.Path
    ) -> None:
        # The shared data file exists, but holds no row of episode 1.
        _drop_episode_rows(shared, 1)
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                shared,
                {"required_sources": ["data", "action", "video"]},
                episode=1,
            )
        assert caught.value.reason_code == reasons.FMT_SOURCE_MISSING_REQUIRED
        missing = caught.value.observed["missing"]
        assert [entry["source"] for entry in missing] == ["data", "action"]
        assert [entry["kind"] for entry in missing] == ["parquet", "parquet"]
        assert missing[0]["unmatched"] == [
            str(fixtures.episode_parquet(shared))
        ]
        # The other episodes of the same file are unaffected.
        report = helpers.run_op(
            fmt001.LerobotSourceMatchCheck,
            shared,
            {"required_sources": ["data", "action", "video"]},
            episode=2,
        )
        assert report.verdict == "pass"

    def test_v3_episode_without_metadata_record(
        self, shared: pathlib.Path
    ) -> None:
        # Without the episode record the video of the episode cannot be
        # located; that is a missing source, not an execution error.
        helpers.remove_meta(shared, "episodes")
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                shared,
                {"required_sources": ["episodes", "data", "video"]},
                episode=1,
            )
        assert caught.value.reason_code == reasons.FMT_SOURCE_MISSING_REQUIRED
        missing = caught.value.observed["missing"]
        assert [(entry["source"], entry["kind"]) for entry in missing] == [
            ("episodes", "meta"),
            (helpers.HEAD_KEY, "video"),
        ]
        assert "meta/episodes" in missing[1]["error"]

    def test_v3_episode_with_empty_video_span(
        self, shared: pathlib.Path
    ) -> None:
        # The shared video file exists, but no part of it belongs to
        # episode 1.
        prefix = f"videos/{helpers.HEAD_KEY}/"
        helpers.edit_v3_episode_records(
            shared, 1, {prefix + "to_timestamp": 12 / 15}
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(
                fmt001.LerobotSourceMatchCheck,
                shared,
                {"required_sources": ["video"]},
                episode=1,
            )
        missing = caught.value.observed["missing"][0]
        assert missing["source"] == helpers.HEAD_KEY
        assert missing["segment"] == {
            "start_s": pytest.approx(0.8),
            "end_s": pytest.approx(0.8),
        }
        report = helpers.run_op(
            fmt001.LerobotSourceMatchCheck,
            shared,
            {"required_sources": ["video"]},
            episode=0,
        )
        assert report.verdict == "pass"


class TestFmt006:
    def test_pass(self, good: pathlib.Path) -> None:
        report = helpers.run_op(fmt006.LerobotLengthShapeCheck, good)
        assert report.verdict == "pass" and report.observed["frames"] == 12
        assert report.observed["notes"] == []

    def test_v3_every_episode_matches_its_declared_length(
        self, shared: pathlib.Path
    ) -> None:
        for episode in range(3):
            report = helpers.run_op(
                fmt006.LerobotLengthShapeCheck, shared, episode=episode
            )
            assert report.verdict == "pass"
            assert report.observed["frames"] == 12

    def test_meta_length_mismatch(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, meta_length=10
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        assert caught.value.reason_code == reasons.FMT_SHAPE_LENGTH_MISMATCH
        assert caught.value.observed["length_mismatches"] == [
            {
                "axis": "frames",
                "lengths": {"parquet_rows": 12, "episodes.length": 10},
            }
        ]
        report = helpers.run_op(
            fmt006.LerobotLengthShapeCheck, root, {"dimension_tolerance": 2}
        )
        assert report.verdict == "pass"

    def test_v3_declared_length_of_one_episode(
        self, shared: pathlib.Path
    ) -> None:
        helpers.edit_v3_episode_records(shared, 1, {"length": 7})
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, shared, episode=1)
        assert caught.value.observed["length_mismatches"][0]["lengths"] == {
            "parquet_rows": 12,
            "episodes.length": 7,
        }
        report = helpers.run_op(
            fmt006.LerobotLengthShapeCheck, shared, episode=2
        )
        assert report.verdict == "pass"

    def test_undeclared_length_is_noted(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_episodes=2, with_video=False
        )
        path = fixtures.episode_parquet(root)
        if version == "v3.0":
            # Rows of a shared file are selected by episode index, so hand
            # the rows of the second episode to an undeclared one.
            helpers.replace_column(
                path,
                "episode_index",
                pa.array([0] * 12 + [5] * 12, type=pa.int64()),
            )
        # Episode 5 has rows but no metadata record in either layout.
        view = view_lib.LerobotView(path.as_posix(), "episode_000005")
        report = fmt006.LerobotLengthShapeCheck({}).evaluate(
            protocols.EvaluationContext(params={}, source_view=view)
        )
        assert report.observed["frames"] == 12
        assert report.verdict == "pass"
        assert len(report.observed["notes"]) == 1
        assert "length" in report.observed["notes"][0]
        assert "jsonl" not in report.observed["notes"][0]

    def test_ragged_shape(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            ragged_state_frame=4,
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        mismatch = caught.value.observed["shape_mismatches"][0]
        assert mismatch["column"] == "observation.state"
        assert mismatch["bad_frames"] == [4]

    def test_declared_shape_mismatch(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )

        def widen_action(info: dict[str, Any]) -> None:
            info["features"]["action"]["shape"] = [7]

        _set_info(root, widen_action)
        with pytest.raises(status.DataDefectError):
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        report = helpers.run_op(
            fmt006.LerobotLengthShapeCheck,
            root,
            {"check_declared_shapes": False},
        )
        assert report.verdict == "pass"

    def test_multi_dimensional_feature(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        # A feature of shape [2, 3] is stored as a list of lists; the size
        # of a row is the product of the shape.
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_frames=4, with_video=False
        )
        path = fixtures.episode_parquet(root)
        matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        table = pq.read_table(str(path)).append_column(
            "observation.matrix",
            pa.array([matrix] * 4, type=pa.list_(pa.list_(pa.float64()))),
        )
        pq.write_table(table, str(path))

        def declare(shape: list[int]) -> None:
            def edit(info: dict[str, Any]) -> None:
                info["features"]["observation.matrix"] = {
                    "dtype": "float64",
                    "shape": shape,
                    "names": None,
                }

            _set_info(root, edit)

        declare([2, 3])
        report = helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        assert report.verdict == "pass"
        declare([3, 3])
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        mismatch = caught.value.observed["shape_mismatches"][0]
        assert mismatch["column"] == "observation.matrix"
        assert mismatch["expected"] == 9 and mismatch["sizes"] == [6]

    def test_null_rows(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        path = fixtures.episode_parquet(root)
        values = pq.read_table(str(path)).column("frame_index").to_pylist()
        values[2] = None
        helpers.replace_column(
            path, "frame_index", pa.array(values, type=pa.int64())
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        mismatch = caught.value.observed["row_mismatches"][0]
        assert mismatch == {"column": "frame_index", "rows": 11, "expected": 12}

    def test_truncated_parquet_structured(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            truncate_parquet=True,
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt006.LerobotLengthShapeCheck, root)
        assert caught.value.reason_code == status.CONTAINER_CORRUPTED


class TestFmt008:
    def test_pass(self, good: pathlib.Path) -> None:
        report = helpers.run_op(fmt008.LerobotVideoPacketCheck, good)
        assert report.verdict == "pass"
        source = report.observed["sources"][0]
        assert source["packets"] == 12 and source["codec"] == "h264"
        assert report.observed["parquet_rows"] == 12

    def test_v2_reports_no_segment(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", n_episodes=2)
        report = helpers.run_op(fmt008.LerobotVideoPacketCheck, root, episode=1)
        source = report.observed["sources"][0]
        assert source["path"] == "episode_000001.mp4"
        assert source["packets"] == 12 and "segment" not in source

    def test_v3_episodes_of_a_shared_video_pass(
        self, shared: pathlib.Path
    ) -> None:
        # The shared file holds 36 packets; each episode owns 12 of them,
        # also the one in the middle of the file.
        for episode in range(3):
            report = helpers.run_op(
                fmt008.LerobotVideoPacketCheck, shared, episode=episode
            )
            assert report.verdict == "pass"
            source = report.observed["sources"][0]
            assert source["path"] == "file-000.mp4"
            assert source["packets"] == 36
            assert source["segment"] == {
                "start_s": pytest.approx(episode * 0.8),
                "end_s": pytest.approx((episode + 1) * 0.8),
                "packets": 12,
            }

    def test_frame_count_mismatch(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, video_frames=9
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        assert caught.value.reason_code == reasons.FMT_VIDEO_PACKET_CORRUPTED
        problem = caught.value.observed["problems"][0]
        assert problem["kind"] == "frame_count_mismatch"
        assert problem["video_frames"] == 9 and problem["parquet_rows"] == 12
        report = helpers.run_op(
            fmt008.LerobotVideoPacketCheck, root, {"frame_count_tolerance": 3}
        )
        assert report.verdict == "pass"

    def test_v3_span_with_too_few_frames_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        # Every episode has 12 rows but only 9 frames in the shared video.
        # The file as a whole holds 27 packets, more than the rows of one
        # episode, so only the packets of the span may be counted.
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version="v3.0",
            n_episodes=3,
            n_frames=12,
            video_frames=9,
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, root, episode=1)
        assert caught.value.reason_code == reasons.FMT_VIDEO_PACKET_CORRUPTED
        assert caught.value.observed["problems"] == [
            {
                "source": helpers.HEAD_KEY,
                "kind": "frame_count_mismatch",
                "video_frames": 9,
                "parquet_rows": 12,
            }
        ]
        source = caught.value.observed["sources"][0]
        assert source["packets"] == 27
        assert source["segment"]["packets"] == 9

    def test_v3_shortened_span_of_one_episode_fails(
        self, shared: pathlib.Path
    ) -> None:
        # The file is intact, but the metadata gives episode 1 a span of
        # only eight frames.
        prefix = f"videos/{helpers.HEAD_KEY}/"
        helpers.edit_v3_episode_records(
            shared, 1, {prefix + "to_timestamp": (12 + 8) / 15}
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, shared, episode=1)
        problem = caught.value.observed["problems"][0]
        assert problem["kind"] == "frame_count_mismatch"
        assert problem["video_frames"] == 8 and problem["parquet_rows"] == 12
        report = helpers.run_op(
            fmt008.LerobotVideoPacketCheck, shared, episode=2
        )
        assert report.verdict == "pass"

    def test_view_without_segments_counts_the_whole_file(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", n_frames=12)
        view = _ViewWithoutSegments(helpers.view_of(root))
        assert not hasattr(view, "video_segment")
        report = fmt008.LerobotVideoPacketCheck({}).evaluate(
            protocols.EvaluationContext(params={}, source_view=view)
        )
        assert report.verdict == "pass"
        source = report.observed["sources"][0]
        assert source["packets"] == 12 and "segment" not in source

    def test_codec_mismatch(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)

        def declare_av1(info: dict[str, Any]) -> None:
            feature = info["features"][helpers.HEAD_KEY]
            feature["info"]["video.codec"] = "av1"

        _set_info(root, declare_av1)
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        problem = caught.value.observed["problems"][0]
        assert problem["kind"] == "codec_mismatch"
        report = helpers.run_op(
            fmt008.LerobotVideoPacketCheck,
            root,
            {"check_declared_codec": False},
        )
        assert report.verdict == "pass"

    def test_corrupted_video(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
        video = helpers.view_of(root).video_path(helpers.HEAD_KEY)
        video.write_bytes(b"\x00" * 64)
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        problem = caught.value.observed["problems"][0]
        assert problem["kind"] == "container_unreadable"

    def test_rewritten_video_is_scanned_again(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
        report = helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        assert report.verdict == "pass"
        video = helpers.view_of(root).video_path(helpers.HEAD_KEY)
        testing.write_test_video(video, fixtures.synthetic_frames(0, 7), fps=15)
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        assert caught.value.observed["problems"][0]["video_frames"] == 7

    def test_not_applicable_without_video(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        report = helpers.run_op(fmt008.LerobotVideoPacketCheck, root)
        assert report.execution_status == "not_applicable"
        assert report.reason_code == status.NOT_APPLICABLE
        assert report.evidence == {
            "declared": [helpers.HEAD_KEY],
            "missing": [helpers.HEAD_KEY],
        }

    def test_v3_video_of_episode_without_record_counts_as_missing(
        self, shared: pathlib.Path
    ) -> None:
        helpers.remove_meta(shared, "episodes")
        report = helpers.run_op(
            fmt008.LerobotVideoPacketCheck, shared, episode=1
        )
        assert report.execution_status == "not_applicable"
        assert report.evidence["missing"] == [helpers.HEAD_KEY]


class TestFmt010:
    def test_pass(self, good: pathlib.Path) -> None:
        report = helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, good)
        assert report.verdict == "pass" and report.observed["count"] == 12

    def test_v3_timestamps_restart_in_every_episode(
        self, shared: pathlib.Path
    ) -> None:
        for episode in range(3):
            report = helpers.run_op(
                fmt010.LerobotTimestampMonotonicityCheck,
                shared,
                episode=episode,
            )
            assert report.verdict == "pass"
            assert report.observed["count"] == 12
            assert report.observed["first_s"] == 0.0

    def test_backward(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, ts_backward=5
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, root)
        assert caught.value.reason_code == reasons.FMT_TIMESTAMP_NON_MONOTONIC
        assert caught.value.observed["backward_frames"] == [5]

    def test_duplicate_strict_only(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, ts_duplicate=3
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, root)
        assert caught.value.observed["duplicate_frames"] == [3]
        report = helpers.run_op(
            fmt010.LerobotTimestampMonotonicityCheck,
            root,
            {"strictly_monotonic": False},
        )
        assert report.verdict == "pass"

    def test_missing_column(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            drop_timestamp=True,
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, root)
        assert caught.value.reason_code == reasons.FMT_TIMESTAMP_INPUT_MISSING

    def test_insufficient_points(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, n_frames=1
        )
        with pytest.raises(status.DataDefectError) as caught:
            helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, root)
        assert (
            caught.value.reason_code
            == reasons.FMT_TIMESTAMP_INSUFFICIENT_POINTS
        )

    def test_period_deviation_review(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, fps=10
        )
        stamps = [frame / 10 for frame in range(12)]
        # A jump as left by dropped frames.
        stamps[6:] = [stamp + 0.3 for stamp in stamps[6:]]
        helpers.replace_column(
            fixtures.episode_parquet(root),
            "timestamp",
            pa.array(stamps, type=pa.float32()),
        )
        report = helpers.run_op(fmt010.LerobotTimestampMonotonicityCheck, root)
        assert report.verdict == "pass"
        with pytest.raises(status.EvidenceInsufficientError) as caught:
            helpers.run_op(
                fmt010.LerobotTimestampMonotonicityCheck,
                root,
                {"max_period_deviation": 0.5},
            )
        assert caught.value.observed["deviating_frames"] == [6]

    def test_requirements_declares_column(self) -> None:
        requirements = fmt010.LerobotTimestampMonotonicityCheck(
            {"timestamp_column": "ts"}
        ).requirements()
        assert requirements.columns == ("ts",) and requirements.source_view


def test_ctx_helper_wires_convert_params(good: pathlib.Path) -> None:
    context = helpers.ctx_of(
        good, convert_params={"calibration": fixtures.SAMPLE_CALIBRATION}
    )
    assert context.source_view.calibration()
