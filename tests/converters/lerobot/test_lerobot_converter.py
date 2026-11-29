# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the LeRobot source view and the LeRobot to MBDF converter.

The datasets are synthetic. Tests that hold for both dataset generations
run against a v2.1 dataset (one Parquet file and one video per episode) and
a v3.0 dataset (episodes concatenated into shared files).
"""

import builtins
import json
import pathlib
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.converters import lerobot as lerobot_pkg
from audition.converters import video as video_lib
from audition.converters.lerobot import converter as converter_lib
from audition.converters.lerobot import layout as layout_lib
from audition.converters.lerobot import lerobot_fixtures as fixtures
from audition.converters.lerobot import view as view_lib
from audition.formats import convert
from audition.formats import inputs
from audition.formats import signal_kinds
from audition.formats.mbdf import view as mbdf_view
from audition.quality import autoprofile
from audition.quality import registry
from audition.quality import runner as runner_lib
from audition.tools import testing

VERSIONS = ("v2.1", "v3.0")
HEAD_KEY = "observation.images.head_rgb"
CONVERTER_ENTRY = {
    "lerobot-to-mbdf": (
        "audition.converters.lerobot.converter",
        "LerobotConverter",
    )
}
# Largest pixel error accepted between an encoded frame and its source; the
# encoder is nearly lossless and frames of different episodes differ by far
# more than this.
PIXEL_TOLERANCE = 4


def _episode(root: pathlib.Path, index: int = 0) -> inputs.EpisodeInput:
    identifier = layout_lib.episode_id(index)
    return inputs.EpisodeInput(
        input_id=identifier,
        episode_id=identifier,
        uri=fixtures.episode_parquet(root, index).as_posix(),
        format="lerobot",
    )


def _view(
    root: pathlib.Path, index: int = 0, params: dict[str, Any] | None = None
) -> view_lib.LerobotView:
    episode = _episode(root, index)
    return view_lib.LerobotView(episode.uri, episode.episode_id, params)


def _convert(
    tmp_path: pathlib.Path, root: pathlib.Path, index: int = 0, **params: Any
) -> tuple[reporting.ConversionReport, pathlib.Path]:
    converter = converter_lib.LerobotConverter()
    out = tmp_path / f"out_{index}"
    return converter.convert(_episode(root, index), out, params), out


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _replace_column(path: pathlib.Path, name: str, column: pa.Array) -> None:
    table = pq.read_table(str(path))
    table = table.set_column(table.column_names.index(name), name, column)
    pq.write_table(table, str(path))


def _remove_tree(directory: pathlib.Path) -> None:
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    directory.rmdir()


def _decode(path: pathlib.Path) -> np.ndarray:
    with av.open(str(path)) as container:
        frames = [
            frame.to_ndarray(format="rgb24")
            for frame in container.decode(video=0)
        ]
    return np.stack(frames)


def _pixel_error(actual: np.ndarray, expected: np.ndarray) -> int:
    assert actual.shape == expected.shape
    return int(np.abs(actual.astype(int) - expected.astype(int)).max())


def _converter_info() -> registry.ConverterInfo:
    cls = converter_lib.LerobotConverter
    return registry.ConverterInfo(
        entry_name="lerobot-to-mbdf",
        package="audition",
        cls_path="audition.converters.lerobot.converter:LerobotConverter",
        converter_id=cls.converter_id,
        source_format=cls.source_format,
        target_format=cls.target_format,
        version=cls.version,
        emits_mbdf_schema=cls.emits_mbdf_schema,
        source_view_api=cls.source_view_api,
        cls=cls,
    )


class TestDiscovery:
    @pytest.mark.parametrize("version", VERSIONS)
    def test_matches_root_episode_and_parent(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds" / "task_a", version=version, with_video=False
        )
        converter = converter_lib.LerobotConverter()
        assert converter.matches(str(root))
        # A directory of dataset roots, one per task.
        assert converter.matches(str(tmp_path / "ds"))
        assert converter.matches(str(fixtures.episode_parquet(root)))
        assert not converter.matches(str(tmp_path / "nope"))
        (tmp_path / "empty").mkdir()
        assert not converter.matches(str(tmp_path / "empty"))

    def test_matches_rejects_unsupported_version(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v1.6", with_video=False
        )
        assert not converter_lib.LerobotConverter().matches(str(root))

    @pytest.mark.parametrize("version", VERSIONS)
    def test_iter_episodes(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_episodes=3, with_video=False
        )
        episodes = list(
            converter_lib.LerobotConverter().iter_episodes(str(root), {})
        )
        assert [episode.input_id for episode in episodes] == [
            f"episode_{index:06d}" for index in range(3)
        ]
        assert [episode.meta["episode_index"] for episode in episodes] == [
            0,
            1,
            2,
        ]
        assert all(
            episode.format == "lerobot" and episode.uri.endswith(".parquet")
            for episode in episodes
        )
        # v2.x has one data file per episode; v3.0 episodes share one.
        expected_files = 1 if version == "v3.0" else 3
        assert len({episode.uri for episode in episodes}) == expected_files

    @pytest.mark.parametrize("version", VERSIONS)
    def test_iter_episodes_honours_episodes_parameter(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_episodes=4, with_video=False
        )
        converter = converter_lib.LerobotConverter()
        params = converter.resolve_params({"episodes": [3, 1]})
        episodes = list(converter.iter_episodes(str(root), params))
        assert [episode.input_id for episode in episodes] == [
            "episode_000001",
            "episode_000003",
        ]
        view = converter.open_view(episodes[1], params)
        assert view.episode_index == 3
        assert view.read_column("episode_index").tolist() == [3] * 12

    @pytest.mark.parametrize("version", VERSIONS)
    def test_iter_episodes_multi_task_prefix(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        for task in ("a", "b"):
            fixtures.make_lerobot_dataset(
                tmp_path / "ds" / task, version=version, with_video=False
            )
        identifiers = [
            episode.input_id
            for episode in converter_lib.LerobotConverter().iter_episodes(
                str(tmp_path / "ds"), {}
            )
        ]
        assert identifiers == ["a.episode_000000", "b.episode_000000"]

    @pytest.mark.parametrize("version", VERSIONS)
    def test_declared_but_missing_parquet_still_enumerated(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_episodes=2, with_video=False
        )
        fixtures.episode_parquet(root, 1).unlink()
        episodes = list(
            converter_lib.LerobotConverter().iter_episodes(str(root), {})
        )
        # The episode stays in the run, so its missing file is reported
        # instead of the episode being dropped silently.
        assert len(episodes) == 2

    def test_iter_rejects_unsupported_version(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v1.6", with_video=False
        )
        with pytest.raises(status.InfrastructureError):
            list(converter_lib.LerobotConverter().iter_episodes(str(root), {}))

    def test_iter_reports_missing_v3_episode_metadata(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=2, with_video=False
        )
        _remove_tree(root / "meta" / "episodes")
        with pytest.raises(status.DataDefectError, match="meta/episodes"):
            list(converter_lib.LerobotConverter().iter_episodes(str(root), {}))

    def test_resolve_params_defaults(self) -> None:
        resolved = converter_lib.LerobotConverter.resolve_params(
            {"cameras": ["head_rgb"]}
        )
        assert resolved["cameras"] == ["head_rgb"]
        assert resolved["timestamp_column"] == "timestamp"
        assert resolved["calibration"] == {}
        assert resolved["no_video"] is False
        assert resolved["episodes"] == []


class TestView:
    @pytest.mark.parametrize("version", VERSIONS)
    def test_meta_columns_timestamps(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_frames=10
        )
        converter = converter_lib.LerobotConverter()
        view = converter.open_view(_episode(root), converter.resolve_params({}))
        assert isinstance(view, view_lib.LerobotView)
        assert view.format == "lerobot"
        assert view.read_meta("info")["codebase_version"] == version
        assert view.read_meta("episodes")[0]["length"] == 10
        assert view.read_meta("tasks") == {0: "pick up the cube"}
        assert view.task_texts() == ["pick up the cube"]
        assert view.num_rows() == 10
        assert "observation.state" in view.columns()
        assert view.read_column("observation.state").shape == (10, 4)
        stamps = view.read_timestamps()
        assert stamps.shape == (10,) and stamps[1] > stamps[0]
        assert view.cameras() == {"head_rgb": HEAD_KEY}
        assert view.video_path(HEAD_KEY).is_file()
        with pytest.raises(ValueError):
            view.read_meta("bogus")

    def test_episode_index_falls_back_to_file_name(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", n_episodes=2, with_video=False
        )
        path = fixtures.episode_parquet(root, 1)
        view = view_lib.LerobotView(path.as_posix(), "e")
        assert view.episode_index == 1
        assert view.parquet_path == path

    @pytest.mark.parametrize("version", VERSIONS)
    def test_provided_modalities(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
        assert _view(root).provided_modalities == frozenset(
            {protocols.MODALITY_VIDEO}
        )
        calibrated = _view(
            root, params={"calibration": fixtures.SAMPLE_CALIBRATION}
        )
        assert calibrated.has_modality(protocols.MODALITY_CAMERA_CALIBRATION)
        without_video = fixtures.make_lerobot_dataset(
            tmp_path / "nov", version=version, with_video=False
        )
        assert _view(without_video).provided_modalities == frozenset()

    @pytest.mark.parametrize("version", VERSIONS)
    def test_container_info(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ok", version=version, n_episodes=2, with_video=False
        )
        info = _view(root, 1).container_info()
        # The row count is that of the episode, also when the file holds
        # other episodes.
        assert info["ok"] and info["num_rows"] == 12
        assert info["codebase_version"] == version
        assert info["meta_present"] == {
            "info": True,
            "episodes": True,
            "tasks": True,
        }
        bad = fixtures.make_lerobot_dataset(
            tmp_path / "bad",
            version=version,
            with_video=False,
            truncate_parquet=True,
        )
        info = _view(bad).container_info()
        assert not info["ok"] and info["kind"] == "container_corrupted"

    @pytest.mark.parametrize("version", VERSIONS)
    def test_container_info_reports_missing_metadata(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        view = _view(root)
        view.meta_paths()["tasks"].unlink()
        info = _view(root).container_info()
        assert info["ok"]
        assert info["meta_present"] == {
            "info": True,
            "episodes": True,
            "tasks": False,
        }

    @pytest.mark.parametrize("version", VERSIONS)
    def test_truncated_parquet_raises_structured(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        bad = fixtures.make_lerobot_dataset(
            tmp_path / "bad",
            version=version,
            with_video=False,
            truncate_parquet=True,
        )
        with pytest.raises(status.DataDefectError) as caught:
            _view(bad).num_rows()
        assert caught.value.reason_code == status.CONTAINER_CORRUPTED

    @pytest.mark.parametrize("version", VERSIONS)
    def test_ragged_column(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            ragged_state_frame=3,
        )
        view = _view(root)
        assert sorted(set(view.row_lengths("observation.state"))) == [3, 4]
        assert view.row_lengths("timestamp") is None
        with pytest.raises(status.DataDefectError):
            view.read_column("observation.state")

    def test_row_lengths_count_elements_of_nested_lists(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", n_frames=3, with_video=False
        )
        path = fixtures.episode_parquet(root)
        matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        table = pq.read_table(str(path)).append_column(
            "observation.matrix",
            pa.array(
                [matrix, matrix, matrix[:1]],
                type=pa.list_(pa.list_(pa.float64())),
            ),
        )
        pq.write_table(table, str(path))
        view = _view(root)
        # A feature of shape [2, 3] is stored as a list of lists; its row
        # size is the number of scalars, not the length of the outer list.
        assert view.row_lengths("observation.matrix") == [6, 6, 3]
        with pytest.raises(status.DataDefectError):
            view.read_column("observation.matrix")

    @pytest.mark.parametrize("version", VERSIONS)
    def test_missing_meta_structured(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False
        )
        _view(root).meta_paths()["tasks"].unlink()
        with pytest.raises(status.DataDefectError):
            _view(root).read_meta("tasks")

    def test_pyarrow_missing(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.startswith("pyarrow"):
                raise ImportError("no pyarrow")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(status.DependencyMissingError):
            _view(root).num_rows()


class TestViewV3:
    def test_rows_are_filtered_by_episode(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=3, with_video=False
        )
        shared = fixtures.episode_parquet(root)
        assert pq.read_table(str(shared)).num_rows == 36
        for index in range(3):
            view = _view(root, index)
            assert view.parquet_path == shared
            assert view.num_rows() == 12
            assert view.read_column("episode_index").tolist() == [index] * 12
            assert view.read_column("frame_index").tolist() == list(range(12))
            assert view.read_column("index").tolist() == list(
                range(index * 12, index * 12 + 12)
            )
            # Signal values of the fixture are offset by 100 per episode.
            action = view.read_column("action")
            assert action[:, 0].tolist() == [
                index * 100 + frame for frame in range(12)
            ]
            # The timestamp column restarts at zero in every episode.
            assert view.read_timestamps()[0] == 0.0

    def test_episode_without_rows_is_empty(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=2, with_video=False
        )
        view = _view(root, 7)
        assert view.num_rows() == 0
        assert view.episode_meta() is None

    def test_episode_metadata(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=3
        )
        view = _view(root, 2)
        record = view.episode_meta()
        assert record["episode_index"] == 2 and record["length"] == 12
        assert record["dataset_from_index"] == 24
        assert record["dataset_to_index"] == 36
        assert record["tasks"] == ["pick up the cube"]
        # Per-episode statistics are not loaded.
        assert not any(key.startswith("stats/") for key in record)
        paths = view.meta_paths()
        assert paths["episodes"] == root / "meta" / "episodes"
        assert paths["tasks"] == root / "meta" / "tasks.parquet"
        assert sorted(view.read_meta("episodes")) == [0, 1, 2]

    def test_video_segment(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=3, fps=15
        )
        shared = root / "videos" / HEAD_KEY / "chunk-000" / "file-000.mp4"
        for index in range(3):
            segment = _view(root, index).video_segment(HEAD_KEY)
            assert segment.path == shared
            assert not segment.is_whole_file
            assert segment.start_s == pytest.approx(index * 12 / 15)
            assert segment.end_s == pytest.approx((index + 1) * 12 / 15)
        assert _view(root, 1).video_path(HEAD_KEY) == shared

    def test_v2_video_segment_is_whole_file(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", n_episodes=2)
        segment = _view(root, 1).video_segment(HEAD_KEY)
        assert segment.is_whole_file and segment.end_s is None
        assert segment.path.name == "episode_000001.mp4"

    def test_video_segment_without_episode_record_is_structured(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version="v3.0", n_episodes=2
        )
        with pytest.raises(status.DataDefectError):
            _view(root, 5).video_segment(HEAD_KEY)

    @pytest.mark.parametrize("version", VERSIONS)
    def test_task_segments(self, tmp_path: pathlib.Path, version: str) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            n_episodes=2,
            n_frames=10,
            tasks=("pick", "place", "return"),
            with_video=False,
        )
        view = _view(root, 1)
        assert view.read_meta("tasks") == {
            0: "pick",
            1: "place",
            2: "return",
        }
        assert view.task_texts() == ["pick", "place", "return"]
        assert view.task_segments() == [
            (0, 3, "pick"),
            (4, 6, "place"),
            (7, 9, "return"),
        ]


class TestConvert:
    @pytest.mark.parametrize("version", VERSIONS)
    def test_full_conversion(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, n_frames=12
        )
        report, out = _convert(
            tmp_path, root, calibration=fixtures.SAMPLE_CALIBRATION
        )
        assert report.execution_status == "completed", report.error
        assert report.converter["converter_id"] == "lerobot-to-mbdf"
        state = torch.load(out / "state.pt")
        assert set(state) == {"observation.state", "action"}
        assert state["observation.state"].shape == (12, 4)
        source = pq.read_table(str(fixtures.episode_parquet(root)))
        for name in ("observation.state", "action"):
            np.testing.assert_array_equal(
                state[name].numpy(),
                np.asarray(source.column(name).to_pylist(), dtype=np.float64),
            )
        camera = torch.load(out / "camera.pt")
        assert camera["head_rgb"]["intrinsic"].shape == (3, 3)
        assert camera["head_rgb"]["extrinsic"].shape == (12, 4, 4)
        assert (out / "head_rgb.mp4").is_file()
        timeline = _load_json(out / "timestamps" / "state.json")
        assert timeline["clock_id"] == "lerobot_timestamp"
        assert len(timeline["timestamp_ns"]) == 12
        assert (out / "timestamps" / "video_head_rgb.json").is_file()
        assert (out / "mappings" / "video_head_rgb_to_state.json").is_file()
        meta = _load_json(out / "meta.json")
        assert meta["instruction"] == "pick up the cube"
        assert meta["cameras"] == ["head_rgb"]
        assert meta["videos"] == {"head_rgb": "head_rgb.mp4"}
        assert meta["frame_count"] == 12
        assert meta["primary_timeline"] == "state"
        assert sorted(meta["timelines"]) == ["state", "video_head_rgb"]
        extrinsic = meta["quality_context"]["cameras"]["head_rgb"]["extrinsic"]
        assert extrinsic["maps_to"] == "torso_link3"
        manifest = _load_json(out / "quality_manifest.json")
        assert manifest["source"]["codebase_version"] == version
        specs = manifest["signal_specs"]
        assert specs == meta["signal_specs"]
        assert specs["action"]["role"] == "action"
        assert specs["action"]["kind"] == signal_kinds.ACTION
        assert specs["action"]["timeline_id"] == "state"
        assert specs["observation.state"]["role"] == "state"
        assert specs["observation.state"]["kind"] == signal_kinds.STATE_VECTOR
        assert specs["observation.state"]["timeline_id"] == "state"
        assert specs["observation.state"]["source"] == (
            "parquet:observation.state"
        )
        instructions = _load_json(out / "instructions.json")
        assert instructions["sub_instructions"] == [
            {
                "instruction": "pick up the cube",
                "start_frame": 0,
                "end_frame": 11,
                "frame_count": 12,
            }
        ]
        assert report.mapping["timelines"] == {
            "state": 12,
            "video_head_rgb": 12,
        }
        assert report.mapping["source_videos"] == {"head_rgb": HEAD_KEY}

    @pytest.mark.parametrize("version", VERSIONS)
    def test_no_calibration_no_camera_pt(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", version=version)
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed"
        assert not (out / "camera.pt").exists()
        assert (out / "head_rgb.mp4").is_file()

    def test_meta_written_last(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds")
        _, out = _convert(tmp_path, root)
        modified = {
            path.name: path.stat().st_mtime_ns
            for path in out.rglob("*")
            if path.is_file()
        }
        assert modified["meta.json"] == max(modified.values())

    def test_explicit_columns_and_names(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        report, out = _convert(
            tmp_path,
            root,
            state_columns=["observation.state"],
            signal_names={"observation.state": "qpos"},
        )
        assert report.execution_status == "completed"
        assert set(torch.load(out / "state.pt")) == {"qpos"}
        assert report.mapping["source_columns"] == {"qpos": "observation.state"}

    def test_explicit_missing_column_is_data_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        report, _ = _convert(tmp_path, root, state_columns=["nope"])
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"

    @pytest.mark.parametrize("version", VERSIONS)
    def test_truncated_parquet_data_defect(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            truncate_parquet=True,
        )
        report, _ = _convert(tmp_path, root)
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"
        assert report.error["reason_code"] == status.CONTAINER_CORRUPTED

    @pytest.mark.parametrize("version", VERSIONS)
    def test_missing_video_warns(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, drop_video=("head_rgb",)
        )
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed"
        assert any("video missing" in warning for warning in report.warnings)
        assert not (out / "head_rgb.mp4").exists()
        assert _load_json(out / "meta.json")["videos"] == {}
        assert report.mapping["source_videos"] == {}

    @pytest.mark.parametrize("version", VERSIONS)
    def test_video_length_mismatch_warns(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, video_frames=10, n_frames=12
        )
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed"
        assert any(
            "!= parquet row count" in warning for warning in report.warnings
        )
        assert report.mapping["timelines"] == {
            "state": 12,
            "video_head_rgb": 10,
        }
        # The last two rows have no video frame within half a frame period,
        # which the written mapping records as a coverage gap.
        mapping = _load_json(out / "mappings" / "video_head_rgb_to_state.json")
        assert mapping["coverage_gaps"]

    @pytest.mark.parametrize("version", VERSIONS)
    def test_non_monotonic_kept_as_finding(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, ts_backward=5
        )
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed"
        finding = report.validation_findings[0]
        assert finding["kind"] == "timestamp_non_monotonic"
        assert finding["violations"] == 1
        # The timestamps are written as recorded, neither sorted nor
        # deduplicated.
        stamps = _load_json(out / "timestamps" / "state.json")["timestamp_ns"]
        assert stamps[5] < stamps[4]

    def test_non_finite_timestamp_is_data_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        stamps = [frame / 15 for frame in range(12)]
        stamps[4] = float("nan")
        _replace_column(
            fixtures.episode_parquet(root),
            "timestamp",
            pa.array(stamps, type=pa.float32()),
        )
        report, _ = _convert(tmp_path, root)
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"
        assert report.error["observed"] == {"bad": 1}

    @pytest.mark.parametrize("version", VERSIONS)
    def test_meta_length_mismatch_finding(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds", version=version, with_video=False, meta_length=99
        )
        report, _ = _convert(tmp_path, root)
        assert {
            "kind": "episode_length_mismatch",
            "declared": 99,
            "rows": 12,
        } in report.validation_findings

    @pytest.mark.parametrize("version", VERSIONS)
    def test_missing_timestamp_derived(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            with_video=False,
            drop_timestamp=True,
        )
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed"
        timeline = _load_json(out / "timestamps" / "state.json")
        assert timeline["clock_id"] == "derived_from_fps"
        assert timeline["timestamp_ns"][1] == round(1e9 / 15)

    def test_bad_calibration_shape(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds", with_video=False)
        report, _ = _convert(
            tmp_path,
            root,
            calibration={"head_rgb": {"intrinsic": [[1.0, 2.0]]}},
        )
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"

    def test_no_video_param(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds")
        report, out = _convert(tmp_path, root, no_video=True)
        assert report.execution_status == "completed"
        assert not list(out.glob("*.mp4"))

    @pytest.mark.parametrize("version", VERSIONS)
    def test_instruction_segments(
        self, tmp_path: pathlib.Path, version: str
    ) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version=version,
            n_frames=10,
            tasks=("pick", "place"),
            with_video=False,
        )
        report, out = _convert(tmp_path, root)
        assert report.execution_status == "completed", report.error
        assert _load_json(out / "meta.json")["instruction"] == "pick; place"
        assert _load_json(out / "quality_manifest.json")["tasks"] == [
            "pick",
            "place",
        ]
        assert _load_json(out / "instructions.json")["sub_instructions"] == [
            {
                "instruction": "pick",
                "start_frame": 0,
                "end_frame": 4,
                "frame_count": 5,
            },
            {
                "instruction": "place",
                "start_frame": 5,
                "end_frame": 9,
                "frame_count": 5,
            },
        ]


class TestConvertV3:
    N_EPISODES = 3
    N_FRAMES = 12
    FPS = 15

    @pytest.fixture
    def root(self, tmp_path: pathlib.Path) -> pathlib.Path:
        return fixtures.make_lerobot_dataset(
            tmp_path / "ds",
            version="v3.0",
            n_episodes=self.N_EPISODES,
            n_frames=self.N_FRAMES,
            fps=self.FPS,
            tasks=("pick", "place"),
        )

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_converts_one_episode_of_shared_files(
        self, tmp_path: pathlib.Path, root: pathlib.Path, index: int
    ) -> None:
        report, out = _convert(tmp_path, root, index)
        assert report.execution_status == "completed", report.error
        assert report.warnings == [] and report.validation_findings == []

        # Only the rows of the episode are converted, with their values.
        shared = pq.read_table(str(fixtures.episode_parquet(root)))
        rows = shared.filter(pc.equal(shared.column("episode_index"), index))
        assert rows.num_rows == self.N_FRAMES
        state = torch.load(out / "state.pt")
        assert set(state) == {"observation.state", "action"}
        for name in ("observation.state", "action"):
            np.testing.assert_array_equal(
                state[name].numpy(),
                np.asarray(rows.column(name).to_pylist(), dtype=np.float64),
            )
        assert state["action"][0, 0].item() == index * 100

        # Both timelines have one sample per frame and start at zero.
        period_ns = round(1e9 / self.FPS)
        state_timeline = _load_json(out / "timestamps" / "state.json")
        assert state_timeline["clock_id"] == "lerobot_timestamp"
        assert len(state_timeline["timestamp_ns"]) == self.N_FRAMES
        assert state_timeline["timestamp_ns"][0] == 0
        assert state_timeline["timestamp_ns"][1] == pytest.approx(
            period_ns, abs=100
        )
        video_timeline = _load_json(out / "timestamps" / "video_head_rgb.json")
        assert video_timeline["timestamp_ns"] == [
            round(frame / self.FPS * 1e9) for frame in range(self.N_FRAMES)
        ]
        mapping = _load_json(out / "mappings" / "video_head_rgb_to_state.json")
        assert mapping["coverage_gaps"] == []
        assert report.mapping["timelines"] == {
            "state": self.N_FRAMES,
            "video_head_rgb": self.N_FRAMES,
        }

        # The video holds exactly the frames of the episode, copied without
        # re-encoding.
        video = out / "head_rgb.mp4"
        assert video_lib.count_frames(video) == self.N_FRAMES
        frames = _decode(video)
        expected = fixtures.synthetic_frames(index, self.N_FRAMES)
        assert _pixel_error(frames, expected) <= PIXEL_TOLERANCE
        for other in range(self.N_EPISODES):
            if other != index:
                foreign = fixtures.synthetic_frames(other, self.N_FRAMES)
                assert _pixel_error(frames, foreign) > PIXEL_TOLERANCE
        manifest = _load_json(out / "quality_manifest.json")
        encoding = manifest["video_encoding"]["head_rgb"]
        assert encoding["frames"] == self.N_FRAMES
        assert encoding["reencoded"] is False
        assert encoding["codec"] == "h264"

        assert manifest["source"]["episode_index"] == index
        assert manifest["source"]["codebase_version"] == "v3.0"
        assert manifest["tasks"] == ["pick", "place"]
        meta = _load_json(out / "meta.json")
        assert meta["episode_id"] == f"episode_{index:06d}"
        assert meta["frame_count"] == self.N_FRAMES
        assert meta["instruction"] == "pick; place"
        assert _load_json(out / "instructions.json")["sub_instructions"] == [
            {
                "instruction": "pick",
                "start_frame": 0,
                "end_frame": 5,
                "frame_count": 6,
            },
            {
                "instruction": "place",
                "start_frame": 6,
                "end_frame": 11,
                "frame_count": 6,
            },
        ]

    def test_segment_not_starting_on_key_frame_is_reencoded(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        # Encoding all episodes in one pass leaves a key frame only at the
        # start of the file, so later episodes cannot be copied out.
        shared = _view(root).video_path(HEAD_KEY)
        testing.write_test_video(
            shared,
            np.concatenate(
                [
                    fixtures.synthetic_frames(index, self.N_FRAMES)
                    for index in range(self.N_EPISODES)
                ]
            ),
            fps=self.FPS,
        )
        report, out = _convert(tmp_path, root, 1)
        assert report.execution_status == "completed", report.error
        assert any("re-encoded" in warning for warning in report.warnings)
        manifest = _load_json(out / "quality_manifest.json")
        assert manifest["video_encoding"]["head_rgb"]["reencoded"] is True
        frames = _decode(out / "head_rgb.mp4")
        expected = fixtures.synthetic_frames(1, self.N_FRAMES)
        # The segment is encoded again with a lossy setting, so the pixel
        # values are close to, not equal to, the source.
        assert _pixel_error(frames, expected) <= 5 * PIXEL_TOLERANCE

    def test_missing_episode_metadata_is_reported(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        episode = _episode(root, 1)
        _remove_tree(root / "meta" / "episodes")
        converter = converter_lib.LerobotConverter()
        report = converter.convert(episode, tmp_path / "out", {})
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"
        assert "meta/episodes" in report.error["message"]
        # The digest inputs are still listed, so the run can go on.
        assert converter.input_assets(episode, {})

    def test_undeclared_episode_is_reported(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        report, _ = _convert(tmp_path, root, 9)
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"

    def test_missing_video_file_is_reported(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        _view(root).video_path(HEAD_KEY).unlink()
        report, out = _convert(tmp_path, root, 2)
        assert report.execution_status == "completed", report.error
        assert any("video missing" in warning for warning in report.warnings)
        assert not (out / "head_rgb.mp4").exists()
        assert torch.load(out / "state.pt")["action"][0, 0].item() == 200

    def test_corrupt_video_file_is_reported(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        _view(root).video_path(HEAD_KEY).write_bytes(b"\x00" * 64)
        report, _ = _convert(tmp_path, root, 1)
        assert report.execution_status == "error"
        assert report.error["kind"] == "data_defect"

    def test_dataset_without_videos(self, tmp_path: pathlib.Path) -> None:
        root = fixtures.make_lerobot_dataset(
            tmp_path / "nov", version="v3.0", n_episodes=2, with_video=False
        )
        report, out = _convert(tmp_path, root, 1)
        assert report.execution_status == "completed", report.error
        assert any("video missing" in warning for warning in report.warnings)
        assert not list(out.glob("*.mp4"))

    def test_cache_keeps_episodes_of_a_shared_file_apart(
        self, tmp_path: pathlib.Path, root: pathlib.Path
    ) -> None:
        # Episodes of one shared file have the same URI, metadata and
        # videos; their cache entries must still differ.
        converter = converter_lib.LerobotConverter()
        params = converter.resolve_params({})
        orchestrator = convert.ConvertOrchestrator(
            cache_dir=str(tmp_path / "cache")
        )
        for expect_hit in (False, True):
            for index in range(self.N_EPISODES):
                outcome = orchestrator.ensure(
                    _episode(root, index), _converter_info(), params
                )
                assert outcome.report.execution_status == "completed"
                assert outcome.cache_hit is expect_hit
                state = torch.load(pathlib.Path(outcome.mbdf_uri) / "state.pt")
                assert state["action"][0, 0].item() == index * 100


@pytest.mark.parametrize("version", VERSIONS)
def test_runner_converts_with_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    testing.install_fake_entry_points(
        monkeypatch,
        operators={
            "fmt010": (
                "audition.operators.fmt_timeline.fmt010",
                "TimestampMonotonicityCheck",
            )
        },
        converters=CONVERTER_ENTRY,
    )
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version=version, n_episodes=2
    )
    cache = tmp_path / "cache"
    first = runner_lib.Runner(ops=["FMT-010"], cache_dir=str(cache)).run(
        str(root), format="lerobot"
    )
    assert len(first.episodes) == 2
    for episode in first.episodes:
        assert episode.conversion.execution_status == "completed"
        assert episode.operators[0].verdict == "pass"
    # Each episode has its own cache entry, holding its own rows.
    manifests = list(cache.rglob("MANIFEST.json"))
    assert len(manifests) == 2
    first_actions = sorted(
        torch.load(manifest.parent / "state.pt")["action"][0, 0].item()
        for manifest in manifests
    )
    assert first_actions == [0.0, 100.0]
    second = runner_lib.Runner(ops=["FMT-010"], cache_dir=str(cache)).run(
        str(root), format="lerobot"
    )
    assert all(
        episode.conversion.converter["selected_by"] == "cache"
        for episode in second.episodes
    )


def test_package_reexports_public_symbols() -> None:
    assert lerobot_pkg.LerobotConverter is converter_lib.LerobotConverter
    assert lerobot_pkg.LerobotView is view_lib.LerobotView
    assert lerobot_pkg.open_layout is layout_lib.open_layout
    assert lerobot_pkg.LayoutV2 is layout_lib.LayoutV2
    assert lerobot_pkg.LayoutV3 is layout_lib.LayoutV3
    assert lerobot_pkg.supported_versions() == ("v2", "v3")


def test_entry_point_registered() -> None:
    converters = {
        info.converter_id: info for info in registry.discover_converters()
    }
    assert converters["lerobot-to-mbdf"].cls is converter_lib.LerobotConverter


# Real-sample smoke lives in test_realdata_lerobot_v3.py (env-gated).


class TestInputAssetsErrors:
    """Unreadable data gives no assets; a code error is not swallowed."""

    def test_missing_dataset_root_gives_no_assets(
        self, tmp_path: pathlib.Path
    ) -> None:
        orphan = tmp_path / "episode_000000.parquet"
        orphan.write_bytes(b"")
        episode = inputs.EpisodeInput(
            input_id="episode_000000",
            episode_id="episode_000000",
            uri=orphan.as_posix(),
            format="lerobot",
        )
        converter = converter_lib.LerobotConverter()
        assert converter.input_assets(episode, {}) == []

    def test_code_error_propagates(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = fixtures.make_lerobot_dataset(tmp_path / "ds")

        def broken(self):
            raise TypeError("layout bug")

        monkeypatch.setattr(layout_lib.DatasetLayout, "meta_files", broken)
        with pytest.raises(TypeError, match="layout bug"):
            converter_lib.LerobotConverter().input_assets(_episode(root), {})


def test_episode_metadata_calibration_and_instruction_levels(tmp_path):
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version="v3.0")
    path = next((root / "meta/episodes").rglob("*.parquet"))
    table = pq.read_table(path)
    metadata = {
        "camera_intrinsics/head_rgb": [32.0, 33.0, 16.0, 12.0],
        "camera_intrinsics_parameter_names/head_rgb": ["fx", "fy", "cx", "cy"],
        "camera_parent_frame/head_rgb": "head",
        "camera_model/head_rgb": "pinhole",
        "camera_extrinsics/T_head_head_rgb": np.eye(4).flatten().tolist(),
        "calibration/matrix_layout": "row-major",
        "calibration/transform_convention": (
            "p_parent = T_parent_camera @ p_camera"
        ),
        "camera_calibration_resolution/head_rgb": [128, 96],
        "instruction_segments": [
            {
                "instruction_key": "fine_ch",
                "instruction": "reach",
                "start_frame": 0,
                "end_frame": 5,
            },
            {
                "instruction_key": "fine_ch",
                "instruction": "lift",
                "start_frame": 6,
                "end_frame": 10,
            },
        ],
    }
    for key, value in metadata.items():
        table = table.append_column(key, pa.array([value]))
    pq.write_table(table, path)
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["subtask_annotation"] = {
        "default_level": "fine",
        "end_frame_inclusive": True,
    }
    info_path.write_text(json.dumps(info))
    report, out = _convert(tmp_path, root)
    assert report.execution_status == "completed", report.error
    camera = torch.load(out / "camera.pt")["head_rgb"]
    assert camera["intrinsic"].tolist() == [
        [32.0, 0.0, 16.0],
        [0.0, 33.0, 12.0],
        [0.0, 0.0, 1.0],
    ]
    assert np.array_equal(camera["extrinsic"].reshape(-1, 4, 4)[0], np.eye(4))
    instructions = _load_json(out / "instructions.json")
    assert instructions["sub_instructions"] == instructions["fine_ch"]
    assert [s["end_frame"] for s in instructions["fine_ch"]] == [5, 10]
    assert _load_json(out / "segments.json")[-1] == {"start": 6, "end": 11}


def test_named_robot_state_channels(tmp_path):
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version="v3.0", state_dim=4
    )
    path = root / "meta/info.json"
    info = _load_json(path)
    info["features"]["observation.state"]["names"] = [
        "right_gripper",
        "left_arm_joint_1",
        "left_gripper",
        "left_arm_joint_0",
    ]
    path.write_text(json.dumps(info))
    report, out = _convert(tmp_path, root)
    assert report.execution_status == "completed", report.error
    state = torch.load(out / "state.pt")
    assert torch.equal(
        state["observation.state.left_arm_joints"],
        state["observation.state"][:, [3, 1]],
    )
    assert torch.equal(
        state["observation.state.right_gripper"],
        state["observation.state"][:, [0]],
    )
    inventory = autoprofile.inspect_episode(
        mbdf_view.MbdfView(str(out), "episode_000000")
    )
    assert inventory.motion == ["observation.state"]


def test_native_rot6d_survives_conversion_and_profile(tmp_path):
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version="v3.0")
    path = fixtures.episode_parquet(root)
    table = pq.read_table(path)
    # Deliberately interleave the rotation columns and translation coordinates.
    names = ["r01", "r10", "y", "x", "r00", "r20", "r11", "z", "r21"]
    row = [0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0]
    table = table.append_column(
        "observation.eef", pa.array([row] * table.num_rows)
    )
    pq.write_table(table, path)
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["features"]["observation.eef"] = {
        "dtype": "float32",
        "shape": [9],
        "names": [f"left_{name}" for name in names],
    }
    info_path.write_text(json.dumps(info))
    report, out = _convert(tmp_path, root)
    assert report.execution_status == "completed", report.error
    view = mbdf_view.MbdfView(str(out), "episode_000000")
    assert view.load_signal("observation.eef.left")[0].tolist() == [
        1,
        2,
        3,
        1,
        0,
        0,
        0,
        1,
        0,
    ]
    inventory = autoprofile.inspect_episode(view)
    profile = autoprofile.build_profile(
        inventory, ["FMT-007", "EXT-007", "EXT-009"]
    )
    assert profile["params"]["FMT-007"]["layout"] == "rot6d"
    assert profile["params"]["EXT-007"]["channels"][0]["layout"] == "xyz_rot6d"
    assert profile["params"]["EXT-009"]["pose_layout"] == "xyz_rot6d"


def test_relative_path_digest_tracks_episode_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = fixtures.make_lerobot_dataset(pathlib.Path("ds"), version="v3.0")
    converter = converter_lib.LerobotConverter()
    ep = _episode(root)

    def digest():
        return inputs.compute_input_digest(
            ep.uri, extra_paths=converter.input_assets(ep, {})
        )

    before = digest()
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["fps"] += 1
    info_path.write_text(json.dumps(info))
    assert digest() != before


def test_annotation_bookkeeping_columns_are_not_signals(tmp_path):
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version="v3.0")
    path = fixtures.episode_parquet(root)
    table = pq.read_table(path)
    rows = table.num_rows
    columns = {
        "subtask_index": pa.array([0] * rows, pa.int64()),
        "task_index_fine": pa.array([0] * rows, pa.int64()),
        "subtask_is_valid": pa.array([True] * rows, pa.bool_()),
        # A measurement that only shares the prefix stays a signal.
        "subtask_progress": pa.array([0.5] * rows, pa.float32()),
    }
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    for name, column in columns.items():
        table = table.append_column(name, column)
        info["features"][name] = {
            "dtype": str(column.type),
            "shape": [1],
            "names": None,
        }
    pq.write_table(table, path)
    info_path.write_text(json.dumps(info))

    report, out = _convert(tmp_path, root)
    assert report.execution_status == "completed", report.error
    state = torch.load(out / "state.pt")
    assert "subtask_progress" in state
    assert not {"subtask_index", "task_index_fine", "subtask_is_valid"} & set(
        state
    )

    # Naming a bookkeeping column explicitly still exports it.
    report, out = _convert(
        tmp_path / "explicit",
        root,
        state_columns=["observation.state", "subtask_index"],
    )
    assert report.execution_status == "completed", report.error
    assert "subtask_index" in torch.load(out / "state.pt")


def test_v3_task_index_table_follows_metadata_declaration(tmp_path):
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version="v3.0")
    path = root / "meta/chunk_000/tasks.parquet"
    path.parent.mkdir()
    pq.write_table(pa.table({"task_index": [0], "task": ["declared"]}), path)
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["subtask_annotation"] = {
        "index_tables": {"task_index": "meta/chunk_000/tasks.parquet"}
    }
    info_path.write_text(json.dumps(info))
    view = _view(root)
    assert view.meta_paths()["tasks"] == path
    assert view.read_meta("tasks") == {0: "declared"}
    assert view.container_info()["meta_present"]["tasks"]
    path.unlink()
    assert not view.container_info()["meta_present"]["tasks"]
    with pytest.raises(status.DataDefectError, match="chunk_000/tasks.parquet"):
        _view(root).read_meta("tasks")


def test_v3_task_index_table_must_belong_to_dataset(tmp_path):
    root = fixtures.make_lerobot_dataset(tmp_path / "ds", version="v3.0")
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["subtask_annotation"] = {"index_tables": {"task_index": "../tasks"}}
    info_path.write_text(json.dumps(info))
    with pytest.raises(status.DataDefectError, match="task_index"):
        _view(root).read_meta("tasks")


@pytest.mark.parametrize(
    ("default", "inclusive", "fine_key"),
    [("fine", True, "task_index_fine"), ("medium", False, "subtask_index")],
)
def test_v3_indexed_instruction_levels(tmp_path, default, inclusive, fine_key):
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version="v3.0", n_episodes=2, with_video=False
    )
    data_file = next((root / "data").rglob("*.parquet"))
    table = pq.read_table(data_file)
    labels = [
        0 if ep == 0 else 1 if frame < 4 else 2
        for ep, frame in zip(
            table["episode_index"].to_pylist(),
            table["frame_index"].to_pylist(),
            strict=True,
        )
    ]
    pq.write_table(table.append_column(fine_key, pa.array(labels)), data_file)
    fine = root / "fine.parquet"
    medium = root / "medium.parquet"
    offset = 0 if inclusive else 1
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1, 1],
                "start_frame": [0, 0, 8],
                "end_frame": [11 + offset, 4 + offset, 11 + offset],
                "subtask": ["other episode", "reach", "lift"],
                "subtask_index": [0, 1, 2],
            }
        ),
        fine,
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [1],
                "start_frame": [0],
                "end_frame": [11 + offset],
                "medium": ["pick up"],
            }
        ),
        medium,
    )
    path = root / "meta/info.json"
    info = _load_json(path)
    info["subtask_annotation"] = {
        "default_level": default,
        "end_frame_inclusive": inclusive,
        "index_tables": {fine_key: fine.name, "task_index_medium": medium.name},
    }
    path.write_text(json.dumps(info))
    report, out = _convert(tmp_path, root, index=1)
    assert report.execution_status == "completed", report.error
    levels = _load_json(out / "instructions.json")
    assert [row["instruction"] for row in levels["fine_en"]] == [
        "reach",
        "lift",
    ]
    assert [row["instruction"] for row in levels["medium_en"]] == ["pick up"]
    # Per-frame labels cover four and eight frames, independent of the
    # supplied interval boundaries. Preserve the source evidence on conversion.
    assert [row["frame_count"] for row in levels["fine_en"]] == [4, 8]
    assert "frame_count" not in levels["medium_en"][0]
    assert levels["sub_instructions"] == levels[f"{default}_en"]
    assert {"fine_en", "medium_en"} <= set(
        _load_json(out / "meta.json")["instruction_keys"]
    )
    expected = (
        [{"start": 0, "end": 5}, {"start": 8, "end": 12}]
        if default == "fine"
        else [{"start": 0, "end": 12}]
    )
    assert _load_json(out / "segments.json") == expected
    assert {fine, medium} <= set(_view(root).layout.meta_files())
    if default == "medium":
        # Episode zero has a fine interval but no selected medium interval.
        report, empty = _convert(tmp_path, root, index=0)
        assert report.execution_status == "completed", report.error
        levels = _load_json(empty / "instructions.json")
        assert levels["sub_instructions"] == levels["medium_en"] == []
        assert not (empty / "segments.json").exists()
    medium.unlink()
    report, _ = _convert(tmp_path / "missing", root, index=1)
    assert report.execution_status != "completed"
    assert "medium.parquet" in str(report.error)


def test_episode_metadata_keys_preserve_source_values(tmp_path):
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version="v3.0", n_episodes=2, with_video=False
    )
    path = next((root / "meta/episodes").rglob("*.parquet"))
    table = pq.read_table(path)
    table = table.append_column("rig_id", pa.array(["left", "right"]))
    pq.write_table(table, path)
    report, out = _convert(tmp_path, root, index=1)
    assert report.execution_status == "completed", report.error
    assert _load_json(out / "meta.json")["_custom_meta"] == {"rig_id": "right"}

    report, out = _convert(
        tmp_path, root, index=0, episode_metadata_keys=["tasks", "absent"]
    )
    assert report.execution_status == "completed", report.error
    assert _load_json(out / "meta.json")["_custom_meta"] == {
        "tasks": table.column("tasks")[0].as_py()
    }


@pytest.mark.parametrize("damage", ["schema", "labels", "absent_id"])
def test_indexed_frame_count_uses_readable_independent_labels(
    tmp_path, damage, monkeypatch
):
    root = fixtures.make_lerobot_dataset(
        tmp_path / "ds", version="v3.0", with_video=False
    )
    info_path = root / "meta/info.json"
    info = _load_json(info_path)
    info["subtask_annotation"] = {
        "end_frame_inclusive": True,
        "index_tables": {"subtask_index": "fine.parquet"},
    }
    info_path.write_text(json.dumps(info))
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "subtask_index": [9],
                "start_frame": [0],
                "end_frame": [3],
                "subtask": ["reach"],
            }
        ),
        root / "fine.parquet",
    )
    layout = _view(root).layout
    data = layout.data_path(0)
    table = pq.read_table(data)
    pq.write_table(
        table.append_column("subtask_index", pa.array([1] * len(table))), data
    )
    if damage == "absent_id":
        levels, _ = layout.instruction_levels(0)
        assert levels["fine"][0]["frame_count"] == 0
        return
    if damage == "schema":
        data.write_bytes(b"not parquet")
    else:
        read_table = pq.read_table

        def damaged_column(path, **kwargs):
            if path == data and kwargs.get("columns") == ["subtask_index"]:
                raise OSError("unreadable column chunk")
            return read_table(path, **kwargs)

        monkeypatch.setattr(pq, "read_table", damaged_column)
    with pytest.raises(status.DataDefectError) as error:
        layout.instruction_levels(0)
    assert error.value.observed == {
        "path": str(data),
        "episode_index": 0,
        "label": "subtask_index",
    }
    report, _ = _convert(tmp_path, root)
    assert report.error["kind"] == "data_defect"
