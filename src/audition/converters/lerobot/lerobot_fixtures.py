# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Synthetic LeRobot datasets for tests.

`make_lerobot_dataset` writes a small dataset in either on-disk layout:

*   **v2.x** (the default): one Parquet file and one video file per
    episode, `meta/episodes.jsonl` and `meta/tasks.jsonl`.
*   **v3.0**: every episode concatenated into one shared Parquet file and
    one shared video file per camera, `meta/episodes/chunk-000/
    file-000.parquet` and `meta/tasks.parquet`, as the official writer
    produces them.

The same defect-injection options apply to both layouts, so one test can be
run against either by changing only the `version` argument.
"""

from collections.abc import Sequence
import dataclasses
import json
import pathlib
import tempfile
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audition.converters.lerobot import layout as layout_lib
from audition.tools import testing

STATE_KEY = "observation.state"
ACTION_KEY = "action"

# Static calibration for the default camera: a pinhole intrinsic and a
# translated extrinsic declared as camera-to-world.
SAMPLE_CALIBRATION = {
    "head_rgb": {
        "intrinsic": [[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]],
        "extrinsic": [
            [1.0, 0.0, 0.0, 0.1],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "maps_from": "head_rgb",
        "maps_to": "torso_link3",
        "convention": "c2w",
    }
}

_FRAME_SIZE = 16
# Signal values of consecutive episodes differ by this amount.
_EPISODE_VALUE_STEP = 100
_V2_DATA_FILE = "data/chunk-000/episode_{episode:06d}.parquet"
_V2_VIDEO_FILE = "videos/chunk-000/{video_key}/episode_{episode:06d}.mp4"
_V3_DATA_FILE = "data/chunk-000/file-000.parquet"
_V3_VIDEO_FILE = "videos/{video_key}/chunk-000/file-000.mp4"
_V3_EPISODES_FILE = "meta/episodes/chunk-000/file-000.parquet"
_V2_DATA_TEMPLATE = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
_V2_VIDEO_TEMPLATE = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/"
    "episode_{episode_index:06d}.mp4"
)
_V3_DATA_TEMPLATE = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_V3_VIDEO_TEMPLATE = (
    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
)
_SCALAR_FEATURE = {"shape": [1], "names": None}
# The official v3.0 writer stores the task text as the pandas index of the
# task table, which Parquet keeps as this column.
_TASK_TEXT_COLUMN = "__index_level_0__"
_STATISTICS = ("min", "max", "mean", "std")


@dataclasses.dataclass(frozen=True)
class _Options:
    """Resolved arguments of `make_lerobot_dataset`."""

    n_episodes: int
    n_frames: int
    fps: int
    state_dim: int
    cameras: tuple[str, ...]
    version: str
    tasks: tuple[str, ...]
    with_video: bool
    nan_frames: tuple[int, ...]
    ts_backward: int | None
    ts_duplicate: int | None
    drop_video: tuple[str, ...]
    truncate_parquet: bool
    meta_length: int | None
    ragged_state_frame: int | None
    video_frames: int
    drop_timestamp: bool

    @property
    def is_v3(self) -> bool:
        """Whether the dataset uses the shared-file v3.0 layout."""
        return self.version.startswith("v3")

    @property
    def declared_length(self) -> int:
        """Episode length recorded in the episode metadata."""
        if self.meta_length is not None:
            return self.meta_length
        return self.n_frames

    @property
    def written_cameras(self) -> tuple[str, ...]:
        """Cameras whose video files are written."""
        if not self.with_video:
            return ()
        return tuple(c for c in self.cameras if c not in self.drop_video)


def make_lerobot_dataset(
    root: pathlib.Path | str,
    *,
    n_episodes: int = 1,
    n_frames: int = 12,
    fps: int = 15,
    state_dim: int = 4,
    cameras: Sequence[str] = ("head_rgb",),
    version: str = "v2.1",
    task: str = "pick up the cube",
    tasks: Sequence[str] | None = None,
    with_video: bool = True,
    nan_frames: Sequence[int] = (),
    ts_backward: int | None = None,
    ts_duplicate: int | None = None,
    drop_video: Sequence[str] = (),
    truncate_parquet: bool = False,
    meta_length: int | None = None,
    ragged_state_frame: int | None = None,
    video_frames: int | None = None,
    drop_timestamp: bool = False,
) -> pathlib.Path:
    """Writes a synthetic LeRobot dataset and returns its root.

    Every episode has the same number of frames. Frame options (`nan_frames`,
    `ts_backward`, `ts_duplicate`, `ragged_state_frame`) are frame indices
    within an episode and apply to every episode.

    Args:
        root: Directory to create the dataset in.
        n_episodes: Number of episodes.
        n_frames: Number of rows (frames) per episode.
        fps: Frame rate of the data and the videos.
        state_dim: Width of the `observation.state` and `action` vectors.
        cameras: Camera names; the video key of a camera is
            `observation.images.<camera>`.
        version: Declared `codebase_version`. A version starting with `v3`
            selects the shared-file layout; any other value, including
            unsupported ones, is written in the per-episode v2.x layout.
        task: Task text when every frame of an episode has the same task.
        tasks: Task texts of an episode with several tasks. The frames of
            each episode are split into one contiguous run of `task_index`
            per text, in order. Overrides `task`.
        with_video: Whether to write video files. When False the video
            features are still declared, and the v3.0 episode metadata has
            no video columns.
        nan_frames: Frames whose first `observation.state` element is NaN.
        ts_backward: Frame whose timestamp steps back by half a period.
        ts_duplicate: Frame whose timestamp repeats the previous one.
        drop_video: Cameras whose video file is not written although the
            metadata still refers to it.
        truncate_parquet: Whether to cut the data file in half. In v3.0 the
            shared file is cut, which damages every episode.
        meta_length: Episode length to declare instead of the true one.
        ragged_state_frame: Frame whose `observation.state` has one element
            less than the others.
        video_frames: Number of video frames per episode; defaults to
            `n_frames`.
        drop_timestamp: Whether to leave out the `timestamp` column.

    Returns:
        The dataset root.
    """
    options = _Options(
        n_episodes=n_episodes,
        n_frames=n_frames,
        fps=fps,
        state_dim=state_dim,
        cameras=tuple(cameras),
        version=version,
        tasks=tuple(tasks) if tasks else (task,),
        with_video=with_video,
        nan_frames=tuple(nan_frames),
        ts_backward=ts_backward,
        ts_duplicate=ts_duplicate,
        drop_video=tuple(drop_video),
        truncate_parquet=truncate_parquet,
        meta_length=meta_length,
        ragged_state_frame=ragged_state_frame,
        video_frames=n_frames if video_frames is None else video_frames,
        drop_timestamp=drop_timestamp,
    )
    root = pathlib.Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    _write_json(root / "meta" / "info.json", _info(options))
    if options.is_v3:
        _write_v3(root, options)
    else:
        _write_v2(root, options)
    return root


def episode_parquet(root: pathlib.Path | str, e: int = 0) -> pathlib.Path:
    """Returns the Parquet file that holds the rows of an episode.

    Args:
        root: Root of a dataset written by `make_lerobot_dataset`.
        e: Episode index.

    Returns:
        The per-episode file of a v2.x dataset, or the shared data file of
        a v3.0 dataset. The file does not have to exist. When the version
        cannot be read from `meta/info.json`, the layout is recognized by
        the presence of the shared data file.
    """
    root = pathlib.Path(root)
    shared = root / _V3_DATA_FILE
    version = layout_lib.codebase_version(root)
    is_v3 = shared.is_file() if version is None else version.startswith("v3")
    return shared if is_v3 else root / _V2_DATA_FILE.format(episode=e)


def video_key(camera: str) -> str:
    """Returns the video feature key of a camera."""
    return f"observation.images.{camera}"


def synthetic_frames(episode: int, count: int) -> np.ndarray:
    """Returns the video frames the fixture encodes for an episode.

    Each frame is a single color whose channel and level depend on the
    frame index and on the episode, so a frame can be attributed to its
    episode after decoding.

    Args:
        episode: Episode index.
        count: Number of frames.

    Returns:
        An array of shape `[count, 16, 16, 3]` and dtype uint8.
    """
    frames = np.zeros((count, _FRAME_SIZE, _FRAME_SIZE, 3), dtype=np.uint8)
    for i in range(count):
        frames[i, :, :, i % 3] = (i * 17 + episode * 60) % 255
    return frames


def task_indices(n_frames: int, n_tasks: int) -> list[int]:
    """Returns the per-frame task index of an episode.

    The frames are split into `n_tasks` contiguous runs of nearly equal
    length, numbered from zero.
    """
    return [i * n_tasks // n_frames for i in range(n_frames)]


def _write_json(path: pathlib.Path, document: Any) -> None:
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")


def _features(options: _Options) -> dict[str, Any]:
    """Builds the `features` declaration of `meta/info.json`."""
    vector = {"dtype": "float32", "shape": [options.state_dim], "names": None}
    features: dict[str, Any] = {
        STATE_KEY: dict(vector),
        ACTION_KEY: dict(vector),
        "timestamp": {"dtype": "float32", **_SCALAR_FEATURE},
    }
    for column in ("frame_index", "episode_index", "index", "task_index"):
        features[column] = {"dtype": "int64", **_SCALAR_FEATURE}
    video_info: dict[str, Any] = {
        "video.fps": float(options.fps),
        "video.height": _FRAME_SIZE,
        "video.width": _FRAME_SIZE,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
    }
    channel_name = "channel"
    if options.is_v3:
        video_info.update(
            {
                "video.is_depth_map": False,
                "video.channels": 3,
                "has_audio": False,
            }
        )
        channel_name = "channels"
    for camera in options.cameras:
        features[video_key(camera)] = {
            "dtype": "video",
            "shape": [_FRAME_SIZE, _FRAME_SIZE, 3],
            "names": ["height", "width", channel_name],
            "info": dict(video_info),
        }
    return features


def _info(options: _Options) -> dict[str, Any]:
    """Builds `meta/info.json` with the path templates of the layout."""
    info: dict[str, Any] = {
        "codebase_version": options.version,
        "robot_type": "synthetic",
        "fps": options.fps,
        "total_episodes": options.n_episodes,
        "total_frames": options.n_episodes * options.n_frames,
        "total_tasks": len(options.tasks),
        "chunks_size": 1000,
    }
    if options.is_v3:
        info.update(
            {
                "data_files_size_in_mb": 100,
                "video_files_size_in_mb": 200,
                "splits": {"train": f"0:{options.n_episodes}"},
                "data_path": _V3_DATA_TEMPLATE,
                "video_path": _V3_VIDEO_TEMPLATE,
            }
        )
    else:
        info.update(
            {
                "total_chunks": 1,
                "data_path": _V2_DATA_TEMPLATE,
                "video_path": _V2_VIDEO_TEMPLATE,
            }
        )
    info["features"] = _features(options)
    return info


def _timestamps(options: _Options) -> np.ndarray:
    """Returns the per-episode timestamps with the requested defects."""
    stamps = np.arange(options.n_frames, dtype=np.float64) / options.fps
    if options.ts_backward is not None:
        frame = options.ts_backward
        stamps[frame] = stamps[frame - 1] - 0.5 / options.fps
    if options.ts_duplicate is not None:
        frame = options.ts_duplicate
        stamps[frame] = stamps[frame - 1]
    return stamps


def _action_rows(options: _Options, episode: int) -> list[list[float]]:
    """Returns the `action` rows of an episode."""
    return [
        [float(episode * _EPISODE_VALUE_STEP + i)] * options.state_dim
        for i in range(options.n_frames)
    ]


def _episode_table(options: _Options, episode: int) -> pa.Table:
    """Builds the rows of one episode.

    Signal values grow with the frame index and are offset per episode, so
    rows read from a shared file can be attributed to their episode.

    The official v3.0 writer stores fixed-width vectors as fixed-size lists.
    The v3.0 table does the same unless a ragged row is requested, which a
    fixed-size list cannot represent.
    """
    n_frames = options.n_frames
    offset = episode * _EPISODE_VALUE_STEP
    state = [
        [float(offset + i + d * 0.1) for d in range(options.state_dim)]
        for i in range(n_frames)
    ]
    for frame in options.nan_frames:
        state[frame][0] = float("nan")
    if options.ragged_state_frame is not None:
        state[options.ragged_state_frame].pop()
    fixed_width = options.is_v3 and options.ragged_state_frame is None
    vector = pa.list_(pa.float32(), options.state_dim if fixed_width else -1)
    first = episode * n_frames
    columns = {
        STATE_KEY: pa.array(state, type=vector),
        ACTION_KEY: pa.array(_action_rows(options, episode), type=vector),
        "frame_index": pa.array(range(n_frames), type=pa.int64()),
        "episode_index": pa.array([episode] * n_frames, type=pa.int64()),
        "index": pa.array(range(first, first + n_frames), type=pa.int64()),
        "task_index": pa.array(
            task_indices(n_frames, len(options.tasks)), type=pa.int64()
        ),
    }
    if not options.drop_timestamp:
        columns["timestamp"] = pa.array(_timestamps(options), type=pa.float32())
    return pa.table(columns)


def _write_table(
    path: pathlib.Path, table: pa.Table, options: _Options
) -> None:
    """Writes a data file, cutting it in half when truncation is requested."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))
    if options.truncate_parquet:
        content = path.read_bytes()
        path.write_bytes(content[: len(content) // 2])


def _write_v2(root: pathlib.Path, options: _Options) -> None:
    """Writes metadata, data and videos in the per-episode v2.x layout."""
    meta = root / "meta"
    task_lines = [
        json.dumps({"task_index": index, "task": text})
        for index, text in enumerate(options.tasks)
    ]
    (meta / "tasks.jsonl").write_text(
        "".join(line + "\n" for line in task_lines), encoding="utf-8"
    )
    episode_lines = [
        json.dumps(
            {
                "episode_index": episode,
                "tasks": list(options.tasks),
                "length": options.declared_length,
            }
        )
        for episode in range(options.n_episodes)
    ]
    (meta / "episodes.jsonl").write_text(
        "".join(line + "\n" for line in episode_lines), encoding="utf-8"
    )
    for episode in range(options.n_episodes):
        _write_table(
            root / _V2_DATA_FILE.format(episode=episode),
            _episode_table(options, episode),
            options,
        )
        for camera in options.written_cameras:
            target = root / _V2_VIDEO_FILE.format(
                video_key=video_key(camera), episode=episode
            )
            testing.write_test_video(
                target,
                synthetic_frames(episode, options.video_frames),
                fps=options.fps,
            )


def _write_v3(root: pathlib.Path, options: _Options) -> None:
    """Writes metadata, data and videos in the shared-file v3.0 layout."""
    tables = [
        _episode_table(options, episode)
        for episode in range(options.n_episodes)
    ]
    _write_table(root / _V3_DATA_FILE, pa.concat_tables(tables), options)
    for camera in options.written_cameras:
        _write_shared_video(
            root / _V3_VIDEO_FILE.format(video_key=video_key(camera)), options
        )
    _write_v3_tasks(root / "meta" / "tasks.parquet", options)
    episodes_file = root / _V3_EPISODES_FILE
    episodes_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_v3_episode_records(options), str(episodes_file))


def _write_shared_video(target: pathlib.Path, options: _Options) -> None:
    """Writes the episodes of one camera back to back into one video file.

    Each episode is encoded on its own and the packets are then joined, so
    every episode starts on a key frame and can be cut out again without
    re-encoding.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        parts = []
        for episode in range(options.n_episodes):
            part = pathlib.Path(scratch) / f"episode_{episode:06d}.mp4"
            testing.write_test_video(
                part,
                synthetic_frames(episode, options.video_frames),
                fps=options.fps,
            )
            parts.append(part)
        _concatenate_videos(parts, target)


def _concatenate_videos(
    parts: Sequence[pathlib.Path], target: pathlib.Path
) -> None:
    """Joins video files that share one encoding by copying their packets."""
    with av.open(str(target), "w") as output:
        out_stream = None
        offset = 0
        for part in parts:
            with av.open(str(part)) as container:
                stream = container.streams.video[0]
                if out_stream is None:
                    out_stream = output.add_stream_from_template(stream)
                end = offset
                for packet in container.demux(stream):
                    # The demuxer ends with an empty flush packet.
                    if packet.dts is None or packet.pts is None:
                        continue
                    packet.pts += offset
                    packet.dts += offset
                    end = max(end, packet.pts + packet.duration)
                    packet.stream = out_stream
                    output.mux(packet)
                offset = end


def _write_v3_tasks(path: pathlib.Path, options: _Options) -> None:
    """Writes `meta/tasks.parquet` as a pandas frame indexed by task text."""
    pandas_metadata = {
        "index_columns": [_TASK_TEXT_COLUMN],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": None,
                "field_name": _TASK_TEXT_COLUMN,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
    }
    table = pa.table(
        {
            "task_index": pa.array(range(len(options.tasks)), type=pa.int64()),
            _TASK_TEXT_COLUMN: pa.array(options.tasks, type=pa.string()),
        }
    )
    table = table.replace_schema_metadata(
        {"pandas": json.dumps(pandas_metadata)}
    )
    pq.write_table(table, str(path))


def _v3_episode_records(options: _Options) -> pa.Table:
    """Builds the per-episode metadata table of a v3.0 dataset.

    The columns follow the official writer: the location of the episode
    rows, the time span of the episode in each shared video, per-episode
    feature statistics and the location of the record itself.
    """
    episodes = range(options.n_episodes)
    zeros = pa.array([0] * options.n_episodes, type=pa.int64())
    columns: dict[str, pa.Array] = {
        "episode_index": pa.array(episodes, type=pa.int64()),
        "tasks": pa.array(
            [list(options.tasks) for _ in episodes],
            type=pa.list_(pa.string()),
        ),
        "length": pa.array(
            [options.declared_length] * options.n_episodes, type=pa.int64()
        ),
        "data/chunk_index": zeros,
        "data/file_index": zeros,
        "dataset_from_index": pa.array(
            [e * options.n_frames for e in episodes], type=pa.int64()
        ),
        "dataset_to_index": pa.array(
            [(e + 1) * options.n_frames for e in episodes], type=pa.int64()
        ),
    }
    if options.with_video:
        duration = options.video_frames / options.fps
        for camera in options.cameras:
            prefix = f"videos/{video_key(camera)}/"
            columns[prefix + "chunk_index"] = zeros
            columns[prefix + "file_index"] = zeros
            columns[prefix + "from_timestamp"] = pa.array(
                [e * duration for e in episodes], type=pa.float64()
            )
            columns[prefix + "to_timestamp"] = pa.array(
                [(e + 1) * duration for e in episodes], type=pa.float64()
            )
    actions = [
        np.asarray(_action_rows(options, e), dtype=np.float64) for e in episodes
    ]
    for statistic in _STATISTICS:
        reduce = getattr(np, statistic)
        columns[f"stats/{ACTION_KEY}/{statistic}"] = pa.array(
            [reduce(action, axis=0).tolist() for action in actions],
            type=pa.list_(pa.float64()),
        )
    columns[f"stats/{ACTION_KEY}/count"] = pa.array(
        [[options.n_frames]] * options.n_episodes, type=pa.list_(pa.int64())
    )
    columns["meta/episodes/chunk_index"] = zeros
    columns["meta/episodes/file_index"] = zeros
    return pa.table(columns)
