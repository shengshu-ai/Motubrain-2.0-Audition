# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Read-only source view of one LeRobot episode.

The view reads Parquet and metadata files directly and does not depend on
the `lerobot` package. It is lazy: nothing is read at construction time, and
metadata and the episode table are cached once loaded.

Source operators consume the view by duck typing, so they do not import this
package. The interface they rely on is:

*   `read_meta("info" | "episodes" | "tasks")`, `episode_meta()`,
    `task_texts()`, `features()`, `fps()`
*   `container_info()` for container-level integrity
*   `columns()`, `num_rows()`, `null_count(column)`, `row_lengths(column)`,
    `read_column(column)`, `read_timestamps(column)`
*   `video_keys()`, `cameras()`, `video_path(key)`, `video_segment(key)`,
    `video_feature(key)`
*   `provided_modalities` and `has_modality(name)`
"""

import pathlib
from typing import Any

import numpy as np

from audition import protocols
from audition import status
from audition.converters.lerobot import data_access
from audition.converters.lerobot import episode_metadata
from audition.converters.lerobot import layout as layout_lib

_PARQUET_MAGIC = b"PAR1"
_MIN_PARQUET_SIZE = 12
_INTRINSIC_HINT = "intrinsic"


class LerobotView(data_access.LerobotDataAccess, protocols.EpisodeView):
    """Source view of a single episode in a LeRobot v2.x or v3.0 dataset.

    Attributes:
        uri: Path of the Parquet file that holds the episode rows. In v3.0
            datasets several episodes share this file.
        episode_id: Episode identifier ending in `episode_<index>`.
    """

    format = "lerobot"

    def __init__(
        self, uri: str, episode_id: str, params: dict[str, Any] | None = None
    ):
        """Initializes the view without touching the file system.

        Args:
            uri: Path of the Parquet file that holds the episode rows.
            episode_id: Episode identifier; the episode index is parsed from
                its `episode_<index>` suffix, falling back to the file name.
            params: Resolved converter parameters (`cameras`,
                `calibration`, `intrinsic_columns`).
        """
        self.uri = str(uri)
        self.data_bindings = {}
        self.episode_id = episode_id
        self._params = dict(params or {})
        self._path = pathlib.Path(self.uri)
        self._layout: layout_lib.DatasetLayout | None = None
        self._table: Any = None

    @property
    def parquet_path(self) -> pathlib.Path:
        """Parquet file that holds the episode rows."""
        return self._path

    @property
    def layout(self) -> layout_lib.DatasetLayout:
        """Layout strategy of the dataset this episode belongs to."""
        if self._layout is None:
            root = layout_lib.find_dataset_root(self._path)
            self._layout = layout_lib.open_layout(root)
        return self._layout

    @property
    def root(self) -> pathlib.Path:
        """Dataset root directory."""
        return self.layout.root

    @property
    def episode_index(self) -> int:
        """Index of this episode within the dataset."""
        try:
            return layout_lib.episode_index_from_id(self.episode_id)
        except status.DataDefectError:
            return layout_lib.episode_index_from_id(self._path.stem)

    @property
    def info(self) -> dict[str, Any]:
        """Parsed `meta/info.json`."""
        return self.layout.info

    def meta_paths(self) -> dict[str, pathlib.Path]:
        """Returns the metadata locations of the dataset."""
        return self.layout.meta_paths()

    def read_meta(self, name: str) -> dict[Any, Any]:
        """Returns one metadata table.

        Args:
            name: `info`, `episodes` (keyed by episode index) or `tasks`
                (task index mapped to task text).

        Raises:
            ValueError: If `name` is not one of the three tables.
            status.DataDefectError: If the table is missing or unreadable.
        """
        if name == "info":
            return self.info
        if name == "episodes":
            return self.layout.episode_records()
        if name == "tasks":
            return self.layout.tasks()
        raise ValueError(f"unknown meta: {name} (info / episodes / tasks)")

    def fps(self) -> float | None:
        """Returns the declared frame rate, or None when not positive."""
        value = self.info.get("fps")
        if isinstance(value, int | float) and value > 0:
            return float(value)
        return None

    def features(self) -> dict[str, Any]:
        """Returns the `features` declaration of `meta/info.json`."""
        features = self.info.get("features")
        return features if isinstance(features, dict) else {}

    def episode_meta(self) -> dict[str, Any] | None:
        """Returns the metadata record of this episode, if declared."""
        return self.layout.episode_record(self.episode_index)

    def task_texts(self) -> list[str]:
        """Returns the task texts of this episode, in order of appearance.

        The episode record is used when it lists tasks; otherwise the
        `task_index` column is resolved through the task table.
        """
        record = self.episode_meta() or {}
        tasks = record.get("tasks")
        if isinstance(tasks, list) and tasks:
            return [str(task) for task in tasks]
        texts: list[str] = []
        for _, _, text in self.task_segments():
            if text and text not in texts:
                texts.append(text)
        return texts

    def task_segments(self) -> list[tuple[int, int, str]]:
        """Returns contiguous runs of the per-frame task annotation.

        Returns:
            `(start_frame, end_frame, text)` tuples with inclusive bounds,
            one per run of equal `task_index`. Empty when the episode has no
            `task_index` column.
        """
        if "task_index" not in self.columns():
            return []
        table = self.read_meta("tasks")
        indices = self.read_column("task_index").reshape(-1).astype(int)
        segments = []
        start = 0
        for position in range(1, len(indices) + 1):
            if position == len(indices) or indices[position] != indices[start]:
                text = table.get(int(indices[start]))
                segments.append((start, position - 1, str(text or "")))
                start = position
        return segments

    def container_info(self) -> dict[str, Any]:
        """Summarizes whether the episode container can be read.

        Returns:
            A dict with `ok`. On success it carries row, row-group and
            column counts, the file size, the declared version and which
            metadata tables exist. The row count is that of the episode,
            also when the file holds other episodes. For a dataset whose
            declared version is not supported, the counts describe the
            file and no metadata table is listed. On failure the dict
            carries `kind` (`container_corrupted` or `meta_corrupted`) and
            `error`.
        """
        path = self._path
        if not path.is_file():
            return _container_error(f"parquet file does not exist: {path}")
        try:
            size = path.stat().st_size
            with open(path, "rb") as file:
                head = file.read(4)
                file.seek(max(size - 4, 0))
                tail = file.read(4)
        except OSError as exc:
            return _container_error(f"unreadable: {exc}")
        if (
            size < _MIN_PARQUET_SIZE
            or head != _PARQUET_MAGIC
            or tail != _PARQUET_MAGIC
        ):
            return _container_error(
                "parquet magic missing (PAR1 header/footer); likely truncated"
            )
        parquet = layout_lib.require_pyarrow()
        try:
            metadata = parquet.ParquetFile(str(path)).metadata
        # pyarrow raises several footer errors.
        except Exception as exc:  # noqa: BLE001
            return _container_error(
                f"parquet footer unparseable: {type(exc).__name__}: {exc}"
            )
        summary = {
            "ok": True,
            "num_rows": int(metadata.num_rows),
            "num_row_groups": int(metadata.num_row_groups),
            "num_columns": int(metadata.num_columns),
            "file_size": size,
        }
        try:
            layout = self.layout
            meta_paths = layout.meta_paths()
        except status.DataDefectError as exc:
            return {"ok": False, "kind": "meta_corrupted", "error": exc.message}
        except status.InfrastructureError:
            # The declared version has no layout strategy, so the metadata
            # tables cannot be located. The file itself is readable; the
            # version is reported for the caller to judge.
            root = layout_lib.find_dataset_root(path)
            return {
                **summary,
                "codebase_version": layout_lib.codebase_version(root),
                "meta_present": {},
            }
        if layout.shares_data_files():
            summary["num_rows"] = self.num_rows()
        return {
            **summary,
            "codebase_version": layout.info.get("codebase_version"),
            "meta_present": {
                name: location.exists() for name, location in meta_paths.items()
            },
        }

    def columns(self) -> list[str]:
        """Returns the column names of the episode table."""
        return list(self._load_table().column_names)

    def num_rows(self) -> int:
        """Returns the number of rows (frames) of the episode."""
        return int(self._load_table().num_rows)

    def null_count(self, name: str) -> int:
        """Returns the number of null values in a column."""
        return int(self._column(name).null_count)

    def row_lengths(self, name: str) -> list[int] | None:
        """Returns the element count of each row of a list column.

        Nested lists, which store features with a multi-dimensional shape,
        are counted down to their scalar elements, so the count of a
        well-formed row equals the product of the declared feature shape.

        Args:
            name: Column name.

        Returns:
            One count per row, with -1 for null rows, or None when the
            column is scalar.
        """
        import pyarrow as pa

        column = self._column(name)
        if not (
            pa.types.is_list(column.type)
            or pa.types.is_large_list(column.type)
            or pa.types.is_fixed_size_list(column.type)
        ):
            return None
        return [
            -1 if row is None else _element_count(row)
            for row in column.to_pylist()
        ]

    def read_column(self, name: str) -> np.ndarray:
        """Reads a column as an array whose first axis is the frame index.

        Args:
            name: Column name.

        Returns:
            An array of shape `[T, ...]`. List columns become float64.

        Raises:
            KeyError: If the column does not exist.
            status.DataDefectError: If the column has null values or rows of
                unequal length.
        """
        column = self._column(name)
        if column.null_count:
            raise status.DataDefectError(
                f"column {name} has {column.null_count} null values",
                observed={"column": name, "nulls": int(column.null_count)},
            )
        lengths = self.row_lengths(name)
        if lengths is None:
            return np.asarray(column.to_numpy(zero_copy_only=False))
        if len(set(lengths)) > 1:
            raise status.DataDefectError(
                f"column {name} has inconsistent per-row lengths: "
                f"{sorted(set(lengths))[:10]}",
                observed={"column": name},
            )
        try:
            return np.asarray(column.to_pylist(), dtype=np.float64)
        except ValueError as exc:
            raise status.DataDefectError(
                f"column {name} has inconsistent nested element shapes: {exc}",
                observed={"column": name},
            ) from exc

    def read_timestamps(self, name: str = "timestamp") -> np.ndarray:
        """Reads a timestamp column as float64 seconds.

        Raises:
            KeyError: If the column does not exist.
        """
        return np.asarray(self.read_column(name), dtype=np.float64).reshape(-1)

    def video_keys(self) -> list[str]:
        """Returns the feature keys that hold videos."""
        return layout_lib.video_keys(self.info)

    def cameras(self) -> dict[str, str]:
        """Returns the selected cameras as camera name mapped to video key.

        The camera name is the last component of the video key; the full key
        is used when two keys share that component. The `cameras` converter
        parameter restricts the selection.
        """
        keys = self.video_keys()
        names = [layout_lib.camera_name(key) for key in keys]
        duplicated = {name for name in names if names.count(name) > 1}
        cameras = {}
        for key in keys:
            name = layout_lib.camera_name(key)
            chosen = key if name in duplicated else name
            cameras[layout_lib.validate_camera_name(chosen)] = key
        wanted = list(self._params.get("cameras") or [])
        if wanted:
            cameras = {
                name: key
                for name, key in cameras.items()
                if name in wanted or key in wanted
            }
        return cameras

    def video_segment(self, video_key: str) -> layout_lib.VideoSegment:
        """Returns where the frames of this episode are stored."""
        return self.layout.video_segment(self.episode_index, video_key)

    def video_path(self, video_key: str) -> pathlib.Path:
        """Returns the video file that holds the frames of this episode."""
        return self.video_segment(video_key).path

    def video_feature(self, video_key: str) -> dict[str, Any]:
        """Returns the declared video properties of a video key."""
        feature = self.features().get(video_key) or {}
        return feature.get("info") or feature.get("video_info") or {}

    def calibration(self) -> dict[str, dict[str, Any]]:
        """Reads per-episode calibration, with explicit camera overrides."""
        overrides = self._params.get("calibration") or {}
        record = self.episode_meta() or {}
        result = {}
        for camera in self.cameras():
            if camera in overrides:
                result[camera] = overrides[camera]
            elif params := episode_metadata.calibration(record, camera):
                result[camera] = params
        return result

    def intrinsic_columns(self) -> dict[str, str]:
        """Returns the columns that hold per-frame camera intrinsics.

        The `intrinsic_columns` converter parameter is used when given.
        Otherwise a feature of shape `[3, 3]` whose name contains
        "intrinsic" is attributed to a camera when the camera name occurs
        in the feature name, or when the dataset has exactly one camera.

        Returns:
            Camera name mapped to column name.
        """
        declared = self._params.get("intrinsic_columns") or {}
        cameras = self.cameras()
        if declared:
            return {
                name: column
                for name, column in declared.items()
                if name in cameras
            }
        found: dict[str, str] = {}
        for column, feature in self.features().items():
            if not isinstance(feature, dict):
                continue
            if _INTRINSIC_HINT not in column.lower():
                continue
            if list(feature.get("shape") or []) != [3, 3]:
                continue
            matches = [name for name in cameras if name in column]
            if len(matches) == 1:
                found.setdefault(matches[0], column)
            elif len(cameras) == 1:
                found.setdefault(next(iter(cameras)), column)
        return found

    @property
    def provided_modalities(self) -> frozenset[str]:
        """Evidence modalities this episode actually carries."""
        modalities = set()
        cameras = self.cameras()
        if any(self.video_path(key).is_file() for key in cameras.values()):
            modalities.add(protocols.MODALITY_VIDEO)
        if self.calibration() or self.intrinsic_columns():
            modalities.add(protocols.MODALITY_CAMERA_CALIBRATION)
        return frozenset(modalities)

    def has_modality(self, name: str) -> bool:
        """Returns whether the episode carries the given modality."""
        return name in self.provided_modalities

    def _load_table(self) -> Any:
        """Loads and caches the rows of this episode."""
        if self._table is not None:
            return self._table
        parquet = layout_lib.require_pyarrow()
        if not self._path.is_file():
            raise status.DataDefectError(
                f"parquet file does not exist: {self._path}",
                reason_code=status.CONTAINER_CORRUPTED,
                observed={"uri": self.uri},
            )
        filters = None
        if self.layout.shares_data_files():
            filters = [("episode_index", "=", self.episode_index)]
        try:
            self._table = parquet.read_table(str(self._path), filters=filters)
        except status.DependencyMissingError:
            raise
        except Exception as exc:
            raise status.DataDefectError(
                f"parquet unreadable: {type(exc).__name__}: {exc}",
                reason_code=status.CONTAINER_CORRUPTED,
                observed={"uri": self.uri},
                suggestion="re-export this episode parquet from the source",
            ) from exc
        return self._table

    def _column(self, name: str) -> Any:
        table = self._load_table()
        if name not in table.column_names:
            raise KeyError(name)
        return table.column(name)


def _element_count(row: list[Any]) -> int:
    """Counts the scalar elements of a possibly nested list."""
    return sum(
        _element_count(item) if isinstance(item, list) else 1 for item in row
    )


def _container_error(message: str) -> dict[str, Any]:
    """Builds the `container_info` result for an unreadable container."""
    return {"ok": False, "kind": "container_corrupted", "error": message}
