# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""On-disk layouts of LeRobot datasets.

Two dataset generations are supported. They differ in how episodes map to
files, so each one is described by a `DatasetLayout` strategy:

*   **v2.x** stores one Parquet file and one video file per episode, with
    `meta/episodes.jsonl` and `meta/tasks.jsonl`.
*   **v3.0** concatenates many episodes into shared Parquet and video files.
    `meta/episodes/chunk-*/file-*.parquet` records, per episode, which data
    file holds its rows and which time span of each video file belongs to
    it. The task table defaults to `meta/tasks.parquet`; annotated exports
    may declare its location in `subtask_annotation.index_tables.task_index`.

`open_layout` reads `meta/info.json` and returns the matching strategy. The
rest of the converter only talks to the `DatasetLayout` interface.
"""

import abc
import collections
import dataclasses
import json
import pathlib
import re
import string
from typing import Any

from audition import status
from audition.converters.lerobot import episode_metadata

META_COLUMNS = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
NON_SIGNAL_DTYPES = ("video", "image", "string")
# Per-frame annotation bookkeeping next to `task_index`: indices into the
# task and subtask tables and flags that say whether an annotation exists.
_ANNOTATION_PREFIXES = ("task_index_", "subtask_")
_ANNOTATION_DTYPES = ("bool", "int8", "int16", "int32", "int64")

_EPISODE_ID = re.compile(r"episode_(\d+)$")
_SAFE_INT_SPEC = re.compile(r"^(?:0?[1-9]\d?)?d$")
_V2_DATA_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
_V2_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/"
    "episode_{episode_index:06d}.mp4"
)
_V3_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_V3_VIDEO_PATH = (
    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
)


@dataclasses.dataclass(frozen=True)
class VideoSegment:
    """Location of one episode's frames inside a video file.

    Attributes:
        path: Video file that holds the frames.
        start_s: Start of the episode within the file, in seconds.
        end_s: End of the episode within the file, in seconds, or None when
            the whole file belongs to the episode.
    """

    path: pathlib.Path
    start_s: float = 0.0
    end_s: float | None = None

    @property
    def is_whole_file(self) -> bool:
        """Whether the episode occupies the entire video file."""
        return self.end_s is None


def require_pyarrow() -> Any:
    """Imports and returns `pyarrow.parquet`.

    Raises:
        status.DependencyMissingError: If pyarrow is not installed.
    """
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise status.DependencyMissingError(
            "reading LeRobot parquet requires pyarrow (pip install "
            f"ss-audition): {exc}"
        ) from exc
    return parquet


def read_json(path: pathlib.Path, label: str) -> dict[str, Any]:
    """Reads a JSON object from a metadata file.

    Args:
        path: File to read.
        label: Name used in error messages, such as `meta/info.json`.

    Returns:
        The parsed object.

    Raises:
        status.DataDefectError: If the file is missing, unreadable or its
            top level is not an object.
    """
    try:
        document = json.loads(path.read_text("utf-8"))
    except FileNotFoundError as exc:
        raise status.DataDefectError(
            f"LeRobot metadata missing: {label}",
            observed={"path": str(path)},
            suggestion="restore the meta/ directory and re-submit",
        ) from exc
    except (OSError, ValueError) as exc:
        raise status.DataDefectError(
            f"LeRobot metadata unparseable: {label} ({exc})",
            observed={"path": str(path)},
            suggestion="re-export meta/",
        ) from exc
    if not isinstance(document, dict):
        raise status.DataDefectError(
            f"{label} top-level value is not an object",
            observed={"path": str(path)},
        )
    return document


def read_jsonl(path: pathlib.Path, label: str) -> list[dict[str, Any]]:
    """Reads a JSON Lines metadata file into a list of objects.

    Raises:
        status.DataDefectError: If the file is missing or a line is not a
            JSON object.
    """
    try:
        text = path.read_text("utf-8")
    except FileNotFoundError as exc:
        raise status.DataDefectError(
            f"LeRobot metadata missing: {label}",
            observed={"path": str(path)},
            suggestion="restore the meta/ directory and re-submit",
        ) from exc
    records = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise status.DataDefectError(
                f"{label} line {number} is unparseable: {exc}",
                observed={"path": str(path), "line": number},
            ) from exc
        if not isinstance(record, dict):
            raise status.DataDefectError(
                f"{label} line {number} is not an object",
                observed={"path": str(path), "line": number},
            )
        records.append(record)
    return records


def is_dataset_root(path: pathlib.Path) -> bool:
    """Returns whether `path` looks like the root of a LeRobot dataset."""
    return (path / "meta" / "info.json").is_file()


def find_dataset_root(path: pathlib.Path) -> pathlib.Path:
    """Finds the dataset root that contains `path`.

    Args:
        path: A dataset root, or a file or directory inside one.

    Returns:
        The closest ancestor (or `path` itself) that has `meta/info.json`.

    Raises:
        status.DataDefectError: If no ancestor is a dataset root.
    """
    for candidate in (path, *path.parents):
        if is_dataset_root(candidate):
            return candidate
    raise status.DataDefectError(
        f"cannot find dataset root for {path.name} (no meta/info.json)",
        observed={"uri": str(path)},
        suggestion=(
            "LeRobot episodes must live under a dataset root that contains "
            "meta/info.json"
        ),
    )


def codebase_version(root: pathlib.Path) -> str | None:
    """Returns the declared `codebase_version`, or None when unreadable."""
    try:
        info = json.loads((root / "meta" / "info.json").read_text("utf-8"))
        return str(info.get("codebase_version") or "") or None
    except (OSError, ValueError, AttributeError):
        return None


def episode_index_from_id(identifier: str) -> int:
    """Parses the episode index from an id such as `episode_000012`.

    Raises:
        status.DataDefectError: If the identifier has no episode number.
    """
    match = _EPISODE_ID.search(identifier)
    if not match:
        raise status.DataDefectError(
            f"identifier has no episode index: {identifier}",
            observed={"identifier": identifier},
        )
    return int(match.group(1))


def episode_id(index: int) -> str:
    """Formats the canonical episode id for an episode index."""
    return f"episode_{index:06d}"


def video_keys(info: dict[str, Any]) -> list[str]:
    """Returns the feature keys declared with `dtype: video`."""
    features = info.get("features") or {}
    return [
        key
        for key, feature in features.items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    ]


def is_annotation_column(column: str, feature: dict[str, Any]) -> bool:
    """Returns whether a feature is annotation bookkeeping, not a signal.

    Datasets with leveled instructions store, per frame, indices into the
    task and subtask tables (`subtask_index`, `task_index_<level>`) and
    validity flags (`subtask_is_valid`). They describe the annotation, carry
    no physical unit and are not measurements, so they are not exported as
    signals. Only scalar integer or boolean features qualify; a measured
    signal that happens to share the prefix is kept.

    Args:
        column: Feature name.
        feature: Declaration of the feature in `meta/info.json`.
    """
    if not column.startswith(_ANNOTATION_PREFIXES):
        return False
    shape = feature.get("shape")
    scalar = shape in (None, [], [1], (), (1,))
    return scalar and feature.get("dtype") in _ANNOTATION_DTYPES


def validate_camera_name(name: str) -> str:
    """Validates that a derived camera name is a single safe path component.

    Args:
        name: Candidate camera name used as a file stem.

    Returns:
        The validated camera name.

    Raises:
        status.DataDefectError: If the name is empty, contains path
            separators or null bytes, or names `.` or `..`.
    """
    if (
        not isinstance(name, str)
        or not name
        or not name.strip()
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or pathlib.Path(name).name != name
    ):
        raise status.DataDefectError(
            f"unsafe camera name: {name!r}",
            observed={"camera": name},
        )
    return name


def camera_name(video_key: str) -> str:
    """Derives a camera name from a video key.

    `observation.images.head_rgb` becomes `head_rgb`.
    """
    return validate_camera_name(video_key.rsplit(".", 1)[-1])


def _format_path_template(
    label: str, template: Any, values: dict[str, Any]
) -> str:
    """Safely formats a LeRobot path template with strict placeholder rules.

    Only explicit keys in `values` are permitted, attribute/index access and
    conversions are forbidden, and format specifiers are restricted to bounded
    decimal integer widths to prevent format-string memory exhaustion.

    Args:
        label: Template name for error reporting (`data_path` or `video_path`).
        template: Template string declared in `meta/info.json`.
        values: Allowed substitution values.

    Returns:
        The formatted relative path string.

    Raises:
        status.DataDefectError: If the template is not a string or uses
            disallowed placeholders or format specifiers.
    """
    if not isinstance(template, str) or not template.strip():
        raise status.DataDefectError(f"{label} template must be a string")
    formatter = string.Formatter()
    parts: list[str] = []
    try:
        parsed = list(formatter.parse(template))
    except ValueError as exc:
        raise status.DataDefectError(
            f"invalid {label} template: {exc}",
            observed={"label": label, "template": template},
        ) from exc
    for literal, field_name, format_spec, conversion in parsed:
        parts.append(literal)
        if field_name is None:
            continue
        if conversion is not None:
            raise status.DataDefectError(
                f"{label} template must not use conversions",
                observed={"label": label, "field": field_name},
            )
        if (
            "." in field_name
            or "[" in field_name
            or "]" in field_name
            or field_name not in values
        ):
            raise status.DataDefectError(
                f"{label} template uses unsupported placeholder {field_name!r}",
                observed={"label": label, "field": field_name},
            )
        value = values[field_name]
        spec = format_spec or ""
        if spec:
            if not isinstance(value, int) or not _SAFE_INT_SPEC.fullmatch(spec):
                raise status.DataDefectError(
                    f"{label} template uses unsupported format spec {spec!r}",
                    observed={
                        "label": label,
                        "field": field_name,
                        "format_spec": spec,
                    },
                )
            parts.append(format(value, spec))
        else:
            parts.append(str(value))
    return "".join(parts)


class DatasetLayout(abc.ABC):
    """Maps episodes of a LeRobot dataset to files.

    Attributes:
        root: Dataset root directory.
        info: Parsed `meta/info.json`.
    """

    major_version: str = ""

    def __init__(self, root: pathlib.Path, info: dict[str, Any]):
        self.root = root
        self.info = info

    @property
    def version(self) -> str:
        """Declared `codebase_version`, or an empty string."""
        return str(self.info.get("codebase_version") or "")

    @abc.abstractmethod
    def meta_paths(self) -> dict[str, pathlib.Path]:
        """Returns the metadata locations keyed by `info`/`episodes`/`tasks`.

        For layouts that split a table over several files the value is the
        directory that holds them.
        """

    @abc.abstractmethod
    def episode_records(self) -> dict[int, dict[str, Any]]:
        """Returns every episode record keyed by episode index."""

    @abc.abstractmethod
    def tasks(self) -> dict[int, str]:
        """Returns the task table: task index mapped to task text."""

    @abc.abstractmethod
    def data_path(self, index: int) -> pathlib.Path:
        """Returns the Parquet file that holds the rows of an episode."""

    @abc.abstractmethod
    def shares_data_files(self) -> bool:
        """Returns whether one Parquet file may hold several episodes."""

    @abc.abstractmethod
    def video_segment(self, index: int, video_key: str) -> VideoSegment:
        """Returns where the frames of an episode are stored."""

    def episode_indices(self) -> list[int]:
        """Returns the indices of the declared episodes, sorted."""
        return sorted(self.episode_records())

    def episode_record(self, index: int) -> dict[str, Any] | None:
        """Returns the record of one episode, or None when undeclared."""
        return self.episode_records().get(index)

    def instruction_levels(self, index: int) -> tuple[dict, str | None]:
        """Returns the episode's instruction levels and default key."""
        return episode_metadata.instruction_levels(
            self.episode_record(index) or {}, self.info
        )

    def meta_files(self) -> list[pathlib.Path]:
        """Returns every metadata file, for input digests."""
        meta = self.root / "meta"
        return sorted(p for p in meta.rglob("*") if p.is_file())

    def _resolve_within_root(self, label: str, relative: Any) -> pathlib.Path:
        """Resolves a relative path and ensures it stays inside `self.root`."""
        if (
            not isinstance(relative, str)
            or not relative.strip()
            or "\x00" in relative
        ):
            raise status.DataDefectError(f"{label} path must be a string")
        rel_path = pathlib.Path(relative)
        root = self.root.resolve()
        candidate = self.root / rel_path
        if (
            rel_path.is_absolute()
            or ".." in rel_path.parts
            or not candidate.resolve().is_relative_to(root)
        ):
            raise status.DataDefectError(
                f"{label} must be relative to the dataset root",
                observed={"label": label, "path": relative},
            )
        return candidate


class LayoutV2(DatasetLayout):
    """LeRobot v2.x: one Parquet file and one video file per episode."""

    major_version = "v2"

    def __init__(self, root: pathlib.Path, info: dict[str, Any]):
        super().__init__(root, info)
        self._records: dict[int, dict[str, Any]] | None = None
        self._tasks: dict[int, str] | None = None

    def meta_paths(self) -> dict[str, pathlib.Path]:
        """See base class."""
        meta = self.root / "meta"
        return {
            "info": meta / "info.json",
            "episodes": meta / "episodes.jsonl",
            "tasks": meta / "tasks.jsonl",
        }

    def episode_records(self) -> dict[int, dict[str, Any]]:
        """See base class."""
        if self._records is None:
            records = read_jsonl(
                self.meta_paths()["episodes"], "meta/episodes.jsonl"
            )
            self._records = {
                int(record["episode_index"]): record
                for record in records
                if "episode_index" in record
            }
        return self._records

    def tasks(self) -> dict[int, str]:
        """See base class."""
        if self._tasks is None:
            records = read_jsonl(self.meta_paths()["tasks"], "meta/tasks.jsonl")
            self._tasks = {
                int(record["task_index"]): record.get("task")
                for record in records
                if "task_index" in record
            }
        return self._tasks

    def episode_indices(self) -> list[int]:
        """Returns declared episodes plus episode files found on disk.

        An episode that is declared but has no file is still listed, so the
        missing file is reported instead of silently dropped.
        """
        indices = set()
        if self.meta_paths()["episodes"].is_file():
            indices.update(self.episode_records())
        for path in (self.root / "data").glob("*/episode_*.parquet"):
            match = _EPISODE_ID.search(path.stem)
            if match:
                indices.add(int(match.group(1)))
        return sorted(indices)

    def data_path(self, index: int) -> pathlib.Path:
        """See base class."""
        template = self.info.get("data_path") or _V2_DATA_PATH
        rendered = _format_path_template(
            "data_path",
            template,
            {"episode_chunk": self._chunk(index), "episode_index": index},
        )
        return self._resolve_within_root("data_path", rendered)

    def shares_data_files(self) -> bool:
        """See base class."""
        return False

    def video_segment(self, index: int, video_key: str) -> VideoSegment:
        """See base class."""
        template = self.info.get("video_path") or _V2_VIDEO_PATH
        rendered = _format_path_template(
            "video_path",
            template,
            {
                "episode_chunk": self._chunk(index),
                "episode_index": index,
                "video_key": video_key,
            },
        )
        path = self._resolve_within_root("video_path", rendered)
        return VideoSegment(path=path)

    def _chunk(self, index: int) -> int:
        size = int(self.info.get("chunks_size") or 1000)
        return index // max(size, 1)


class LayoutV3(DatasetLayout):
    """LeRobot v3.0: episodes concatenated into shared files."""

    major_version = "v3"

    def __init__(self, root: pathlib.Path, info: dict[str, Any]):
        super().__init__(root, info)
        self._records: dict[int, dict[str, Any]] | None = None
        self._tasks: dict[int, str] | None = None

    def meta_paths(self) -> dict[str, pathlib.Path]:
        """See base class."""
        meta = self.root / "meta"
        return {
            "info": meta / "info.json",
            "episodes": meta / "episodes",
            "tasks": self._table_path(
                "task_index",
                self._index_tables().get("task_index", "meta/tasks.parquet"),
            ),
        }

    def _index_tables(self) -> dict:
        """Returns table declarations from the annotation metadata."""
        annotation = self.info.get("subtask_annotation", {})
        tables = (
            annotation.get("index_tables", {})
            if isinstance(annotation, dict)
            else None
        )
        if not isinstance(tables, dict):
            raise status.DataDefectError(
                "subtask_annotation.index_tables must be a mapping"
            )
        return tables

    def _table_path(self, key: str, value: Any) -> pathlib.Path:
        """Resolves a declared table path within the dataset root."""
        return self._resolve_within_root(f"{key} table", value)

    def _instruction_tables(self) -> dict[str, pathlib.Path]:
        """Maps each declared instruction level to its interval table."""
        tables = self._index_tables()
        paths = {}
        for key, level in (
            ("task_index_medium", "medium"),
            ("task_index_fine", "fine"),
            ("subtask_index", "fine"),
        ):
            if key in tables and level not in paths:
                paths[level] = self._table_path(key, tables[key])
        return paths

    def meta_files(self) -> list[pathlib.Path]:
        """Includes declared index tables stored outside the metadata tree."""
        files = set(super().meta_files())
        paths = [
            self.meta_paths()["tasks"],
            *self._instruction_tables().values(),
        ]
        files.update(path for path in paths if path.is_file())
        return sorted(files)

    def instruction_levels(self, index: int) -> tuple[dict, str | None]:
        """Loads inline annotations or reads the episode's indexed intervals."""
        record = self.episode_record(index) or {}
        if record.get("instruction_segments") is not None:
            return episode_metadata.instruction_levels(record, self.info)
        paths = self._instruction_tables()
        if not paths:
            return {}, None
        annotation = self.info["subtask_annotation"]
        inclusive = annotation.get("end_frame_inclusive")
        if not isinstance(inclusive, bool):
            raise status.DataDefectError(
                "indexed instructions require a boolean end_frame_inclusive"
            )
        parquet = require_pyarrow()
        levels = {}
        data_path = self.data_path(index)
        for level, path in paths.items():
            text_column = "subtask" if level == "fine" else "medium"
            if not path.is_file():
                raise status.DataDefectError(
                    f"missing {level} instruction table: {path}",
                    observed={"path": str(path)},
                )
            try:
                table_columns = parquet.read_schema(path).names
                id_column = (
                    "subtask_index" if level == "fine" else "medium_index"
                )
                columns = ["start_frame", "end_frame", text_column]
                columns.extend(
                    k for k in ("frame_count", id_column) if k in table_columns
                )
                rows = parquet.read_table(
                    path,
                    columns=columns,
                    filters=[("episode_index", "=", index)],
                ).to_pylist()
            except (ValueError, OSError, TypeError) as exc:
                raise status.DataDefectError(
                    f"cannot read {level} instruction table {path}: {exc}",
                    observed={"path": str(path), "episode_index": index},
                ) from exc
            label = f"task_index_{level}"
            if level == "fine" and label not in self._index_tables():
                label = "subtask_index"
            if "frame_count" not in columns and id_column in columns and rows:
                self._add_frame_counts(rows, data_path, index, label, id_column)
            levels[level] = [
                episode_metadata.instruction_interval(
                    row, text_column, inclusive
                )
                for row in rows
            ]
        return levels, episode_metadata.default_level(
            levels, annotation.get("default_level")
        )

    @staticmethod
    def _add_frame_counts(
        rows: list[dict],
        path: pathlib.Path,
        index: int,
        label: str,
        id_column: str,
    ) -> None:
        """Counts independent frame labels for uniquely identified intervals."""
        parquet = require_pyarrow()
        try:
            ids = [row[id_column] for row in rows]
            if None in ids or len(set(ids)) != len(ids):
                return
            columns = parquet.read_schema(path).names
            if label not in columns or "episode_index" not in columns:
                return
            labels = parquet.read_table(
                path, columns=[label], filters=[("episode_index", "=", index)]
            )
            counts = collections.Counter(labels.column(0).to_pylist())
        except (ValueError, OSError, TypeError) as exc:
            raise status.DataDefectError(
                f"cannot read frame labels in {path} (episode {index}): {exc}",
                observed={
                    "path": str(path),
                    "episode_index": index,
                    "label": label,
                },
            ) from exc
        for row in rows:
            # Zero matching frame labels is evidence for the interval audit.
            row["frame_count"] = counts[row[id_column]]

    def episode_records(self) -> dict[int, dict[str, Any]]:
        """See base class.

        Per-episode statistics columns (`stats/...`) are not loaded; they
        are large and no check reads them.
        """
        if self._records is None:
            self._records = self._read_episode_records()
        return self._records

    def tasks(self) -> dict[int, str]:
        """See base class."""
        if self._tasks is None:
            self._tasks = self._read_tasks()
        return self._tasks

    def data_path(self, index: int) -> pathlib.Path:
        """See base class."""
        record = self._require_record(index)
        template = self.info.get("data_path") or _V3_DATA_PATH
        rendered = _format_path_template(
            "data_path",
            template,
            {
                "chunk_index": int(record.get("data/chunk_index", 0)),
                "file_index": int(record.get("data/file_index", 0)),
            },
        )
        return self._resolve_within_root("data_path", rendered)

    def shares_data_files(self) -> bool:
        """See base class."""
        return True

    def video_segment(self, index: int, video_key: str) -> VideoSegment:
        """See base class."""
        record = self._require_record(index)
        prefix = f"videos/{video_key}/"
        template = self.info.get("video_path") or _V3_VIDEO_PATH
        rendered = _format_path_template(
            "video_path",
            template,
            {
                "video_key": video_key,
                "chunk_index": int(record.get(prefix + "chunk_index", 0)),
                "file_index": int(record.get(prefix + "file_index", 0)),
            },
        )
        path = self._resolve_within_root("video_path", rendered)
        start = record.get(prefix + "from_timestamp")
        end = record.get(prefix + "to_timestamp")
        if start is None or end is None:
            return VideoSegment(path=path)
        return VideoSegment(path=path, start_s=float(start), end_s=float(end))

    def _require_record(self, index: int) -> dict[str, Any]:
        record = self.episode_record(index)
        if record is None:
            raise status.DataDefectError(
                f"meta/episodes has no record for episode_index={index}",
                observed={"episode_index": index, "root": str(self.root)},
                suggestion=(
                    "verify meta/episodes and data come from the same export"
                ),
            )
        return record

    def _read_episode_records(self) -> dict[int, dict[str, Any]]:
        parquet = require_pyarrow()
        directory = self.root / "meta" / "episodes"
        files = sorted(directory.glob("chunk-*/file-*.parquet"))
        if not files:
            raise status.DataDefectError(
                "LeRobot metadata missing: meta/episodes",
                observed={"path": str(directory)},
                suggestion="restore the meta/ directory and re-submit",
            )
        records: dict[int, dict[str, Any]] = {}
        for file in files:
            try:
                schema = parquet.read_schema(str(file))
                columns = [
                    name
                    for name in schema.names
                    if not name.startswith("stats/")
                ]
                table = parquet.read_table(str(file), columns=columns)
            except Exception as exc:
                raise status.DataDefectError(
                    f"LeRobot metadata unparseable: meta/episodes ({exc})",
                    observed={"path": str(file)},
                    suggestion="re-export meta/",
                ) from exc
            for record in table.to_pylist():
                if record.get("episode_index") is not None:
                    records[int(record["episode_index"])] = record
        return records

    def _read_tasks(self) -> dict[int, str]:
        parquet = require_pyarrow()
        path = self.meta_paths()["tasks"]
        relative = path.relative_to(self.root)
        if not path.is_file():
            raise status.DataDefectError(
                f"LeRobot metadata missing: {relative}",
                observed={"path": str(path)},
                suggestion="restore the meta/ directory and re-submit",
            )
        try:
            rows = parquet.read_table(str(path)).to_pylist()
        except Exception as exc:
            raise status.DataDefectError(
                f"LeRobot metadata unparseable: {relative} ({exc})",
                observed={"path": str(path)},
                suggestion="re-export meta/",
            ) from exc
        tasks: dict[int, str] = {}
        for row in rows:
            if row.get("task_index") is None:
                continue
            # The task text is the pandas index of the table; depending on
            # the writer it is stored as `task` or `__index_level_0__`.
            text = row.get("task", row.get("__index_level_0__"))
            tasks[int(row["task_index"])] = text
        return tasks


_LAYOUTS = (LayoutV2, LayoutV3)


def supported_versions() -> tuple[str, ...]:
    """Returns the supported major versions, such as `("v2", "v3")`."""
    return tuple(layout.major_version for layout in _LAYOUTS)


def is_supported_root(path: pathlib.Path) -> bool:
    """Returns whether `path` is a dataset root of a supported version.

    A dataset without a readable version declaration is treated as
    supported so that the converter can report the metadata problem.
    """
    if not is_dataset_root(path):
        return False
    version = codebase_version(path)
    return version is None or version.startswith(supported_versions())


def open_layout(root: pathlib.Path) -> DatasetLayout:
    """Returns the layout strategy for a dataset root.

    Args:
        root: Dataset root that contains `meta/info.json`.

    Returns:
        A `LayoutV2` or `LayoutV3` instance. A dataset that does not declare
        a version is read as v2.x.

    Raises:
        status.DataDefectError: If `meta/info.json` cannot be read.
        status.InfrastructureError: If the declared version is unsupported.
    """
    info = read_json(root / "meta" / "info.json", "meta/info.json")
    version = str(info.get("codebase_version") or "")
    for layout in _LAYOUTS:
        if version.startswith(layout.major_version):
            return layout(root, info)
    if not version:
        return LayoutV2(root, info)
    raise status.InfrastructureError(
        f"LeRobot codebase_version={version} is unsupported "
        f"(supports {' / '.join(supported_versions())}); dataset: {root}"
    )
