# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""LeRobot to MBDF converter for v2.x and v3.0 datasets.

Each LeRobot episode becomes one MBDF episode:

*   Numeric feature columns become signals on the `state` timeline. The
    bookkeeping columns (`timestamp`, `frame_index`, `episode_index`,
    `index`, `task_index`), per-frame annotation indices and flags (such as
    `subtask_index` or `subtask_is_valid`) and video, image and string
    features are not exported as signals. The `state_columns` parameter
    exports any numeric column by name.
*   The `timestamp` column defines the `state` timeline. It is an episode
    clock, not a sensor clock, and the timeline says so.
*   Each camera video is copied to `<camera>.mp4`. For v3.0 datasets, where
    one file holds several episodes, only the episode's time span is copied.
    Video timelines are derived from the frame index and frame rate.
*   Runs of equal `task_index` become `coarse_en` segments in
    `instructions.json`. Indexed medium and fine annotations are written as
    `medium_en` and `fine_en`. A source level name that is already specific
    is kept. The default level is also copied to `sub_instructions` and
    exported to `segments.json`.
*   Camera calibration is written when the dataset has a per-frame
    intrinsics feature or when the `calibration` parameter provides one;
    LeRobot itself does not standardize calibration.
"""

from collections.abc import Iterator
import contextlib
import json
import pathlib
import shutil
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.converters import mbdf_writer
from audition.converters import video as video_lib
from audition.converters.lerobot import layout as layout_lib
from audition.converters.lerobot import named_channels
from audition.converters.lerobot import view as view_lib
from audition.formats import inputs
from audition.formats import signal_kinds

VERSION = "1.6.0"

_ACTION_PREFIX = "action"
_STATE_COLUMN = "observation.state"
_NANOSECONDS = 1_000_000_000
_PUBLISHED_INSTRUCTION_KEYS = {
    "coarse": "coarse_en",
    "medium": "medium_en",
    "fine": "fine_en",
}


def _published_instruction_key(key: str) -> str:
    """Returns the instructions.json name of a source instruction level.

    Bare ``coarse``, ``medium`` and ``fine`` are the English task-merge
    fields. A name that already names a language or another level is kept.
    """
    return _PUBLISHED_INSTRUCTION_KEYS.get(key, key)


class LerobotConverter(protocols.Converter):
    """Converts LeRobot v2.x and v3.0 episodes to MBDF."""

    converter_id = "lerobot-to-mbdf"
    source_format = "lerobot"
    target_format = "mbdf"
    version = VERSION
    emits_mbdf_schema = mbdf_writer.SCHEMA_VERSION
    source_view_api = "lerobot-view@2"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the converter parameters."""
        string_list = {"type": "array", "items": {"type": "string"}}
        return {
            "type": "object",
            "properties": {
                "episodes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "default": [],
                    "description": "episode indices to inspect; empty = all",
                },
                "state_columns": {
                    **string_list,
                    "default": [],
                    "description": (
                        "parquet columns to export as signals; empty = all "
                        "numeric features"
                    ),
                },
                "episode_metadata_keys": {
                    **string_list,
                    "default": ["rig_id"],
                    "description": (
                        "JSON-compatible episode metadata fields to retain "
                        "under _custom_meta when present; empty = none"
                    ),
                },
                "signal_names": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "column name → signal name; unlisted columns keep "
                        "their column names"
                    ),
                },
                "cameras": {
                    **string_list,
                    "default": [],
                    "description": (
                        "camera names or video-key subset; empty = all video "
                        "features"
                    ),
                },
                "timestamp_column": {"type": "string", "default": "timestamp"},
                "no_video": {"type": "boolean", "default": False},
                "intrinsic_columns": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "camera name → per-frame 3x3 intrinsics column; "
                        "empty = auto-detect from feature names"
                    ),
                },
                "calibration": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "camera name → {intrinsic 3x3, "
                        "extrinsic 4x4 (optional), maps_from, maps_to, "
                        "convention}"
                    ),
                },
            },
            "additionalProperties": False,
        }

    @classmethod
    def resolve_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Fills in the default of every parameter that was not given."""
        properties = cls.params_spec()["properties"]
        return {
            key: (params or {}).get(key, spec.get("default"))
            for key, spec in properties.items()
        }

    def matches(self, uri: str) -> bool:
        """Returns whether `uri` is, contains or lies inside a dataset."""
        path = pathlib.Path(uri)
        if path.is_file():
            if path.suffix != ".parquet":
                return False
            try:
                root = layout_lib.find_dataset_root(path)
            except status.DataDefectError:
                return False
            return layout_lib.is_supported_root(root)
        if not path.is_dir():
            return False
        if layout_lib.is_supported_root(path):
            return True
        return any(
            layout_lib.is_supported_root(child)
            for child in path.iterdir()
            if child.is_dir()
        )

    def iter_episodes(
        self, root: str, params: dict[str, Any]
    ) -> Iterator[inputs.EpisodeInput]:
        """Enumerates the episodes under `root`.

        Args:
            root: A dataset root, a directory of dataset roots, or the
                Parquet file of a single v2.x episode.
            params: Resolved converter parameters; `episodes` restricts the
                enumeration.

        Yields:
            One input per episode. The URI is the Parquet file that holds
            the episode rows and the id ends in `episode_<index>`.
        """
        base = pathlib.Path(root)
        selected = set((params or {}).get("episodes") or [])
        if base.is_file():
            index = layout_lib.episode_index_from_id(base.stem)
            yield self._episode_input(base, index, prefix="")
            return
        if layout_lib.is_dataset_root(base):
            yield from self._dataset_episodes(base, "", selected)
            return
        for child in sorted(c for c in base.iterdir() if c.is_dir()):
            if layout_lib.is_dataset_root(child):
                yield from self._dataset_episodes(
                    child, f"{child.name}.", selected
                )

    def open_view(
        self, episode: Any, params: dict[str, Any]
    ) -> view_lib.LerobotView:
        """Opens the read-only source view of an episode."""
        return view_lib.LerobotView(episode.uri, episode.episode_id, params)

    def input_assets(self, episode: Any, params: dict[str, Any]) -> list[str]:
        """Lists the files outside the episode URI that conversion reads.

        The dataset metadata and the camera videos decide the conversion
        result, so they take part in the input digest.

        When several episodes share one data file, the episode URI, the
        metadata and the videos are the same for all of them. The list then
        ends with an entry that names the episode. It is not a file; the
        digest records the name of an entry it cannot read, which keeps the
        digests, and with them the conversion cache entries, of the
        episodes apart.
        """
        try:
            view = self.open_view(episode, self.resolve_params(params))
            assets = [str(path.resolve()) for path in view.layout.meta_files()]
            shared = view.layout.shares_data_files()
        except status.AuditionError:  # Conversion reports unreadable data.
            return []
        with contextlib.suppress(status.AuditionError):
            assets += [
                str(view.video_path(key).resolve()) for key in view.video_keys()
            ]
        if shared:
            with contextlib.suppress(status.AuditionError):
                assets.append(
                    f"{episode.uri}#{layout_lib.episode_id(view.episode_index)}"
                )
        return assets

    def convert(
        self,
        episode: inputs.EpisodeInput,
        output_dir: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        """Converts one episode and writes it to `output_dir`.

        Args:
            episode: Episode to convert.
            output_dir: Directory to write the MBDF episode to.
            params: Converter parameters; defaults are filled in.

        Returns:
            A conversion report. Data defects and missing dependencies are
            returned as an error report instead of being raised.
        """
        resolved = self.resolve_params(params)
        try:
            return self._convert(episode, pathlib.Path(output_dir), resolved)
        except status.DataDefectError as exc:
            return self._error_report(episode, resolved, exc, "data_defect")
        except status.InfrastructureError as exc:
            return self._error_report(episode, resolved, exc, "infrastructure")

    def _episode_input(
        self, data_path: pathlib.Path, index: int, prefix: str
    ) -> inputs.EpisodeInput:
        identifier = prefix + layout_lib.episode_id(index)
        return inputs.EpisodeInput(
            input_id=identifier,
            episode_id=identifier,
            uri=data_path.as_posix(),
            format=self.source_format,
            meta={"episode_index": index},
        )

    def _dataset_episodes(
        self, root: pathlib.Path, prefix: str, selected: set[int]
    ) -> Iterator[inputs.EpisodeInput]:
        layout = layout_lib.open_layout(root)
        for index in layout.episode_indices():
            if selected and index not in selected:
                continue
            yield self._episode_input(layout.data_path(index), index, prefix)

    def _convert(
        self,
        episode: inputs.EpisodeInput,
        out: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        view = view_lib.LerobotView(episode.uri, episode.episode_id, params)
        info = view.info
        columns = view.columns()
        rows = view.num_rows()
        if rows == 0:
            raise status.DataDefectError(
                "parquet has no data rows", observed={"uri": episode.uri}
            )
        builder = mbdf_writer.MbdfEpisodeBuilder(
            out,
            episode.episode_id,
            source={
                "format": self.source_format,
                "converter_id": self.converter_id,
                "converter_version": VERSION,
                "uri": episode.uri,
                "dataset_root": view.root.as_posix(),
                "codebase_version": info.get("codebase_version"),
                "episode_index": view.episode_index,
            },
        )
        fps = view.fps()
        self._add_state_timeline(builder, view, params, columns, rows, fps)
        intrinsics = {} if params["no_video"] else view.intrinsic_columns()
        source_columns = self._add_signals(
            builder, view, params, columns, set(intrinsics.values())
        )
        source_videos = self._add_videos(builder, view, params, rows, fps)
        self._add_calibration(
            builder, view, intrinsics, rows, params["calibration"] or {}
        )
        tasks = self._add_instructions(builder, view)
        self._check_declared_length(builder, view, rows)
        builder.update_manifest(tasks=tasks)
        builder.update_meta(
            robot_type=info.get("robot_type"), nominal_hz={"state": fps}
        )
        record = view.episode_meta() or {}
        custom_meta = {
            key: record[key]
            for key in params["episode_metadata_keys"]
            if key in record
        }
        if custom_meta:
            try:
                json.dumps(custom_meta, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise status.DataDefectError(
                    f"selected episode metadata is not JSON-compatible: {exc}",
                    observed={"keys": list(custom_meta)},
                ) from exc
            builder.update_meta(_custom_meta=custom_meta)
        result = builder.build()
        return self._report(
            episode,
            params,
            execution_status="completed",
            mbdf_schema_version=mbdf_writer.SCHEMA_VERSION,
            mapping={
                "timelines": result.timelines,
                "mappings": result.mappings,
                "source_columns": source_columns,
                "source_videos": source_videos,
                "unmapped_topics": [],
            },
            validation_findings=result.findings,
            warnings=result.warnings,
        )

    def _add_state_timeline(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
        params: dict[str, Any],
        columns: list[str],
        rows: int,
        fps: float | None,
    ) -> None:
        """Adds the `state` timeline from the timestamp column or the fps.

        Timestamps are written as recorded. A sequence that does not
        strictly increase is neither sorted nor deduplicated; it is recorded
        as a validation finding and left for the timestamp check to judge.

        Raises:
            status.DataDefectError: If the timestamp column holds NaN or
                infinite values, or if there is neither a timestamp column
                nor a frame rate.
        """
        column = params["timestamp_column"]
        if column in columns:
            seconds = view.read_timestamps(column)
            non_finite = int((~np.isfinite(seconds)).sum())
            if non_finite:
                raise status.DataDefectError(
                    f"{column} column contains non-finite values",
                    observed={"bad": non_finite},
                )
            violations = int((np.diff(seconds) <= 0).sum())
            if violations:
                builder.add_finding(
                    {
                        "kind": "timestamp_non_monotonic",
                        "timeline": "state",
                        "violations": violations,
                        "note": (
                            "written as-is without sort/dedup (FMT-010 decides)"
                        ),
                    }
                )
            stamps = [round(float(value) * _NANOSECONDS) for value in seconds]
            builder.add_timeline(
                "state",
                stamps,
                clock_id="lerobot_timestamp",
                origin_note=(
                    f"parquet column {column} (seconds, episode-relative)"
                ),
            )
            return
        if not fps:
            raise status.DataDefectError(
                f"parquet lacks column {column} and info.json lacks fps; "
                "cannot build a timeline"
            )
        note = f"parquet lacks column {column}; derived from info.fps={fps}"
        builder.warn(note)
        builder.add_timeline(
            "state",
            [round(i / fps * _NANOSECONDS) for i in range(rows)],
            clock_id="derived_from_fps",
            origin_note=note,
        )

    def _add_signals(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
        params: dict[str, Any],
        columns: list[str],
        excluded: set[str],
    ) -> dict[str, str]:
        """Adds the numeric feature columns as signals.

        Returns:
            Signal name mapped to the source column.
        """
        features = view.features()
        chosen = self._select_columns(
            builder, params, columns, features, excluded
        )
        names = dict(params["signal_names"] or {})
        source_columns = {}
        primary_names = {names.get(column, column) for column in chosen}
        for column in chosen:
            feature = features.get(column) or {}
            unit, unit_source = _declared_unit(column, feature)
            name = names.get(column, column)
            feature_names = feature.get("names")
            values = view.read_column(column)
            builder.add_signal(
                name,
                values,
                timeline_id="state",
                kind=_signal_kind(column),
                role="action" if _is_action(column) else "state",
                unit=unit,
                unit_source=unit_source,
                source=f"parquet:{column}",
                names=feature_names
                if isinstance(feature_names, list)
                else None,
            )
            source_columns[name] = column
            if (
                not isinstance(feature_names, list)
                or values.ndim != 2
                or len(feature_names) != values.shape[1]
            ):
                continue
            for suffix, kind, indices in named_channels.groups(
                column, feature_names
            ):
                key = f"{name}.{suffix}"
                if key in primary_names:
                    continue
                labels = [feature_names[i] for i in indices]
                subset = dict(feature)
                for field in ("unit", "units"):
                    units = subset.get(field)
                    if isinstance(units, list) and len(units) == len(
                        feature_names
                    ):
                        group_units = [units[i] for i in indices]
                        subset[field] = (
                            group_units[0]
                            if all(u == group_units[0] for u in group_units)
                            else group_units
                        )
                group_unit, group_source = _declared_unit(column, subset)
                builder.add_signal(
                    key,
                    values[:, indices],
                    timeline_id="state",
                    kind=kind,
                    role="derived",
                    unit=group_unit,
                    unit_source=group_source,
                    source=f"parquet:{column}",
                    names=labels,
                )
                source_columns[key] = column
        if not source_columns:
            raise status.DataDefectError(
                "no exportable numeric feature columns found",
                observed={"columns": sorted(columns)},
            )
        return source_columns

    def _select_columns(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        params: dict[str, Any],
        columns: list[str],
        features: dict[str, Any],
        excluded: set[str],
    ) -> list[str]:
        """Returns the columns to export as signals."""
        explicit = list(params["state_columns"] or [])
        if explicit:
            missing = [column for column in explicit if column not in columns]
            if missing:
                raise status.DataDefectError(
                    f"state_columns names missing columns: {missing}",
                    observed={"missing": missing, "columns": sorted(columns)},
                )
            return explicit
        chosen = []
        for column, feature in features.items():
            if column in layout_lib.META_COLUMNS or column in excluded:
                continue
            if not isinstance(feature, dict):
                continue
            if feature.get("dtype") in layout_lib.NON_SIGNAL_DTYPES:
                continue
            if layout_lib.is_annotation_column(column, feature):
                continue
            if column not in columns:
                builder.warn(
                    f"info.features declares column {column} absent from "
                    "parquet; not exported"
                )
                continue
            chosen.append(column)
        return chosen

    def _add_videos(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
        params: dict[str, Any],
        rows: int,
        fps: float | None,
    ) -> dict[str, str]:
        """Copies each camera video and adds its timeline and mapping.

        Returns:
            Camera name mapped to the source video key.
        """
        if params["no_video"]:
            builder.warn("no_video=True: video not copied")
            return {}
        copied = {}
        for camera, key in view.cameras().items():
            segment = view.video_segment(key)
            if not segment.path.is_file():
                builder.warn(
                    f"{key} video missing: "
                    f"{segment.path.relative_to(view.root)}"
                )
                continue
            video_fps = float(
                view.video_feature(key).get("video.fps") or fps or 0
            )
            if not video_fps:
                raise status.DataDefectError(
                    f"{key} has no video.fps and info has no fps; cannot "
                    "build a video timeline"
                )
            encoding = _copy_video(segment, builder.video_path(camera))
            frames = encoding["frames"]
            if encoding.get("reencoded"):
                builder.warn(
                    f"{camera} video segment does not start on a "
                    "keyframe; decoded and re-encoded"
                )
            builder.add_video(
                camera,
                encoding=encoding,
                declared=_declared_video(view.video_feature(key)),
            )
            timeline_id = f"video_{camera}"
            builder.add_timeline(
                timeline_id,
                [round(i / video_fps * _NANOSECONDS) for i in range(frames)],
                clock_id="derived_from_fps",
                origin_note=(
                    f"derived from video frame index / video.fps={video_fps}"
                ),
            )
            builder.add_mapping(
                timeline_id, "state", int(0.5 * _NANOSECONDS / video_fps)
            )
            if frames != rows:
                builder.warn(
                    f"{camera} video frame count ({frames}) != parquet "
                    f"row count ({rows})"
                )
            copied[camera] = key
        return copied

    def _add_calibration(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
        intrinsic_columns: dict[str, str],
        rows: int,
        overrides: dict[str, Any],
    ) -> None:
        """Combines intrinsic columns with episode or caller calibration."""
        declarations = view.calibration()
        for camera in sorted(intrinsic_columns.keys() | declarations.keys()):
            declared = declarations.get(camera, {})
            metadata = dict(declared.get("metadata") or {})
            explicit = camera in overrides
            if camera in intrinsic_columns and not explicit:
                column = intrinsic_columns[camera]
                values = view.read_column(column)
                if values.shape[1:] != (3, 3):
                    raise status.DataDefectError(
                        f"intrinsics column {column} shape {values.shape} is "
                        "not (T,3,3)",
                        observed={
                            "column": column,
                            "shape": list(values.shape),
                        },
                    )
                constant = bool(np.all(values == values[0]))
                intrinsic = values[0] if constant else values
                metadata.update(
                    source=f"parquet:{column}", per_frame=not constant
                )
                metadata.setdefault("intrinsic_model", "pinhole")
            else:
                try:
                    intrinsic = np.asarray(
                        declared.get("intrinsic"), dtype=np.float64
                    )
                except (TypeError, ValueError) as exc:
                    raise status.DataDefectError(
                        f"invalid intrinsics for {camera}: {exc}"
                    ) from exc
                if intrinsic.shape != (3, 3):
                    raise status.DataDefectError(
                        f"calibration.{camera}.intrinsic shape "
                        f"{intrinsic.shape} != (3,3)"
                    )
                if explicit:
                    metadata.setdefault("intrinsic_model", "pinhole")
                    metadata.setdefault("source", "convert_params.calibration")
            extrinsic = None
            context = None
            if declared.get("extrinsic") is not None:
                try:
                    extrinsic = np.asarray(
                        declared["extrinsic"], dtype=np.float64
                    )
                except (ValueError, TypeError) as exc:
                    raise status.DataDefectError(
                        f"invalid extrinsics for {camera}: {exc}"
                    ) from exc
                if extrinsic.shape == (4, 4):
                    extrinsic = np.repeat(extrinsic[None], rows, axis=0)
                if extrinsic.shape != (rows, 4, 4):
                    raise status.DataDefectError(
                        f"calibration.{camera}.extrinsic shape"
                        f" {extrinsic.shape} is not (4,4)/(T,4,4)"
                    )
                context = {
                    "maps_from": declared.get("maps_from"),
                    "maps_to": declared.get("maps_to"),
                    "convention": declared.get("convention"),
                    "source": metadata.get("source"),
                }
            builder.add_camera(
                camera,
                intrinsic=intrinsic,
                extrinsic=extrinsic,
                calibration=metadata,
                extrinsic_context=context,
            )

    def _add_instructions(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
    ) -> list[str]:
        """Writes the task texts and the per-frame task segments.

        Returns:
            The task texts of the episode.
        """
        tasks = view.task_texts()
        builder.set_instruction(
            "; ".join(tasks)
            if tasks
            else "unknown instruction (source has no task text)"
        )
        levels, default = view.layout.instruction_levels(view.episode_index)
        segments = view.task_segments()
        if segments or levels:
            coarse = [
                {
                    "instruction": text,
                    "start_frame": start,
                    "end_frame": end,
                    "frame_count": end - start + 1,
                }
                for start, end, text in segments
            ]
            published = {
                _published_instruction_key(key): value
                for key, value in levels.items()
            }
            if coarse:
                published.setdefault("coarse_en", coarse)
            selected_key = (
                _published_instruction_key(default) if default else "coarse_en"
            )
            selected = published.get(selected_key, coarse)
            builder.add_json(
                "instructions.json",
                {**published, "sub_instructions": selected},
            )
            if published:
                builder.update_meta(instruction_keys=list(published))
            if default and selected:
                builder.add_json(
                    "segments.json",
                    [
                        {
                            "start": segment["start_frame"],
                            "end": segment["end_frame"] + 1,
                        }
                        for segment in selected
                    ],
                )
        return tasks

    def _check_declared_length(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        view: view_lib.LerobotView,
        rows: int,
    ) -> None:
        """Records a finding when the declared length differs from rows."""
        record = view.episode_meta()
        if record is None:
            builder.warn(
                "episodes metadata has no record for "
                f"episode_index={view.episode_index}"
            )
        elif record.get("length") is not None and int(record["length"]) != rows:
            builder.add_finding(
                {
                    "kind": "episode_length_mismatch",
                    "declared": int(record["length"]),
                    "rows": rows,
                }
            )

    def _report(
        self,
        episode: inputs.EpisodeInput,
        params: dict[str, Any],
        **fields: Any,
    ) -> reporting.ConversionReport:
        return reporting.ConversionReport(
            episode_id=episode.episode_id,
            converter={
                "converter_id": self.converter_id,
                "distribution": "audition",
                "version": VERSION,
                "source_format": self.source_format,
                "target_format": self.target_format,
                "selected_by": "explicit",
            },
            params=dict(params),
            **fields,
        )

    def _error_report(
        self,
        episode: inputs.EpisodeInput,
        params: dict[str, Any],
        exc: Exception,
        kind: str,
    ) -> reporting.ConversionReport:
        error = {
            "type": type(exc).__name__,
            "kind": kind,
            "message": str(exc),
        }
        if getattr(exc, "reason_code", None):
            error["reason_code"] = exc.reason_code
        if getattr(exc, "observed", None):
            error["observed"] = exc.observed
        return self._report(
            episode, params, execution_status="error", error=error
        )


def _is_action(column: str) -> bool:
    return column == _ACTION_PREFIX or column.startswith(_ACTION_PREFIX + ".")


def _signal_kind(column: str) -> str:
    """Derives the semantic kind of a column from LeRobot conventions."""
    if _is_action(column):
        return signal_kinds.ACTION
    if column == _STATE_COLUMN:
        return signal_kinds.STATE_VECTOR
    return signal_kinds.OTHER


def _declared_unit(
    column: str, feature: dict[str, Any]
) -> tuple[str | None, str | None]:
    """Returns the unit a feature declares and where it is declared.

    LeRobot does not define a unit field. Only an explicit `unit` or `units`
    entry of the feature is used; nothing is guessed from the column name.
    """
    for key in ("unit", "units"):
        value = feature.get(key)
        if value in (None, "", [], {}):
            continue
        unit = (
            ",".join(map(str, value)) if isinstance(value, list) else str(value)
        )
        return unit, f"info.json features.{column}.{key}"
    return None, None


def _declared_video(feature: dict[str, Any]) -> dict[str, Any]:
    """Returns the video parameters a LeRobot video feature declares."""
    return {
        "codec": feature.get("video.codec"),
        "pix_fmt": feature.get("video.pix_fmt"),
        "fps": feature.get("video.fps"),
        "width": feature.get("video.width"),
        "height": feature.get("video.height"),
    }


def _copy_video(
    segment: layout_lib.VideoSegment, target: pathlib.Path
) -> dict[str, Any]:
    """Copies the frames of an episode to its own video file."""
    if segment.is_whole_file:
        shutil.copy2(segment.path, target)
        return {"frames": video_lib.count_frames(target), "reencoded": False}
    return video_lib.extract_segment(
        segment.path, target, segment.start_s, segment.end_s
    )
