# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""MCAP to MBDF converter driven by message schemas.

One MCAP file is one episode. The converter does not need a per-dataset
preset: it looks at the schema of every topic and picks a handler for it
(see `audition.converters.mcap.handlers`). Foxglove schemas and the common
ROS 2 messages are recognized by name; the numeric content of every other
message is found structurally, so custom messages still yield signals.

Nothing is resampled. Each topic keeps its own timeline, read from the MCAP
log time by default; `clock` selects the publish time or the timestamp
carried in the message instead.

What cannot be derived from schemas can be declared through parameters:
which topics to read, camera names, the semantic kind of a signal, and the
task instruction.
"""

from collections.abc import Iterator
import pathlib
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.converters import mbdf_writer
from audition.converters.mcap import decode
from audition.converters.mcap import handlers as handlers_lib
from audition.converters.mcap import messages
from audition.converters.mcap import view as view_lib
from audition.formats import inputs
from audition.formats import signal_kinds

VERSION = "1.0.0"

_KIND_PRIORITY = (
    signal_kinds.POSE,
    signal_kinds.JOINT_POSITION,
    signal_kinds.STATE_VECTOR,
)
_DEFAULT_MAPPING_TOLERANCE_NS = 100_000_000


class McapConverter(protocols.Converter):
    """Converts MCAP recordings to MBDF using schema-driven handlers."""

    converter_id = "mcap-to-mbdf"
    source_format = "mcap"
    target_format = "mbdf"
    version = VERSION
    emits_mbdf_schema = mbdf_writer.SCHEMA_VERSION
    source_view_api = "mcap-view@2"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the converter parameters."""
        string_list = {"type": "array", "items": {"type": "string"}}
        return {
            "type": "object",
            "properties": {
                "topics": {
                    **string_list,
                    "default": [],
                    "description": "topics to read; empty = all",
                },
                "exclude_topics": {
                    **string_list,
                    "default": [],
                    "description": "topics to exclude",
                },
                "clock": {
                    "type": "string",
                    "enum": sorted(handlers_lib.CLOCK_IDS),
                    "default": "log",
                    "description": (
                        "timeline source: log (record time), publish "
                        "(publish time) "
                        "or header (message stamp)"
                    ),
                },
                "stream_names": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "topic → stream name; default strips leading /"
                    ),
                },
                "camera_names": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "image topic → camera name; default derived from topic"
                    ),
                },
                "signal_kinds": {
                    "type": "object",
                    "default": {},
                    "description": (
                        "signal name → semantic kind (pose / joint_position "
                        "/ "
                        "gripper / action, ...); overrides auto detection"
                    ),
                },
                "primary_timeline": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "stream name used as the primary timeline; default "
                        "auto-selected"
                    ),
                },
                "instruction": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "task instruction text (MCAP has no unified "
                        "instruction convention)"
                    ),
                },
                "no_video": {"type": "boolean", "default": False},
                "max_messages_per_topic": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "default": None,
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
        """Returns whether `uri` is an MCAP file or a directory of them."""
        path = pathlib.Path(uri)
        if path.is_file():
            return path.suffix == ".mcap"
        return path.is_dir() and any(path.glob("*.mcap"))

    def iter_episodes(
        self, root: str, params: dict[str, Any]
    ) -> Iterator[inputs.EpisodeInput]:
        """Yields one episode per MCAP file under `root`."""
        base = pathlib.Path(root)
        files = [base] if base.is_file() else sorted(base.glob("*.mcap"))
        for file in files:
            yield inputs.EpisodeInput(
                input_id=file.stem,
                episode_id=file.stem,
                uri=str(file),
                format=self.source_format,
            )

    def open_view(
        self, episode: Any, params: dict[str, Any]
    ) -> view_lib.McapView:
        """Opens the read-only source view of an episode."""
        return view_lib.McapView(episode.uri, episode.episode_id, params)

    def convert(
        self,
        episode: inputs.EpisodeInput,
        output_dir: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        """Converts one MCAP file and writes it to `output_dir`.

        Args:
            episode: Episode to convert.
            output_dir: Directory to write the MBDF episode to.
            params: Converter parameters; defaults are filled in.

        Returns:
            A conversion report. Data defects and missing evidence are
            returned as an error report instead of being raised.
        """
        resolved = self.resolve_params(params)
        try:
            return self._convert(episode, pathlib.Path(output_dir), resolved)
        except status.EvidenceInsufficientError as exc:
            return self._error_report(
                episode, resolved, exc, "evidence_insufficient"
            )
        except status.DataDefectError as exc:
            return self._error_report(episode, resolved, exc, "data_defect")

    def _convert(
        self,
        episode: inputs.EpisodeInput,
        out: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        table = decode.channel_table(episode.uri)
        builder = mbdf_writer.MbdfEpisodeBuilder(
            out,
            episode.episode_id,
            source={
                "format": self.source_format,
                "converter_id": self.converter_id,
                "converter_version": VERSION,
                "uri": episode.uri,
            },
        )
        stream_handlers = self._create_handlers(table, params, builder)
        for message in decode.iter_decoded(
            episode.uri,
            topics=sorted(stream_handlers),
            max_per_topic=params["max_messages_per_topic"],
        ):
            stream_handlers[message.topic].consume(message)
        for handler in stream_handlers.values():
            handler.finish(builder)
        self._apply_signal_kinds(builder, params)
        self._add_cameras(builder, stream_handlers)
        primary = self._choose_primary_timeline(builder, params)
        if primary is None:
            raise status.EvidenceInsufficientError(
                "no convertible numeric signals or video found in MCAP",
                reason_code="UNSUPPORTED_SOURCE_BINDING",
                observed={"topics": sorted(table)},
                suggestion=(
                    "check topics / exclude_topics parameters against "
                    "message schemas"
                ),
            )
        builder.set_primary_timeline(primary)
        self._add_video_mappings(builder, stream_handlers, primary)
        builder.set_instruction(
            params["instruction"]
            or "unknown instruction (source has no task text)"
        )
        unmapped = self._report_unmapped(builder, table, stream_handlers)
        result = builder.build()
        return self._report(
            episode,
            params,
            execution_status="completed",
            mbdf_schema_version=mbdf_writer.SCHEMA_VERSION,
            mapping={
                "timelines": result.timelines,
                "mappings": result.mappings,
                "source_topics": {
                    topic: handler.stream
                    for topic, handler in stream_handlers.items()
                    if handler.skipped_reason is None
                },
                "unmapped_topics": unmapped,
            },
            validation_findings=result.findings,
            warnings=result.warnings,
        )

    def _create_handlers(
        self,
        table: dict[str, dict[str, Any]],
        params: dict[str, Any],
        builder: mbdf_writer.MbdfEpisodeBuilder,
    ) -> dict[str, handlers_lib.StreamHandler]:
        """Creates one handler per selected topic."""
        wanted = set(params["topics"] or table)
        excluded = set(params["exclude_topics"] or [])
        stream_names = dict(params["stream_names"] or {})
        camera_names = dict(params["camera_names"] or {})
        used_cameras: set[str] = set()
        created: dict[str, handlers_lib.StreamHandler] = {}
        for topic in sorted(table):
            if topic not in wanted or topic in excluded:
                continue
            schema_name = table[topic]["schema_name"] or ""
            cls = handlers_lib.handler_class(schema_name)
            stream = stream_names.get(topic, messages.stream_name(topic))
            if cls.role == handlers_lib.ROLE_VIDEO:
                if params["no_video"]:
                    continue
                camera = camera_names.get(topic) or handlers_lib.camera_name(
                    topic
                )
                if camera in used_cameras:
                    camera = messages.safe_name(messages.stream_name(topic))
                used_cameras.add(camera)
                created[topic] = cls(
                    topic,
                    stream,
                    schema_name,
                    params["clock"],
                    camera,
                    builder.video_path(camera),
                )
            else:
                created[topic] = cls(
                    topic, stream, schema_name, params["clock"]
                )
        if params["no_video"]:
            builder.warn("no_video=True: video not extracted")
        return created

    def _apply_signal_kinds(
        self, builder: mbdf_writer.MbdfEpisodeBuilder, params: dict[str, Any]
    ) -> None:
        """Applies the `signal_kinds` overrides to the collected signals."""
        overrides = dict(params["signal_kinds"] or {})
        if not overrides:
            return
        unknown = sorted(set(overrides) - set(builder.signal_names))
        if unknown:
            builder.warn(
                f"signal_kinds names signals that do not exist: {unknown}"
            )
        builder.override_kinds(
            {
                name: kind
                for name, kind in overrides.items()
                if name not in unknown
            }
        )

    def _add_cameras(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        stream_handlers: dict[str, handlers_lib.StreamHandler],
    ) -> None:
        """Pairs calibration topics with video topics and adds cameras.

        A calibration topic belongs to the video topic in the same topic
        directory. When several calibrations share that directory, the one
        whose declared image size equals the video size is used. The
        extrinsic comes from a frame transform whose child frame is the
        camera frame.
        """
        videos = [
            handler
            for handler in stream_handlers.values()
            if handler.role == handlers_lib.ROLE_VIDEO
            and getattr(handler, "encoding", None)
        ]
        calibrations = [
            handler
            for handler in stream_handlers.values()
            if isinstance(handler, handlers_lib.CalibrationHandler)
            and handler.intrinsic is not None
        ]
        transforms = [
            handler
            for handler in stream_handlers.values()
            if isinstance(handler, handlers_lib.TransformHandler)
        ]
        paired: set[str] = set()
        for video_handler in videos:
            calibration = _match_calibration(video_handler, calibrations)
            if calibration is None:
                continue
            paired.add(calibration.topic)
            frame = calibration.frame_id or video_handler.frame_id
            extrinsic, context = _extrinsic_for(frame, transforms)
            builder.add_camera(
                video_handler.camera,
                intrinsic=calibration.intrinsic,
                extrinsic=extrinsic,
                calibration=calibration.declaration,
                extrinsic_context=context,
            )
        for calibration in calibrations:
            if calibration.topic in paired:
                continue
            directory = _topic_directory(calibration.topic)
            if any(_topic_directory(v.topic) == directory for v in videos):
                # A second calibration of an already paired camera, for
                # example one for a resized image.
                continue
            builder.add_camera(
                handlers_lib.camera_name(directory or calibration.topic),
                intrinsic=calibration.intrinsic,
                calibration=calibration.declaration,
            )

    def _choose_primary_timeline(
        self, builder: mbdf_writer.MbdfEpisodeBuilder, params: dict[str, Any]
    ) -> str | None:
        """Selects the timeline that defines the episode frame count.

        The `primary_timeline` parameter wins. Otherwise the timeline of
        the first pose, joint position or state signal is used, then any
        signal timeline, then any timeline.
        """
        declared = params["primary_timeline"]
        if declared:
            candidate = messages.timeline_id(declared)
            if candidate in builder.timeline_ids:
                return candidate
            builder.warn(
                f"primary_timeline={declared} does not exist; falling "
                "back to auto-select"
            )
        for kind in _KIND_PRIORITY:
            for name in builder.signal_names:
                if builder.signal_kind(name) == kind:
                    return builder.signal_timeline(name)
        for name in builder.signal_names:
            return builder.signal_timeline(name)
        return next(iter(builder.timeline_ids), None)

    def _add_video_mappings(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        stream_handlers: dict[str, handlers_lib.StreamHandler],
        primary: str,
    ) -> None:
        """Requests a mapping from each video timeline to the primary one."""
        primary_period = _median_period_ns(builder.timeline(primary))
        for handler in stream_handlers.values():
            if handler.role != handlers_lib.ROLE_VIDEO:
                continue
            timeline = f"video_{handler.camera}"
            if timeline == primary or timeline not in builder.timeline_ids:
                continue
            period = max(
                primary_period, _median_period_ns(builder.timeline(timeline))
            )
            builder.add_mapping(timeline, primary, max(period // 2, 1))

    def _report_unmapped(
        self,
        builder: mbdf_writer.MbdfEpisodeBuilder,
        table: dict[str, dict[str, Any]],
        stream_handlers: dict[str, handlers_lib.StreamHandler],
    ) -> list[str]:
        """Records the topics that were not converted and why."""
        unmapped = sorted(set(table) - set(stream_handlers))
        for topic, handler in stream_handlers.items():
            if handler.skipped_reason is not None:
                unmapped.append(topic)
                builder.warn(f"{topic} not converted: {handler.skipped_reason}")
        return sorted(unmapped)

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


def _median_period_ns(stamps: list[int]) -> int:
    """Returns the median sampling period of a timeline."""
    if len(stamps) < 2:
        return _DEFAULT_MAPPING_TOLERANCE_NS
    return int(np.median(np.diff(np.asarray(stamps))))


def _topic_directory(topic: str) -> str:
    """Returns the topic without its last path component."""
    return topic.rstrip("/").rpartition("/")[0]


def _match_calibration(
    video_handler: handlers_lib.StreamHandler,
    calibrations: list[handlers_lib.CalibrationHandler],
) -> handlers_lib.CalibrationHandler | None:
    """Finds the calibration that belongs to a video topic."""
    directory = _topic_directory(video_handler.topic)
    candidates = sorted(
        (c for c in calibrations if _topic_directory(c.topic) == directory),
        key=lambda c: c.topic,
    )
    if not candidates:
        return None
    encoding = video_handler.encoding or {}
    size = (encoding.get("width"), encoding.get("height"))
    for candidate in candidates:
        if (candidate.width, candidate.height) == size:
            return candidate
    return candidates[0]


def _extrinsic_for(
    frame: str | None, transforms: list[handlers_lib.TransformHandler]
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Builds the camera extrinsic from a frame transform.

    A frame transform gives the pose of the child frame in the parent
    frame, so it maps points from the camera frame to the parent frame.

    Returns:
        The `[T, 4, 4]` matrices and a declaration of what they map
        between, or `(None, None)` when no transform has the camera frame
        as its child.
    """
    if not frame:
        return None, None
    for handler in transforms:
        found = handler.pose_of(frame)
        if found is None:
            continue
        parent, poses = found
        context = {
            "maps_from": frame,
            "maps_to": parent,
            "convention": "c2w",
            "source_topic": handler.topic,
        }
        return _pose_matrices(poses), context
    return None, None


def _pose_matrices(poses: np.ndarray) -> np.ndarray:
    """Converts `[T, 7]` poses (xyz, quaternion xyzw) to 4x4 matrices."""
    x, y, z, w = (poses[:, index] for index in range(3, 7))
    norm = x * x + y * y + z * z + w * w
    norm = np.where(norm == 0.0, 1.0, norm)
    matrices = np.zeros((len(poses), 4, 4), dtype=np.float64)
    matrices[:, 0, 0] = 1 - 2 * (y * y + z * z) / norm
    matrices[:, 0, 1] = 2 * (x * y - z * w) / norm
    matrices[:, 0, 2] = 2 * (x * z + y * w) / norm
    matrices[:, 1, 0] = 2 * (x * y + z * w) / norm
    matrices[:, 1, 1] = 1 - 2 * (x * x + z * z) / norm
    matrices[:, 1, 2] = 2 * (y * z - x * w) / norm
    matrices[:, 2, 0] = 2 * (x * z - y * w) / norm
    matrices[:, 2, 1] = 2 * (y * z + x * w) / norm
    matrices[:, 2, 2] = 1 - 2 * (x * x + y * y) / norm
    matrices[:, :3, 3] = poses[:, :3]
    matrices[:, 3, 3] = 1.0
    return matrices
