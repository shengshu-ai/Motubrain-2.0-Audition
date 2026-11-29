# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Per-topic handlers that turn MCAP messages into MBDF parts.

The converter creates one `StreamHandler` per topic. Which handler class a
topic gets is decided by its schema name through a registry, so supporting a
new schema means registering one more class:

*   `foxglove.CompressedImage`, `foxglove.CompressedVideo`,
    `sensor_msgs/msg/CompressedImage`: JPEG frames or H.264 / H.265
    packets, written to an MP4 file without re-encoding.
*   `foxglove.CameraCalibration`, `sensor_msgs/msg/CameraInfo`: camera
    intrinsics and distortion.
*   `foxglove.FrameTransform(s)`, `tf2_msgs/msg/TFMessage`: one pose signal
    per parent/child frame pair.
*   Every other schema: the numeric content of each message, found
    structurally, becomes signals. This covers standard messages such as
    `foxglove.PoseInFrame`, `sensor_msgs/msg/JointState` and
    `sensor_msgs/msg/Imu` as well as custom messages.
"""

import abc
from collections.abc import Callable, Mapping
import pathlib
from typing import Any, ClassVar

import numpy as np

from audition.converters import mbdf_writer
from audition.converters.mcap import decode
from audition.converters.mcap import messages
from audition.converters.mcap import video
from audition.formats import signal_kinds

ROLE_SIGNAL = "signal"
ROLE_VIDEO = "video"
ROLE_CALIBRATION = "camera_calibration"
ROLE_TRANSFORM = "tf"

CLOCK_IDS = {
    "log": "mcap_log_time",
    "publish": "mcap_publish_time",
    "header": "message_header_stamp",
}

_IMAGE_TOPIC_SUFFIXES = frozenset(
    {
        "compressed",
        "image_raw",
        "image-raw",
        "image",
        "raw",
        "video",
        "color_compress",
        "color",
    }
)
_STANDARD_UNITS = {
    signal_kinds.POSE: "m,m,m,1,1,1,1",
    signal_kinds.QUATERNION: "1",
}
_UNIT_SOURCE = (
    "Foxglove / ROS convention: position in meters, quaternion dimensionless"
)
_DEFAULT_ENCODER_FPS = 30
_MIN_SERIES_LENGTH = 2
_GRIPPER_FIELDS = frozenset(
    {"position", "positions", "width", "opening", "value"}
)

_REGISTRY: dict[str, type["StreamHandler"]] = {}


def register(
    *schema_names: str,
) -> Callable[[type["StreamHandler"]], type["StreamHandler"]]:
    """Registers a handler class for the given schema names."""

    def decorator(cls: type["StreamHandler"]) -> type["StreamHandler"]:
        for name in schema_names:
            _REGISTRY[name] = cls
        return cls

    return decorator


def handler_class(schema_name: str | None) -> type["StreamHandler"]:
    """Returns the handler class for a schema name.

    Schemas without a dedicated handler get `NumericHandler`.
    """
    return _REGISTRY.get(schema_name or "", NumericHandler)


def registered_roles() -> dict[str, str]:
    """Returns the role of every schema that has a dedicated handler."""
    return {name: cls.role for name, cls in _REGISTRY.items()}


def camera_name(topic: str) -> str:
    """Derives a camera name from an image topic.

    Trailing transport components such as `compressed` are dropped and the
    rest is joined with underscores: `/head/camera0/compressed` becomes
    `head_camera0`.
    """
    parts = [part for part in topic.strip("/").split("/") if part]
    while len(parts) > 1 and parts[-1].lower() in _IMAGE_TOPIC_SUFFIXES:
        parts.pop()
    return messages.safe_name("_".join(parts))


class StreamHandler(abc.ABC):
    """Collects the messages of one topic and writes them to a builder.

    Attributes:
        topic: Topic this handler consumes.
        stream: Stream name used to name signals and timelines.
        schema_name: Schema of the messages.
        count: Number of messages consumed so far.
        skipped_reason: Why the topic is not converted, or None.
    """

    role: ClassVar[str] = ROLE_SIGNAL

    def __init__(self, topic: str, stream: str, schema_name: str, clock: str):
        self.topic = topic
        self.stream = stream
        self.schema_name = schema_name
        self.count = 0
        self.skipped_reason: str | None = None
        self._clock = clock
        self._stamps: list[int] = []

    def consume(self, message: decode.DecodedMessage) -> None:
        """Consumes one message of the topic."""
        plain = messages.to_plain(message.message)
        stamp = self._stamp(message, plain)
        self.count += 1
        if self.skipped_reason is None:
            self.add(plain, stamp)

    @abc.abstractmethod
    def add(self, message: Mapping[str, Any], stamp_ns: int) -> None:
        """Adds one message, already converted to plain values."""

    @abc.abstractmethod
    def finish(self, builder: mbdf_writer.MbdfEpisodeBuilder) -> None:
        """Writes everything collected so far to the builder."""

    @property
    def clock_id(self) -> str:
        """Identifier of the clock the timestamps were read from."""
        return CLOCK_IDS[self._clock]

    def _stamp(
        self, message: decode.DecodedMessage, plain: Mapping[str, Any]
    ) -> int:
        """Selects the timestamp of a message according to the clock."""
        if self._clock == "publish":
            return message.publish_time_ns
        if self._clock == "header" and isinstance(plain, Mapping):
            stamp = messages.header_stamp_ns(plain)
            if stamp is not None:
                return stamp
        return message.log_time_ns

    def _add_timeline(
        self, builder: mbdf_writer.MbdfEpisodeBuilder, timeline_id: str
    ) -> None:
        builder.add_timeline(
            timeline_id,
            self._stamps,
            clock_id=self.clock_id,
            is_sensor_timestamp=self._clock == "header",
            origin_note=f"topic {self.topic}",
        )


class NumericHandler(StreamHandler):
    """Extracts the numeric content of arbitrary messages as signals.

    Each numeric leaf of the message becomes one signal named
    `<stream>/<field path>`. A leaf is exported only when it is present in
    every message with the same shape; other leaves are reported as
    warnings.
    """

    def __init__(self, topic: str, stream: str, schema_name: str, clock: str):
        super().__init__(topic, stream, schema_name, clock)
        self._rows: dict[tuple[str | int, ...], list[np.ndarray]] = {}
        self._leaves: dict[tuple[str | int, ...], messages.NumericLeaf] = {}
        self._frame: str | None = None

    def add(self, message: Mapping[str, Any], stamp_ns: int) -> None:
        """See base class."""
        self._stamps.append(stamp_ns)
        if not isinstance(message, Mapping):
            message = {"value": message}
        if self._frame is None:
            self._frame = messages.frame_id(message)
        for leaf in messages.numeric_leaves(message):
            self._rows.setdefault(leaf.path, []).append(leaf.value)
            self._leaves.setdefault(leaf.path, leaf)

    def finish(self, builder: mbdf_writer.MbdfEpisodeBuilder) -> None:
        """See base class."""
        exported = 0
        timeline_id = messages.timeline_id(self.stream)
        if len(self._stamps) < _MIN_SERIES_LENGTH:
            if self.count:
                self.skipped_reason = "only a single message; not a time series"
            return
        for path, rows in self._rows.items():
            name = self._signal_name(path)
            shapes = {row.shape for row in rows}
            if len(rows) != len(self._stamps) or len(shapes) != 1:
                builder.warn(
                    f"{name} missing or shape-inconsistent across "
                    "messages; not exported as a signal"
                )
                continue
            leaf = self._leaves[path]
            kind = self._kind(path, leaf)
            unit = _STANDARD_UNITS.get(kind)
            if exported == 0:
                self._add_timeline(builder, timeline_id)
            builder.add_signal(
                name,
                np.stack(rows),
                timeline_id=timeline_id,
                kind=kind,
                unit=unit,
                unit_source=_UNIT_SOURCE if unit else None,
                coordinate_frame=self._frame,
                source=f"topic:{self.topic}:{_dotted(path)}",
                names=list(leaf.names) if leaf.names else None,
            )
            exported += 1
        if not exported and self.count:
            self.skipped_reason = "message has no exportable numeric fields"

    def _signal_name(self, path: tuple[str | int, ...]) -> str:
        return f"{self.stream}/{_dotted(path)}" if path else self.stream

    def _kind(
        self, path: tuple[str | int, ...], leaf: messages.NumericLeaf
    ) -> str:
        """Refines the structural kind with schema and field names.

        Only unambiguous conventions are used: the opening of a topic that
        mentions a gripper, joint state fields of a schema or topic that
        mentions joints, and IMU fields of a schema or topic that mentions
        an IMU.
        """
        if leaf.kind != signal_kinds.OTHER:
            return leaf.kind
        field = str(path[-1]).lower() if path else ""
        context = f"{self.schema_name} {self.topic}".lower()
        if "gripper" in context and field in _GRIPPER_FIELDS:
            return signal_kinds.GRIPPER
        if "joint" in context:
            if field in ("position", "positions"):
                return signal_kinds.JOINT_POSITION
            if field in ("velocity", "velocities"):
                return signal_kinds.JOINT_VELOCITY
            if field in ("effort", "efforts", "torque", "torques"):
                return signal_kinds.JOINT_EFFORT
        if "imu" in context:
            if "acceleration" in field:
                return signal_kinds.IMU_ACCELERATION
            if "angular_velocity" in field or field == "gyro":
                return signal_kinds.IMU_ANGULAR_VELOCITY
        return signal_kinds.OTHER


@register(
    "foxglove.CompressedImage",
    "foxglove.CompressedVideo",
    "sensor_msgs/msg/CompressedImage",
    "sensor_msgs/CompressedImage",
)
class VideoHandler(StreamHandler):
    """Writes a topic of compressed frames as an MP4 file.

    The payload is never re-encoded. JPEG images are stored as a Motion
    JPEG stream; H.264 and H.265 packets are remuxed. Which path is taken
    depends on the `format` field of the first message, because some
    recorders publish video packets under an image schema. Presentation
    times come from the message timestamps, so the container frame rate
    reflects the actual capture cadence.

    Attributes:
        camera: Camera name the video is written under.
        frame_id: Coordinate frame the frames declare, if any.
        encoding: Encoding summary, available after `finish`.
    """

    role = ROLE_VIDEO
    _PACKET_CODECS: ClassVar[dict[str, str]] = {
        "h264": "h264",
        "h265": "hevc",
        "hevc": "hevc",
    }

    def __init__(
        self,
        topic: str,
        stream: str,
        schema_name: str,
        clock: str,
        camera: str,
        target: pathlib.Path,
    ):
        super().__init__(topic, stream, schema_name, clock)
        self.camera = camera
        self.frame_id: str | None = None
        self.encoding: dict[str, Any] | None = None
        self._target = target
        self._started = False
        self._jpeg_writer: video.JpegMp4Writer | None = None
        self._codec: str | None = None
        self._raw_path = target.with_suffix(".annexb.tmp")
        self._raw_file: Any = None

    def add(self, message: Mapping[str, Any], stamp_ns: int) -> None:
        """See base class."""
        data = bytes(message["data"])
        if not self._started:
            self._start(message, data, stamp_ns)
            if self.skipped_reason is not None:
                return
        elif self._jpeg_writer is not None:
            self._jpeg_writer.feed(data, ts_ns=stamp_ns)
        if self._raw_file is not None:
            self._raw_file.write(data)
        self._stamps.append(stamp_ns)

    def finish(self, builder: mbdf_writer.MbdfEpisodeBuilder) -> None:
        """See base class."""
        if self._jpeg_writer is not None:
            self.encoding = self._jpeg_writer.close()
        elif self._raw_file is not None:
            self._raw_file.close()
            self.encoding = video.remux_annexb(
                self._raw_path,
                self._target,
                codec=self._codec,
                timestamps_ns=self._stamps,
            )
        else:
            return
        builder.add_video(self.camera, encoding=self.encoding)
        self._add_timeline(builder, f"video_{self.camera}")

    def _start(
        self, message: Mapping[str, Any], data: bytes, stamp_ns: int
    ) -> None:
        """Chooses the writing path from the first message."""
        self._started = True
        frame_format = str(message.get("format") or "").lower()
        self.frame_id = messages.frame_id(message)
        if "depth" in frame_format or "16uc1" in frame_format:
            self.skipped_reason = (
                f"depth image ({frame_format}) is not converted to video"
            )
        elif frame_format in self._PACKET_CODECS:
            self._codec = self._PACKET_CODECS[frame_format]
            # The file stays open across messages and is closed in finish.
            self._raw_file = open(self._raw_path, "wb")  # noqa: SIM115
        elif "jp" in frame_format:
            self._jpeg_writer = video.JpegMp4Writer(
                self._target,
                data,
                fps=_DEFAULT_ENCODER_FPS,
                first_ts_ns=stamp_ns,
            )
        else:
            self.skipped_reason = (
                f"frame format {frame_format or 'undeclared'} is unsupported "
                "(supports JPEG, H.264, H.265)"
            )


@register(
    "foxglove.CameraCalibration",
    "sensor_msgs/msg/CameraInfo",
    "sensor_msgs/CameraInfo",
)
class CalibrationHandler(StreamHandler):
    """Reads camera intrinsics and distortion from calibration messages.

    The first message defines the calibration; later messages are compared
    with it so that a calibration that changes during the episode is
    reported. The converter pairs the handler with a camera afterwards.

    Attributes:
        intrinsic: 3x3 projection matrix, or None before any message.
        width: Declared image width.
        height: Declared image height.
        frame_id: Coordinate frame of the camera.
        declaration: Distortion model and coefficients.
        changed: Whether a later message carried a different matrix.
    """

    role = ROLE_CALIBRATION

    def __init__(self, topic: str, stream: str, schema_name: str, clock: str):
        super().__init__(topic, stream, schema_name, clock)
        self.intrinsic: np.ndarray | None = None
        self.width: int | None = None
        self.height: int | None = None
        self.frame_id: str | None = None
        self.declaration: dict[str, Any] = {}
        self.changed = False

    def add(self, message: Mapping[str, Any], stamp_ns: int) -> None:
        """See base class."""
        matrix = _field(message, "K", "k")
        if matrix is None or len(matrix) != 9:
            return
        intrinsic = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        if self.intrinsic is not None:
            self.changed = self.changed or not np.array_equal(
                intrinsic, self.intrinsic
            )
            return
        self.intrinsic = intrinsic
        self.width = int(message.get("width") or 0) or None
        self.height = int(message.get("height") or 0) or None
        self.frame_id = messages.frame_id(message)
        distortion = _field(message, "D", "d")
        self.declaration = {
            "intrinsic_model": "pinhole",
            "distortion_model": message.get("distortion_model") or None,
            "D": [float(value) for value in distortion or []],
            "width": self.width,
            "height": self.height,
            "source_topic": self.topic,
        }

    def finish(self, builder: mbdf_writer.MbdfEpisodeBuilder) -> None:
        """See base class."""
        if self.changed:
            builder.warn(
                f"{self.topic} intrinsics changed within the episode; "
                "using the first"
            )


@register(
    "foxglove.FrameTransform",
    "foxglove.FrameTransforms",
    "tf2_msgs/msg/TFMessage",
    "tf2_msgs/TFMessage",
)
class TransformHandler(StreamHandler):
    """Collects frame transforms as one pose signal per frame pair.

    Each parent/child pair becomes the signal
    `<stream>/<parent>.<child>` holding `[x, y, z, qx, qy, qz, qw]`, the
    pose of the child frame in the parent frame.

    Attributes:
        pairs: Rows and timestamps collected per `(parent, child)` pair.
    """

    role = ROLE_TRANSFORM

    def __init__(self, topic: str, stream: str, schema_name: str, clock: str):
        super().__init__(topic, stream, schema_name, clock)
        self.pairs: dict[tuple[str, str], dict[str, list]] = {}

    def add(self, message: Mapping[str, Any], stamp_ns: int) -> None:
        """See base class."""
        transforms = message.get("transforms")
        if transforms is None:
            transforms = [message]
        for transform in transforms:
            parent = transform.get("parent_frame_id") or messages.frame_id(
                transform
            )
            child = transform.get("child_frame_id")
            body = transform.get("transform") or transform
            translation = body.get("translation")
            rotation = body.get("rotation")
            if not (parent and child and translation and rotation):
                continue
            pair = self.pairs.setdefault(
                (str(parent), str(child)), {"stamps": [], "rows": []}
            )
            pair["stamps"].append(stamp_ns)
            pair["rows"].append(
                [
                    float(translation["x"]),
                    float(translation["y"]),
                    float(translation["z"]),
                    float(rotation["x"]),
                    float(rotation["y"]),
                    float(rotation["z"]),
                    float(rotation["w"]),
                ]
            )

    def finish(self, builder: mbdf_writer.MbdfEpisodeBuilder) -> None:
        """See base class."""
        for (parent, child), pair in self.pairs.items():
            name = f"{self.stream}/{parent}.{child}"
            timeline_id = messages.timeline_id(name)
            builder.add_timeline(
                timeline_id,
                pair["stamps"],
                clock_id=self.clock_id,
                is_sensor_timestamp=self._clock == "header",
                origin_note=f"topic {self.topic}: {parent} -> {child}",
            )
            builder.add_signal(
                name,
                np.asarray(pair["rows"], dtype=np.float64),
                timeline_id=timeline_id,
                kind=signal_kinds.POSE,
                unit=_STANDARD_UNITS[signal_kinds.POSE],
                unit_source=_UNIT_SOURCE,
                coordinate_frame=parent,
                source=f"topic:{self.topic}:{parent}->{child}",
                names=["x", "y", "z", "qx", "qy", "qz", "qw"],
            )

    def pose_of(self, child: str) -> tuple[str, np.ndarray] | None:
        """Returns the parent frame and the poses of a child frame."""
        for (parent, name), pair in self.pairs.items():
            if name == child:
                return parent, np.asarray(pair["rows"], dtype=np.float64)
        return None


# Common pose, joint and IMU schemas share NumericHandler. Registering them
# makes their role visible through `registered_roles()` and keeps JSON,
# Protobuf and ROS 2 encodings on the same conversion path.
register(
    "foxglove.PoseInFrame",
    "foxglove.Pose",
    "geometry_msgs/msg/PoseStamped",
    "geometry_msgs/PoseStamped",
    "geometry_msgs/msg/Pose",
    "geometry_msgs/Pose",
    "sensor_msgs/msg/JointState",
    "sensor_msgs/JointState",
    "foxglove.IMUMeasurement",
    "sensor_msgs/msg/Imu",
    "sensor_msgs/Imu",
)(NumericHandler)


def _field(message: Mapping[str, Any], *names: str) -> Any:
    """Returns the first present field among alternative spellings."""
    for name in names:
        if message.get(name) is not None:
            return message[name]
    return None


def _dotted(path: tuple[str | int, ...]) -> str:
    return ".".join(str(part) for part in path)
