# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Lazy reader for one MBDF episode.

`MbdfView` gives operators read access to an episode directory. Files are
loaded on first use and cached for the lifetime of the view. See the package
docstring of `audition.formats.mbdf` for the on-disk layout.

Validity flags are stored in ``state.pt`` under ``<signal>__valid__`` (boolean
or integer tensor, non-zero means valid) and are returned as closed
run-length intervals.

Two kinds of episode are supported:

*   Episodes written by the converters of this framework. Their ``meta.json``
    declares ``signals``, ``cameras``, ``frame_count`` and ``signal_specs``,
    and ``timestamps/`` holds the timelines.
*   Episodes whose ``meta.json`` does not list signals or cameras and that
    keep no per-frame timestamps because all data is already aligned to one
    frame axis. Signals are then the keys of ``state.pt``, cameras the keys
    of ``camera.pt`` and the frame count is the leading dimension of the
    first signal. Without timestamp files a profile may explicitly bind a
    nominal state grid or video presentation timestamps.
"""

from __future__ import annotations

from collections.abc import Iterator
import copy
import json
import pathlib
from typing import Any

import numpy as np

from audition import dataview
from audition import deps
from audition import protocols
from audition import status
from audition.formats.mbdf import data_access
from audition.formats.mbdf import native as native_layout


class VideoFrameIterator:
    """Iterates over the decoded frames of a video file.

    Frames are produced as read-only RGB arrays of shape ``[H, W, 3]``, so an
    in-place write raises `ValueError` instead of altering evidence.

    Attributes:
        path: Video file that is decoded.
        max_frames: Upper bound on the number of frames produced; None
            decodes the whole video.
    """

    def __init__(self, path: pathlib.Path, max_frames: int | None = None):
        self.path = path
        self.max_frames = max_frames
        self._frames = self._open()

    def _open(self) -> Any:
        """Opens the video container.

        Raises:
            status.DependencyMissingError: If PyAV cannot be imported.
        """
        try:
            import av
        except ImportError as exc:
            raise status.DependencyMissingError(
                "video decoding requires PyAV (pip install ss-audition)"
            ) from exc
        return av.open(str(self.path))

    def __iter__(self) -> Iterator[np.ndarray]:
        for index, frame in enumerate(self._frames.decode(video=0)):
            if self.max_frames is not None and index >= self.max_frames:
                return
            pixels = frame.to_ndarray(format="rgb24")
            pixels.setflags(write=False)
            yield pixels


class MbdfView(protocols.EpisodeView):
    """Lazy, caching view of one MBDF episode directory.

    Signals and camera calibration are returned as copies, so an operator
    that modifies them in place cannot affect the cache or later operators.

    Attributes:
        format: Always ``"mbdf"``.
        uri: Episode directory.
        episode_id: Identifier of the episode given by the caller.
    """

    format = "mbdf"

    def __init__(
        self,
        uri: str,
        episode_id: str,
        *,
        data_bindings: dict[str, dict[str, str]] | None = None,
        native: dict[str, Any] | None = None,
    ):
        if native is not None:
            native_layout.validate(native)
        self._native = copy.deepcopy(native or {})
        self._derived_signals: dict[str, str] = {}
        self._derived_times: dict[str, dict] = {}
        self._decoded_video_counts: dict[tuple[int, ...], int] = {}
        self.uri = uri
        self.episode_id = episode_id
        self._root = pathlib.Path(uri)
        self._meta: dict[str, Any] | None = None
        self._state: dict[str, Any] | None = None
        self._camera: dict[str, Any] | None = None
        self._tensor_containers: dict[str, tuple[tuple[int, ...], Any]] = {}
        self._data_access = data_access.MbdfDataAccess(self, data_bindings)

    @property
    def data_bindings(self) -> dict[str, dict[str, str]]:
        """Returns the bindings used by the logical data reader."""
        return self._data_access.bindings

    @data_bindings.setter
    def data_bindings(self, bindings: dict[str, dict[str, str]]) -> None:
        self._data_access = data_access.MbdfDataAccess(self, bindings)

    # Logical data interface. The asset-specific readers further down remain
    # available alongside it.
    def data_capabilities(self) -> frozenset[str]:
        """Returns the data kinds the logical interface can read."""
        return self._data_access.data_capabilities()

    def list_data(self, kind: str) -> tuple[dataview.DataRef, ...]:
        """Lists every logical object of one kind."""
        return self._data_access.list_data(kind)

    def describe_data(self, ref: dataview.DataRef) -> dataview.DataDescriptor:
        """Describes one logical object without raising on access failures."""
        return self._data_access.describe_data(ref)

    def read_data(self, ref: dataview.DataRef) -> dataview.DataObject:
        """Reads one logical object and returns an independent copy."""
        return self._data_access.read_data(ref)

    def iter_data(
        self,
        ref: dataview.DataRef,
        *,
        chunk_size: int = 1024,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[dataview.DataChunk]:
        """Iterates over one logical object in chunks."""
        return self._data_access.iter_data(
            ref, chunk_size=chunk_size, start=start, stop=stop
        )

    @property
    def meta(self) -> dict[str, Any]:
        """The content of ``meta.json``.

        Raises:
            dataview.DataAccessError: If ``meta.json`` is absent.
        """
        if self._meta is None:
            path = self._root / "meta.json"
            if not path.is_file():
                raise dataview.DataAccessError(
                    dataview.DataRef("metadata", "episode"),
                    "missing",
                    f"missing meta.json: {self._root}",
                )
            self._meta = json.loads(path.read_text(encoding="utf-8"))
        return self._meta

    @property
    def mbdf_schema_version(self) -> str:
        """The declared schema version; ``"0.0.1"`` when none is declared."""
        return self.meta.get("schema_version", "0.0.1")

    def list_signals(self) -> list[str]:
        """Returns the signal names, without validity companions.

        When ``meta.json`` does not list signals, the keys of ``state.pt``
        are used.
        """
        declared = self.meta.get("signals")
        if declared is None:
            declared = (
                list(self._load_state())
                if (self._root / "state.pt").is_file()
                else []
            )
        elif (
            self._native.get("action_channels")
            and (self._root / "state.pt").is_file()
        ):
            self._load_state()
            declared = [
                *declared,
                *(
                    name
                    for name in self._derived_signals
                    if name not in declared
                ),
            ]
        return [name for name in declared if not name.endswith("__valid__")]

    def list_cameras(self) -> list[str]:
        """Returns the camera names.

        When ``meta.json`` does not list cameras, the keys of ``camera.pt``
        are used.
        """
        declared = self.meta.get("cameras")
        if declared is None:
            declared = (
                list(self._load_camera_file())
                if (self._root / "camera.pt").is_file()
                else []
            )
        return list(declared)

    def list_timelines(self) -> list[str]:
        """Returns the identifiers of the timelines in ``timestamps/``.

        The list is empty for episodes that keep no per-frame timestamps.
        """
        directory = self._root / "timestamps"
        names = {path.stem for path in directory.glob("*.json")}
        if (
            reference := self._native.get("state_reference")
        ) and reference in self.list_signals():
            names.add("state")
        if self._native.get("video_pts"):
            names.update(
                f"video_{pathlib.Path(path).stem}"
                for path in self.list_videos()
            )
        return sorted(names)

    @property
    def layout(self) -> str:
        """The layout of the episode.

        ``"audition"`` for episodes whose ``meta.json`` lists signals, and
        ``"mbdf-new"`` for episodes whose ``meta.json`` does not.
        """
        return "audition" if "signals" in self.meta else "mbdf-new"

    @property
    def provided_modalities(self) -> frozenset[str]:
        """The evidence modalities that are actually present.

        Camera calibration counts as present when cameras are listed and
        ``camera.pt`` exists; video counts as present when the episode holds
        at least one ``*.mp4`` file.
        """
        modalities: set[str] = set()
        if self.list_cameras() and (self._root / "camera.pt").is_file():
            modalities.add(protocols.MODALITY_CAMERA_CALIBRATION)
        if self.list_videos():
            modalities.add(protocols.MODALITY_VIDEO)
        return frozenset(modalities)

    def has_modality(self, name: str) -> bool:
        """Returns whether an evidence modality is present."""
        return name in self.provided_modalities

    def list_videos(self) -> list[str]:
        """Returns the paths of all ``*.mp4`` files, relative to the root."""
        return [
            str(path.relative_to(self._root))
            for path in sorted(self._root.rglob("*.mp4"))
        ]

    def frame_count(self, signal: str | None = None) -> int:
        """Returns the number of frames of the episode or of one signal.

        Args:
            signal: Signal whose leading dimension is returned. When None,
                the positive ``frame_count`` declared in ``meta.json`` is
                returned, or the leading dimension of the first signal if
                none is declared.

        Returns:
            The number of frames.
        """
        if signal is None:
            declared = self.meta.get("frame_count")
            if isinstance(declared, int) and declared > 0:
                return declared
            signal = self.list_signals()[0]
        return int(self._signal_tensor(signal).shape[0])

    def signal_spec(self, name: str) -> protocols.SignalSpec:
        """Returns the declared unit, frame, role and source of a signal.

        Fields that ``meta.json`` does not declare are None, except the role,
        which defaults to ``"state"``.
        """
        spec = self.signal_metadata(name)
        return protocols.SignalSpec(
            unit=spec.get("unit"),
            frame=spec.get("frame"),
            role=spec.get("role", "state"),
            source=spec.get("source"),
        )

    def signal_metadata(self, name: str) -> dict[str, Any]:
        """Returns signal semantics with native profile bindings."""
        spec = dict((self.meta.get("signal_specs") or {}).get(name) or {})
        channels = self._native.get("action_channels") or []
        if channels and name in ("observation.state", "action"):
            self._load_state()
            if name in self._derived_signals:
                spec.update(role="derived", source=self._derived_signals[name])
        if self._native.get("state_reference") and (
            name in channels
            or name in self._derived_signals
            or name == self._native["state_reference"]
        ):
            spec.setdefault("timeline_id", "state")
        return spec

    def _load_state(self) -> dict[str, Any]:
        """Loads and caches ``state.pt``.

        Raises:
            dataview.DataAccessError: If ``state.pt`` is absent.
        """
        if self._state is None:
            path = self._root / "state.pt"
            if not path.is_file():
                raise dataview.DataAccessError(
                    dataview.DataRef("signal", "*"),
                    "missing",
                    f"missing state.pt: {self._root}",
                )
            self._state = self._load_tensor_container("state.pt")
            channels = self._native.get("action_channels")
            if channels:
                # Keep derived entries separate from the on-disk root.
                self._state = self._state.copy()
                if "observation.state" not in self._state:
                    packed = native_layout.packed_state(self._state, channels)
                    if packed is not None:
                        self._state["observation.state"] = packed
                        self._derived_signals["observation.state"] = (
                            "concatenate:" + ",".join(channels)
                        )
                if "action" not in self._state:
                    state = self._state.get("observation.state")
                    if deps.is_tensor(state) and state.ndim == 2:
                        self._state["action"] = deps.torch.cat(
                            (state[1:], state[-1:])
                        )
                        self._derived_signals["action"] = (
                            "next:observation.state; repeat final frame"
                        )
        return self._state

    def load_signal(self, name: str) -> deps.torch.Tensor:
        """Returns an independent copy of a signal.

        The copy keeps the view read-only in effect: an operator that
        modifies the tensor in place affects neither the cache nor later
        operators. Copying costs one memcpy, far less than loading the file
        again. A trusted operator that really needs zero-copy access can read
        the raw file with `load_pt` at its own risk.

        Args:
            name: Signal name.

        Returns:
            A detached clone of the signal tensor.

        Raises:
            dataview.DataAccessError: If ``state.pt`` or the signal is
                absent.
        """
        return self._signal_tensor(name).detach().clone()

    def _signal_tensor(self, name: str) -> deps.torch.Tensor:
        """Returns the cached tensor of a signal without copying it."""
        state = self._load_state()
        if name not in state:
            raise dataview.DataAccessError(
                dataview.DataRef("signal", name),
                "missing",
                f"state.pt lacks signal {name} (episode={self.episode_id})",
            )
        return state[name]

    def load_validity(self, signal: str) -> protocols.ValidityPayload | None:
        """Returns the valid frame intervals of a signal.

        Args:
            signal: Signal name.

        Returns:
            The closed intervals of valid frames, or None when the episode
            stores no validity flags for the signal.

        Raises:
            dataview.DataAccessError: If ``state.pt`` is absent.
        """
        state = self._load_state()
        key = f"{signal}__valid__"
        if key not in state:
            return None
        flags = state[key]
        mask = flags if flags.dtype == deps.torch.bool else flags != 0
        return protocols.ValidityPayload(
            signal=signal,
            rle=_true_runs(mask),
            note="invalid mask (1=valid)",
        )

    def _load_camera_file(self) -> dict[str, Any]:
        """Loads and caches ``camera.pt``.

        Raises:
            dataview.DataAccessError: If ``camera.pt`` is absent.
        """
        path = self._root / "camera.pt"
        if not path.is_file():
            raise dataview.DataAccessError(
                dataview.DataRef("camera", "*"),
                "missing",
                f"missing camera.pt: {self._root}",
            )
        if self._camera is None:
            self._camera = self._load_tensor_container("camera.pt")
        return self._camera

    def load_camera(self, name: str) -> protocols.CameraPayload:
        """Returns the calibration of a camera.

        The tensors are copies, for the same reason as in `load_signal`.

        Args:
            name: Camera name.

        Returns:
            The intrinsic matrix, the extrinsic matrices if stored, and the
            extra calibration declared in ``quality_manifest.json``.

        Raises:
            dataview.DataAccessError: If ``camera.pt`` or the camera is
                absent.
        """
        self._load_camera_file()
        if name not in self._camera:
            raise dataview.DataAccessError(
                dataview.DataRef("camera", name),
                "missing",
                f"camera.pt lacks camera {name} (episode={self.episode_id})",
            )
        entry = self._camera[name]
        extrinsic = entry.get("extrinsic")
        return protocols.CameraPayload(
            intrinsic=entry["intrinsic"].detach().clone(),
            extrinsic=extrinsic.detach().clone()
            if extrinsic is not None
            else None,
            calibration=self._calibration_extra(name),
        )

    def _calibration_extra(self, name: str) -> dict[str, Any] | None:
        """Returns the extra calibration a converter declared for a camera.

        The entry ``camera_calibration.<name>`` of ``quality_manifest.json``
        holds details such as the distortion model and its coefficients.
        """
        path = self._root / "quality_manifest.json"
        original = native_layout.calibration(
            self.meta, name, self._native.get("intrinsic_model")
        )
        if not path.is_file():
            return original
        entry = (
            json.loads(path.read_text(encoding="utf-8")).get(
                "camera_calibration"
            )
            or {}
        ).get(name)
        if not isinstance(entry, dict):
            return original
        if not original:
            return entry
        merged = {**original, **entry}
        # Resolve aliases within the manifest before falling back to native
        # metadata, so a native canonical key cannot shadow a manifest alias.
        if "distortion_model" in entry or "model" in entry:
            model = entry.get("distortion_model", entry.get("model"))
            merged["distortion_model"] = model
            if "distortion" not in entry and isinstance(
                original.get("distortion"), dict
            ):
                merged["distortion"] = {
                    **original["distortion"],
                    "model": model,
                }
        # A top-level manifest coefficient vector also supersedes a native
        # distortion block, which consumers would otherwise consult first.
        if "distortion" in original and "distortion" not in entry:
            for key in ("D", "coefficients", "param"):
                if key in entry:
                    merged["distortion"] = entry[key]
                    break
        return merged

    def _resolve_within_root(
        self,
        relative: str,
        ref: dataview.DataRef,
        *,
        subdir: str | None = None,
    ) -> pathlib.Path:
        """Resolves a relative asset path inside the episode root."""
        if not isinstance(relative, str) or not relative or "\x00" in relative:
            raise dataview.DataAccessError(
                ref, "unreadable", f"invalid asset path: {relative!r}"
            )
        rel = pathlib.Path(relative)
        root = self._root.resolve()
        base = (root / subdir).resolve() if subdir else root
        candidate = (base / rel).resolve()
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not candidate.is_relative_to(base)
        ):
            raise dataview.DataAccessError(
                ref,
                "unreadable",
                f"asset path escapes episode root: {relative}",
            )
        return candidate

    def _validate_stem(self, value: str, ref: dataview.DataRef) -> str:
        """Validates a single filename stem used to locate an MBDF asset."""
        if (
            not isinstance(value, str)
            or not value
            or value in (".", "..")
            or "/" in value
            or "\\" in value
            or "\x00" in value
            or pathlib.Path(value).name != value
        ):
            raise dataview.DataAccessError(
                ref, "unreadable", f"invalid asset identifier: {value!r}"
            )
        return value

    def load_json(self, name: str) -> Any:
        """Reads a JSON file.

        Args:
            name: Path relative to the episode directory.

        Returns:
            The parsed content.

        Raises:
            dataview.DataAccessError: If the file is absent or escapes root.
        """
        ref = dataview.DataRef("annotations", name)
        path = self._resolve_within_root(name, ref)
        if not path.is_file():
            raise dataview.DataAccessError(
                ref,
                "missing",
                f"missing JSON file: {path}",
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_tensor_container(self, name: str) -> Any:
        """Shares unchanged state and camera mappings within this view."""
        if name not in ("state.pt", "camera.pt"):
            return self.load_pt(name)
        path = self._root / name
        identity = _file_identity(path)
        if identity is None:
            return self.load_pt(name)
        cached = self._tensor_containers.get(name)
        if cached is not None and cached[0] == identity:
            return cached[1]
        self._tensor_containers.pop(name, None)
        value = self.load_pt(name)
        if isinstance(value, dict) and _file_identity(path) == identity:
            self._tensor_containers[name] = (identity, value)
        return value

    def load_pt(self, name: str) -> Any:
        """Reads a ``.pt`` file without caching or copying.

        Args:
            name: Path relative to the episode directory.

        Returns:
            The object stored in the file.

        Raises:
            dataview.DataAccessError: If the file is absent or escapes root.
        """
        ref = dataview.DataRef("signal", name)
        path = self._resolve_within_root(name, ref)
        if not path.is_file():
            raise dataview.DataAccessError(
                ref,
                "missing",
                f"missing .pt file: {path}",
            )
        return deps.torch.load(path, weights_only=True)

    def load_timestamps(self, timeline_id: str) -> Any:
        """Reads ``timestamps/<timeline_id>.json``.

        Raises:
            dataview.DataAccessError: If the timeline is absent or invalid.
        """
        ref = dataview.DataRef("timeline", timeline_id)
        self._validate_stem(timeline_id, ref)
        path = self._resolve_within_root(
            f"{timeline_id}.json", ref, subdir="timestamps"
        )
        if not path.is_file():
            if timeline_id not in self._derived_times:
                source = self.derived_timeline_source(timeline_id)
                if source is not None:
                    if timeline_id == "state":
                        frames = self.frame_count(
                            self._native["state_reference"]
                        )
                        fps = self._native["state_fps"]
                        stamps = [
                            round(i * 1_000_000_000 / fps)
                            for i in range(frames)
                        ]
                        clock = "derived_from_fps"
                    else:
                        identity = _file_identity(source)
                        stamps = native_layout.presentation_times(
                            source, timeline_id
                        )
                        if (
                            identity is not None
                            and _file_identity(source) == identity
                        ):
                            self._decoded_video_counts[identity] = len(stamps)
                        clock = "video_presentation"
                    self._derived_times[timeline_id] = {
                        "timeline_id": timeline_id,
                        "clock_id": clock,
                        "unit": "ns",
                        "timestamp_ns": stamps,
                        "is_sensor_timestamp": False,
                        "origin_note": f"{clock} from {source.name}",
                    }
            if timeline_id in self._derived_times:
                return copy.deepcopy(self._derived_times[timeline_id])
            raise dataview.DataAccessError(
                dataview.DataRef("timeline", timeline_id),
                "missing",
                f"missing timeline {timeline_id} (episode={self.episode_id})",
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def cached_video_frame_count(self, path: pathlib.Path) -> int | None:
        """Returns a count from a complete PTS decode of this unchanged file."""
        identity = _file_identity(path)
        return self._decoded_video_counts.get(identity) if identity else None

    def derived_timeline_source(self, timeline_id: str) -> pathlib.Path | None:
        """Returns the backing asset for a profile-declared frame axis."""
        if timeline_id == "state" and self._native.get("state_reference"):
            return self._root / "state.pt"
        if self._native.get("video_pts") and timeline_id.startswith("video_"):
            camera = timeline_id.removeprefix("video_")
            if camera in {
                pathlib.Path(path).stem for path in self.list_videos()
            }:
                return self._data_access._video_path(
                    dataview.DataRef("video", camera)
                )
        return None

    def load_mapping(self, mapping_id: str) -> Any:
        """Reads ``mappings/<mapping_id>.json``.

        Raises:
            dataview.DataAccessError: If the mapping is absent or invalid.
        """
        ref = dataview.DataRef("mapping", mapping_id)
        self._validate_stem(mapping_id, ref)
        path = self._resolve_within_root(
            f"{mapping_id}.json", ref, subdir="mappings"
        )
        if not path.is_file():
            raise dataview.DataAccessError(
                ref,
                "missing",
                f"missing mapping {mapping_id}",
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def _video_path(self, camera: str) -> pathlib.Path:
        """Finds the video file of a camera.

        The camera name is matched exactly, never as a substring, so ``left``
        does not match ``head_left.mp4``. The candidates are tried in this
        order:

        1.  The path declared in ``meta.json`` under
            ``quality_context.cameras.<camera>.video_path``.
        2.  ``raw_video/<camera>.mp4``, the original-resolution video.
        3.  ``<camera>.mp4`` in the episode directory.
        4.  Any other file named exactly ``<camera>.mp4``, taking the first
            one when sorted by directory depth and then by path, which puts
            directories of bitrate or size variants last.

        Args:
            camera: Camera name.

        Returns:
            The path of the video file.

        Raises:
            dataview.DataAccessError: If no candidate exists.
        """
        ref = dataview.DataRef("video", camera)
        declared = (
            ((self.meta.get("quality_context") or {}).get("cameras") or {}).get(
                camera
            )
            or {}
        ).get("video_path")
        if isinstance(declared, str) and declared:
            declared_path = self._resolve_within_root(declared, ref)
            if declared_path.is_file():
                return declared_path
        self._validate_stem(camera, ref)
        for relative in (f"raw_video/{camera}.mp4", f"{camera}.mp4"):
            candidate = self._resolve_within_root(relative, ref)
            if candidate.is_file():
                return candidate
        exact = sorted(
            (
                relative
                for relative in self.list_videos()
                if pathlib.Path(relative).stem == camera
            ),
            key=lambda relative: (len(pathlib.Path(relative).parts), relative),
        )
        if exact:
            return self._resolve_within_root(exact[0], ref)
        raise dataview.DataAccessError(
            ref,
            "missing",
            f"video for camera {camera} not found "
            f"(needs {camera}.mp4; episode={self.episode_id})",
        )

    def open_video(
        self, camera: str, max_frames: int | None = None
    ) -> VideoFrameIterator:
        """Opens the video of a camera for frame-by-frame decoding.

        Args:
            camera: Camera name.
            max_frames: Upper bound on the number of frames produced; None
                decodes the whole video.

        Returns:
            An iterator over read-only RGB frames.

        Raises:
            dataview.DataAccessError: If the camera has no video.
            status.DependencyMissingError: If PyAV cannot be imported.
        """
        return VideoFrameIterator(
            self._video_path(camera), max_frames=max_frames
        )

    def video_info(self, camera: str) -> dict[str, Any]:
        """Reads the container metadata of a video without decoding it.

        The frame count comes from the stream header. Some containers do not
        record it; the packets are then counted instead.

        Args:
            camera: Camera name.

        Returns:
            A dictionary with ``width``, ``height``, ``n_frames``, ``fps``
            (None when the container declares no rate) and ``path``.

        Raises:
            dataview.DataAccessError: If the camera has no video.
            status.DependencyMissingError: If PyAV cannot be imported.
        """
        path = self._video_path(camera)
        try:
            import av
        except ImportError as exc:
            raise status.DependencyMissingError(
                "video metadata requires PyAV (pip install ss-audition)"
            ) from exc
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            n_frames = int(stream.frames or 0)
            if n_frames == 0:
                n_frames = sum(
                    1 for packet in container.demux(stream) if packet.size
                )
            rate = stream.average_rate or stream.guessed_rate
            return {
                "width": int(stream.codec_context.width),
                "height": int(stream.codec_context.height),
                "n_frames": n_frames,
                "fps": float(rate) if rate else None,
                "path": str(path),
            }


def _file_identity(path: pathlib.Path) -> tuple[int, ...] | None:
    """Identifies a file snapshot, or None when it cannot be inspected."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _true_runs(mask: deps.torch.Tensor) -> list[list[int]]:
    """Returns the closed index intervals in which a boolean mask is true."""
    length = int(mask.shape[0])
    runs: list[list[int]] = []
    start = None
    for index in range(length):
        if bool(mask[index]) and start is None:
            start = index
        elif not bool(mask[index]) and start is not None:
            runs.append([start, index - 1])
            start = None
    if start is not None:
        runs.append([start, length - 1])
    return runs
