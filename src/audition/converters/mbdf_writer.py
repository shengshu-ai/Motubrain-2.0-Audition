# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Builder for MBDF episode directories.

Every converter produces the same on-disk episode layout, called MBDF, which
the post-conversion operators read through `audition.formats.mbdf`:

    meta.json                 episode metadata, written last as the commit mark
    state.pt                  dict of numeric signals, one tensor per signal
    camera.pt                 per-camera intrinsic and extrinsic tensors
    timestamps/<id>.json      one timeline per sampling axis, in nanoseconds
    mappings/<id>.json        index mappings between two timelines
    <camera>.mp4              one video per camera
    instructions.json         instruction segments, when the source has them
    quality_manifest.json     provenance, units and conversion warnings

Signals keep their native sampling. Each signal names the timeline it is
sampled on; nothing is resampled or interpolated during conversion.

`MbdfEpisodeBuilder` collects these parts and writes them in one call, so
converters for different source formats share the file conventions.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import numpy as np

from audition import deps
from audition import protocols
from audition import status
from audition.formats import mapping as mapping_lib
from audition.formats import signal_kinds

SCHEMA_VERSION = "0.0.1"

_UNDECLARED_UNIT_NOTE = "unit undeclared (not provided by source)"


def _validate_file_stem(label: str, name: str) -> str:
    """Validates that an identifier is safe as a single file stem."""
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
            f"unsafe {label} name: {name!r}",
            observed={label: name},
        )
    return name


@dataclasses.dataclass
class BuildResult:
    """Summary of a written episode.

    Attributes:
        frame_count: Length of the primary timeline.
        timelines: Timeline id mapped to its number of samples.
        mappings: Ids of the written timeline mappings.
        signals: Names of the written signals.
        cameras: Names of the cameras that have calibration.
        videos: Camera name mapped to the relative video path.
        warnings: Conversion warnings, in the order they were recorded.
        findings: Structured validation findings recorded during conversion.
    """

    frame_count: int
    timelines: dict[str, int]
    mappings: list[str]
    signals: list[str]
    cameras: list[str]
    videos: dict[str, str]
    warnings: list[str]
    findings: list[dict[str, Any]]


class MbdfEpisodeBuilder:
    """Accumulates the parts of one episode and writes them as MBDF.

    Typical use:

        builder = MbdfEpisodeBuilder(output_dir, episode_id, source={...})
        builder.add_timeline("state", stamps, clock_id="mcap_log_time")
        builder.add_signal("arm/joint_position", values, timeline_id="state")
        result = builder.build()

    Video files are written by the caller to `video_path(camera)` and then
    registered with `add_video`.

    Attributes:
        output_dir: Directory the episode is written to.
        episode_id: Identifier recorded in `meta.json`.
    """

    def __init__(
        self,
        output_dir: pathlib.Path | str,
        episode_id: str,
        source: dict[str, Any],
    ):
        """Initializes an empty builder.

        Args:
            output_dir: Target directory; created if it does not exist.
            episode_id: Episode identifier.
            source: Provenance recorded in the quality manifest, for example
                the source format, URI and converter version.
        """
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = episode_id
        self._source = dict(source)
        self._signals: dict[str, deps.torch.Tensor] = {}
        self._specs: dict[str, dict[str, Any]] = {}
        self._timelines: dict[str, list[int]] = {}
        self._timeline_meta: dict[str, dict[str, Any]] = {}
        self._cameras: dict[str, dict[str, deps.torch.Tensor]] = {}
        self._calibration: dict[str, dict[str, Any]] = {}
        self._camera_context: dict[str, dict[str, Any]] = {}
        self._videos: dict[str, str] = {}
        self._video_encoding: dict[str, dict[str, Any]] = {}
        self._video_declarations: dict[str, dict[str, Any]] = {}
        self._mapping_requests: list[tuple[str, str, int]] = []
        self._json_files: dict[str, Any] = {}
        self._instruction = ""
        self._primary_timeline: str | None = None
        self._extra_meta: dict[str, Any] = {}
        self._extra_manifest: dict[str, Any] = {}
        self._warnings: list[str] = []
        self._findings: list[dict[str, Any]] = []

    @property
    def signal_names(self) -> list[str]:
        """Names of the signals added so far."""
        return sorted(self._signals)

    @property
    def timeline_ids(self) -> list[str]:
        """Ids of the timelines added so far."""
        return sorted(self._timelines)

    def timeline(self, timeline_id: str) -> list[int]:
        """Returns the timestamps of a previously added timeline."""
        return self._timelines[timeline_id]

    def signal_kind(self, name: str) -> str:
        """Returns the semantic kind of a previously added signal."""
        return self._specs[name]["kind"]

    def signal_timeline(self, name: str) -> str:
        """Returns the timeline id of a previously added signal."""
        return self._specs[name]["timeline_id"]

    def override_kinds(self, kinds: dict[str, str]) -> None:
        """Replaces the semantic kind of the named signals."""
        for name, kind in kinds.items():
            self._specs[name]["kind"] = kind
            if kind == signal_kinds.ACTION:
                self._specs[name]["role"] = "action"

    def warn(self, message: str) -> None:
        """Records a conversion warning."""
        self._warnings.append(message)

    def add_finding(self, finding: dict[str, Any]) -> None:
        """Records a structured validation finding."""
        self._findings.append(dict(finding))

    def set_instruction(self, text: str) -> None:
        """Sets the episode-level task instruction."""
        self._instruction = text

    def set_primary_timeline(self, timeline_id: str) -> None:
        """Marks the timeline that defines the episode frame count."""
        self._primary_timeline = timeline_id

    def update_meta(self, **fields: Any) -> None:
        """Adds extra top-level fields to `meta.json`."""
        self._extra_meta.update(fields)

    def update_manifest(self, **fields: Any) -> None:
        """Adds extra top-level fields to `quality_manifest.json`."""
        self._extra_manifest.update(fields)

    def add_timeline(
        self,
        timeline_id: str,
        timestamps_ns: list[int] | np.ndarray,
        *,
        clock_id: str,
        is_sensor_timestamp: bool = False,
        origin_note: str = "",
    ) -> None:
        """Adds a sampling axis.

        Args:
            timeline_id: Identifier, also used as the file stem.
            timestamps_ns: One timestamp per sample, in nanoseconds.
            clock_id: Name of the clock the timestamps were read from.
            is_sensor_timestamp: Whether the stamps were taken by the sensor
                rather than by a recorder or derived from a nominal rate.
            origin_note: Free-text provenance of the timestamps.
        """
        _validate_file_stem("timeline_id", timeline_id)
        self._timelines[timeline_id] = [int(t) for t in timestamps_ns]
        self._timeline_meta[timeline_id] = {
            "clock_id": clock_id,
            "is_sensor_timestamp": bool(is_sensor_timestamp),
            "origin_note": origin_note,
        }

    def add_signal(
        self,
        name: str,
        values: np.ndarray,
        *,
        timeline_id: str,
        kind: str = signal_kinds.OTHER,
        role: str = "state",
        unit: str | None = None,
        unit_source: str | None = None,
        coordinate_frame: str | None = None,
        source: str | None = None,
        names: list[str] | None = None,
        note: str | None = None,
    ) -> None:
        """Adds a numeric signal sampled on a timeline.

        Args:
            name: Signal name, unique within the episode.
            values: Array whose first axis is the sample index. A
                one-dimensional array is stored as a single column.
            timeline_id: Timeline the first axis is sampled on.
            kind: Semantic kind, one of `audition.formats.signal_kinds`.
            role: `state`, `action` or `derived`.
            unit: Unit string when the source declares one.
            unit_source: Where the unit declaration comes from.
            coordinate_frame: Coordinate frame when the source declares
                one.
            source: Source field the values were read from.
            names: Per-column names when the source declares them.
            note: Additional remark recorded with the signal.
        """
        array = np.asarray(values)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.dtype.kind in "fc":
            array = array.astype(np.float64, copy=False)
        self._signals[name] = deps.torch.from_numpy(np.array(array, order="C"))
        spec: dict[str, Any] = {
            "timeline_id": timeline_id,
            # `frame` is the established MBDF name of the frame axis a
            # signal is sampled on; operators read the timeline from it.
            "frame": timeline_id,
            "coordinate_frame": coordinate_frame,
            "kind": kind,
            "role": role,
            "source": source,
            "unit": unit,
        }
        if unit is not None:
            spec["unit_source"] = unit_source
        else:
            spec["note"] = _UNDECLARED_UNIT_NOTE
        if names:
            spec["names"] = list(names)
        if note:
            spec["note"] = f"{spec['note']};{note}" if "note" in spec else note
        self._specs[name] = spec

    def add_validity(self, signal: str, valid: np.ndarray) -> None:
        """Adds per-sample validity flags for a signal (1 means valid)."""
        flags = np.asarray(valid).astype(np.uint8).reshape(-1)
        self._signals[f"{signal}__valid__"] = deps.torch.as_tensor(flags)

    def add_camera(
        self,
        name: str,
        *,
        intrinsic: np.ndarray | None = None,
        extrinsic: np.ndarray | None = None,
        calibration: dict[str, Any] | None = None,
        extrinsic_context: dict[str, Any] | None = None,
    ) -> None:
        """Adds calibration for a camera.

        Args:
            name: Camera name; the video is expected at `<name>.mp4`.
            intrinsic: 3x3 projection matrix.
            extrinsic: 4x4 matrix or a stack of them with shape [T, 4, 4].
            calibration: Extra declarations such as the distortion model and
                coefficients, recorded in the quality manifest.
            extrinsic_context: Declares what the extrinsic maps between, for
                example `{"maps_from": ..., "maps_to": ...}`.
        """
        entry: dict[str, deps.torch.Tensor] = {}
        if intrinsic is not None:
            entry["intrinsic"] = deps.torch.as_tensor(
                np.asarray(intrinsic, dtype=np.float64)
            )
        if extrinsic is not None:
            entry["extrinsic"] = deps.torch.as_tensor(
                np.asarray(extrinsic, dtype=np.float64)
            )
        if entry:
            self._cameras[name] = entry
        if calibration:
            self._calibration[name] = dict(calibration)
        if extrinsic_context:
            self._camera_context.setdefault(name, {})["extrinsic"] = dict(
                extrinsic_context
            )

    def _resolve_output_path(
        self, relative: pathlib.Path | str, label: str
    ) -> pathlib.Path:
        """Resolves a write target and verifies it stays inside `output_dir`."""
        rel_str = str(relative)
        if not rel_str or not rel_str.strip() or "\x00" in rel_str:
            raise status.DataDefectError(
                f"invalid {label} output path: {relative!r}",
                observed={label: rel_str},
            )
        rel_path = pathlib.Path(relative)
        root = self.output_dir.resolve()
        candidate = self.output_dir / rel_path
        if (
            rel_path.is_absolute()
            or ".." in rel_path.parts
            or not candidate.resolve().is_relative_to(root)
        ):
            raise status.DataDefectError(
                f"{label} output path escapes episode directory: {relative!r}",
                observed={label: rel_str},
            )
        return candidate

    def video_path(self, camera: str) -> pathlib.Path:
        """Returns the path a converter should write a camera video to."""
        _validate_file_stem("camera", camera)
        return self._resolve_output_path(f"{camera}.mp4", "video")

    def add_video(
        self,
        camera: str,
        *,
        encoding: dict[str, Any] | None = None,
        declared: dict[str, Any] | None = None,
    ) -> None:
        """Registers the video already written to `video_path(camera)`.

        Args:
            camera: Camera name.
            encoding: Encoding facts such as codec, size and frame count,
                recorded in the quality manifest.
            declared: Video parameters the source dataset declares
                (`codec`, `pix_fmt`, `fps`, `width`, `height`). They are
                recorded so that checks can compare them with the stream.
        """
        _validate_file_stem("camera", camera)
        self._videos[camera] = f"{camera}.mp4"
        if encoding:
            self._video_encoding[camera] = dict(encoding)
        if declared:
            self._video_declarations[camera] = {
                key: value for key, value in declared.items() if value
            }

    def add_mapping(
        self, source_axis: str, target_axis: str, tolerance_ns: int
    ) -> None:
        """Requests a nearest-sample mapping between two timelines.

        The mapping is computed when the episode is built. Requests that name
        a missing timeline are skipped.

        Args:
            source_axis: Timeline whose samples are mapped.
            target_axis: Timeline the samples are mapped onto.
            tolerance_ns: Largest accepted time difference.
        """
        _validate_file_stem("source_axis", source_axis)
        _validate_file_stem("target_axis", target_axis)
        self._mapping_requests.append(
            (source_axis, target_axis, int(tolerance_ns))
        )

    def add_json(self, relative_path: str, payload: Any) -> None:
        """Adds a JSON file, for example `instructions.json`."""
        self._resolve_output_path(relative_path, "json")
        self._json_files[relative_path] = payload

    def build(self) -> BuildResult:
        """Writes every collected part and returns a summary.

        `meta.json` is written last so that an interrupted conversion never
        leaves a directory that looks complete.

        Returns:
            Summary of what was written.
        """
        out = self.output_dir
        if self._signals:
            deps.torch.save(self._signals, out / "state.pt")
        if self._cameras:
            deps.torch.save(self._cameras, out / "camera.pt")
        for timeline_id, stamps in self._timelines.items():
            payload = dataclasses.asdict(
                protocols.TimelinePayload(
                    timeline_id=timeline_id,
                    clock_id=self._timeline_meta[timeline_id]["clock_id"],
                    unit="ns",
                    timestamp_ns=stamps,
                    source_index=list(range(len(stamps))),
                    is_sensor_timestamp=self._timeline_meta[timeline_id][
                        "is_sensor_timestamp"
                    ],
                )
            )
            _write_json(
                self._resolve_output_path(
                    pathlib.Path("timestamps") / f"{timeline_id}.json",
                    "timeline",
                ),
                payload,
            )
        mapping_ids = self._write_mappings()
        for relative_path, payload in self._json_files.items():
            _write_json(
                self._resolve_output_path(relative_path, "json"), payload
            )

        signals = sorted(
            name for name in self._signals if not name.endswith("__valid__")
        )
        primary = self._resolve_primary_timeline()
        frame_count = len(self._timelines[primary]) if primary else 0
        _write_json(
            out / "quality_manifest.json",
            {
                "manifest_version": "1",
                "episode_id": self.episode_id,
                "source": self._source,
                "mbdf_schema_version": SCHEMA_VERSION,
                "assets_integrity_ref": "MANIFEST.json",
                "signal_specs": self._specs,
                "timelines": {
                    timeline_id: {
                        **meta,
                        "length": len(self._timelines[timeline_id]),
                    }
                    for timeline_id, meta in self._timeline_meta.items()
                },
                "mappings": mapping_ids,
                "camera_calibration": self._calibration,
                "video_encoding": self._video_encoding,
                "videos": self._video_declarations,
                "validation_findings": self._findings,
                "warnings": self._warnings,
                **self._extra_manifest,
            },
        )
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "instruction": self._instruction,
            "signals": signals,
            "cameras": sorted(self._cameras),
            "videos": dict(sorted(self._videos.items())),
            "frame_count": frame_count,
            "primary_timeline": primary,
            "signal_specs": self._specs,
            "timelines": sorted(self._timelines),
            **self._extra_meta,
        }
        if self._camera_context:
            meta["quality_context"] = {"cameras": self._camera_context}
        _write_json(out / "meta.json", meta, indent=1)
        return BuildResult(
            frame_count=frame_count,
            timelines={k: len(v) for k, v in self._timelines.items()},
            mappings=mapping_ids,
            signals=signals,
            cameras=sorted(self._cameras),
            videos=dict(self._videos),
            warnings=list(self._warnings),
            findings=list(self._findings),
        )

    def _write_mappings(self) -> list[str]:
        """Computes and writes the requested timeline mappings."""
        written = []
        for source_axis, target_axis, tolerance_ns in self._mapping_requests:
            if (
                source_axis not in self._timelines
                or target_axis not in self._timelines
            ):
                continue
            mapping_id = f"{source_axis}_to_{target_axis}"
            mapping = mapping_lib.nearest_index_mapping(
                mapping_id,
                source_axis,
                target_axis,
                self._timelines[source_axis],
                self._timelines[target_axis],
                tol_ns=tolerance_ns,
            )
            _write_json(
                self._resolve_output_path(
                    pathlib.Path("mappings") / f"{mapping_id}.json",
                    "mapping",
                ),
                dataclasses.asdict(mapping),
            )
            written.append(mapping_id)
        return written

    def _resolve_primary_timeline(self) -> str | None:
        """Picks the timeline that defines the episode frame count."""
        if self._primary_timeline in self._timelines:
            return self._primary_timeline
        if "state" in self._timelines:
            return "state"
        for spec in self._specs.values():
            if spec["timeline_id"] in self._timelines:
                return spec["timeline_id"]
        return next(iter(sorted(self._timelines)), None)


def _write_json(
    path: pathlib.Path, payload: Any, indent: int | None = None
) -> None:
    """Writes UTF-8 JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent),
        encoding="utf-8",
    )
