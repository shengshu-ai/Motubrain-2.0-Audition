# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""MBDF implementation of the logical data interface.

`MbdfDataAccess` resolves `dataview.DataRef` objects to the files of one MBDF
episode. Knowledge of where each data kind is stored stays in this module, so
that callers only deal with logical names.

Storage of each data kind:

*   ``signal`` and ``validity``: keys of ``state.pt``. Nested dictionaries
    and lists are addressed with the reference path. Validity data are the
    entries whose name ends in ``__valid__`` or ``_mask``; the validity
    companions of signal ``X`` are ``X__valid__`` and ``X_mask``.
*   ``camera``: keys of ``camera.pt``.
*   ``video``: ``*.mp4`` files, located by camera name.
*   ``timeline`` and ``mapping``: ``timestamps/<name>.json`` and
    ``mappings/<name>.json``.
*   ``annotations`` and ``metadata``: JSON files in the episode directory.
"""

from __future__ import annotations

from collections.abc import Iterator
import copy
import json
import numbers
import pathlib
from typing import TYPE_CHECKING, Any

from audition import dataview
from audition import deps
from audition import status

if TYPE_CHECKING:
    # `view` imports this module, so the import cannot happen at run time.
    from audition.formats.mbdf import view as view_lib

# Default files of the logical annotation and metadata roles.
_JSON_BINDINGS = {
    "annotations": {
        "instructions": "instructions.json",
        "events": "annotations.json",
    },
    "metadata": {"episode": "meta.json", "quality": "quality_manifest.json"},
}
_NUMERIC_KINDS = ("signal", "validity")
_VALIDITY_SUFFIXES = ("__valid__", "_mask")
_INDEXED_TIMELINE_KEYS = ("timestamp_ns", "source_index")

_LeafPath = tuple[str | int, ...]


def _copy(value: Any) -> Any:
    """Returns an independent copy of a tensor or of a plain value."""
    return (
        value.detach().clone()
        if deps.is_tensor(value)
        else copy.deepcopy(value)
    )


def _is_numeric(value: Any) -> bool:
    """Returns whether a value is a tensor or a number."""
    return deps.is_tensor(value) or isinstance(value, numbers.Number)


def _leaves(value: Any, path: _LeafPath = ()) -> Iterator[_LeafPath]:
    """Yields the path of every numeric leaf below a value.

    Args:
        value: Tensor, number, or nested dictionaries and lists of them.
        path: Path of `value` itself, used as the prefix of the results.

    Yields:
        One path per numeric leaf. Values that are neither numeric nor
        containers are skipped.

    Raises:
        TypeError: If a dictionary has a key that is not a string.
    """
    if _is_numeric(value):
        yield path
    elif isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "Numeric object dictionaries require string keys"
                )
            yield from _leaves(child, (*path, key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _leaves(child, (*path, index))


def _is_validity(name: str) -> bool:
    """Returns whether a name denotes validity data."""
    return name.endswith(_VALIDITY_SUFFIXES)


def _check_range(chunk_size: int, start: int, stop: int | None) -> None:
    """Validates the arguments of a chunked read.

    Raises:
        ValueError: If an argument is not an integer in its valid range.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(start) is not int or start < 0:
        raise ValueError("start must be a nonnegative integer")
    if stop is not None and (type(stop) is not int or stop < start):
        raise ValueError("stop must be an integer >= start, or None")


def _timeline_length(ref: dataview.DataRef, value: Any) -> int:
    """Returns the number of entries of a timeline that can be chunked.

    Raises:
        dataview.DataAccessError: If the timeline has no ``timestamp_ns``
            list or its ``source_index`` has a different length.
    """
    if not isinstance(value, dict) or not isinstance(
        value.get("timestamp_ns"), list
    ):
        raise dataview.DataAccessError(
            ref,
            "unreadable",
            "Timeline needs timestamp_ns for chunking",
        )
    length = len(value["timestamp_ns"])
    if "source_index" in value and (
        not isinstance(value["source_index"], list)
        or len(value["source_index"]) != length
    ):
        raise dataview.DataAccessError(
            ref, "unreadable", "Timeline index/timestamp lengths differ"
        )
    return length


class MbdfDataAccess(dataview.DataView):
    """Logical data access to one MBDF episode.

    Values are returned as independent copies. Access failures are reported
    as `dataview.DataAccessError` with an availability that says whether the
    object is missing, unbound, unsupported or unreadable; none of them is a
    quality verdict.

    Attributes:
        view: Episode view whose files and caches are read.
        bindings: Per data kind, a mapping from logical name to storage
            target. The target is a key of ``state.pt`` or ``camera.pt``, a
            timeline or mapping name, or a file path relative to the episode
            directory, depending on the kind.
    """

    def __init__(
        self,
        view: view_lib.MbdfView,
        bindings: dict[str, dict[str, str]] | None = None,
    ):
        self.view = view
        self.bindings = copy.deepcopy(bindings or {})
        for kind, entries in self.bindings.items():
            if kind not in dataview.DATA_KINDS or not isinstance(entries, dict):
                raise ValueError(f"Invalid data binding kind: {kind}")
            if any(
                not isinstance(name, str)
                or not name
                or not isinstance(target, str)
                or not target
                for name, target in entries.items()
            ):
                raise ValueError(
                    "Bindings must map nonempty logical names to nonempty"
                    " targets"
                )

    def data_capabilities(self) -> frozenset[str]:
        """Returns the readable data kinds, which are all of them."""
        return dataview.DATA_KINDS

    def _bound_name(self, ref: dataview.DataRef) -> str:
        """Returns the storage target bound to a logical name."""
        return self.bindings.get(ref.kind, {}).get(ref.name, ref.name)

    def _file(self, ref: dataview.DataRef, relative: str) -> pathlib.Path:
        """Resolves a file inside the episode directory.

        Args:
            ref: Object the file is read for, used in error reports.
            relative: Path relative to the episode directory.

        Returns:
            The resolved path of the existing file.

        Raises:
            dataview.DataAccessError: With ``unreadable`` availability if the
                path leaves the episode directory, or ``missing`` if the file
                does not exist.
        """
        root = self.view._root.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise dataview.DataAccessError(
                ref, "unreadable", "Binding escapes episode root"
            )
        if not path.is_file():
            raise dataview.DataAccessError(
                ref, "missing", f"Bound asset is absent: {relative}"
            )
        return path

    def _video_path(self, ref: dataview.DataRef) -> pathlib.Path:
        """Finds the video file of a logical video name.

        An explicit binding wins, then the path declared in ``meta.json``.
        Otherwise the conventional locations and every file whose stem equals
        the name are candidates, and exactly one of them must exist.

        Raises:
            dataview.DataAccessError: With ``missing`` availability if no
                video exists, or ``unbound`` if several candidates exist.
        """
        explicit = self.bindings.get("video", {}).get(ref.name)
        if explicit is not None:
            return self._file(ref, explicit)
        context = (self.view.meta.get("quality_context") or {}).get(
            "cameras"
        ) or {}
        declared = (context.get(ref.name) or {}).get("video_path")
        if declared:
            # A broken declaration is evidence of a defect, not permission to
            # pick another video.
            return self._file(ref, declared)
        candidates = [f"raw_video/{ref.name}.mp4", f"{ref.name}.mp4"]
        candidates += sorted(
            (
                relative
                for relative in self.view.list_videos()
                if pathlib.Path(relative).stem == ref.name
            ),
            key=lambda relative: (len(pathlib.Path(relative).parts), relative),
        )
        matches = set()
        for relative in candidates:
            try:
                matches.add(self._file(ref, relative))
            except dataview.DataAccessError as exc:
                if exc.availability != "missing":
                    raise
        if len(matches) > 1:
            raise dataview.DataAccessError(
                ref, "unbound", f"Ambiguous video name; bind a path: {ref.name}"
            )
        if matches:
            return matches.pop()
        raise dataview.DataAccessError(
            ref, "missing", f"No video bound to {ref.name}"
        )

    def _check_aliases(self, kind: str, source: dict[str, Any]) -> None:
        """Rejects bindings whose alias hides an existing object.

        Raises:
            dataview.DataAccessError: With ``unbound`` availability if an
                alias equals the name of a stored object other than its
                target.
        """
        for alias, target in self.bindings.get(kind, {}).items():
            if alias in source and alias != target:
                raise dataview.DataAccessError(
                    dataview.DataRef(kind, alias),
                    "unbound",
                    "Alias shadows an existing object; use a distinct logical"
                    " name",
                )

    def _lookup(self, ref: dataview.DataRef) -> tuple[Any, pathlib.Path]:
        """Returns the stored value of an object and the file it comes from.

        The value is the cached object, not a copy. For videos the value is
        the path of the video file.
        """
        name = self._bound_name(ref)
        if ref.kind in _NUMERIC_KINDS:
            return self._lookup_numeric(ref, name)
        if ref.path:
            raise dataview.DataAccessError(
                ref, "unsupported", "Nested paths are for numeric objects only"
            )
        if ref.kind == "camera":
            source = self._file(ref, "camera.pt")
            self._check_aliases(ref.kind, self.view._load_camera_file())
            if name not in self.view._load_camera_file():
                raise dataview.DataAccessError(
                    ref, "missing", f"Camera absent: {name}"
                )
            return self.view.load_camera(name), source
        if ref.kind == "video":
            source = self._video_path(ref)
            return source, source
        try:
            source = self._json_path(ref, name)
        except dataview.DataAccessError as exc:
            if ref.kind != "timeline" or exc.availability != "missing":
                raise
            derived = self.view.derived_timeline_source(name)
            if derived is None:
                raise
            source = self._file(ref, str(derived.resolve()))
            return self.view.load_timestamps(name), source
        value = json.loads(source.read_text(encoding="utf-8"))
        if (
            ref.kind == "metadata"
            and ref.name == "episode"
            and isinstance(value, dict)
        ):
            # Reports identify the frame axis of the episode by these fields,
            # so the adapter supplies them with the metadata.
            value["data_frame_axis"] = {
                "asset_id": "state.pt",
                "timeline_id": "state",
                "domain": "state_frame",
            }
        return value, source

    def _lookup_numeric(
        self, ref: dataview.DataRef, name: str
    ) -> tuple[Any, pathlib.Path]:
        """Returns a signal or validity value from ``state.pt``."""
        source = self._file(ref, "state.pt")
        value = self.view._load_state()
        self._check_aliases(ref.kind, value)
        for part in (name, *ref.path):
            try:
                value = value[part]
            except (KeyError, IndexError) as exc:
                raise dataview.DataAccessError(
                    ref, "missing", f"Numeric object absent: {ref}"
                ) from exc
        return value, source

    def _json_path(self, ref: dataview.DataRef, name: str) -> pathlib.Path:
        """Returns the JSON file of a timeline, mapping or logical role.

        Raises:
            dataview.DataAccessError: With ``unbound`` availability if an
                annotation or metadata role has neither a binding nor a
                default file, or ``missing`` if the file does not exist.
        """
        if ref.kind in ("timeline", "mapping"):
            directory = "timestamps" if ref.kind == "timeline" else "mappings"
            return self._file(ref, f"{directory}/{name}.json")
        relative = self.bindings.get(ref.kind, {}).get(
            ref.name, _JSON_BINDINGS.get(ref.kind, {}).get(ref.name)
        )
        if relative is None:
            raise dataview.DataAccessError(
                ref, "unbound", f"No binding for logical role: {ref.name}"
            )
        return self._file(ref, relative)

    def _get(self, ref: dataview.DataRef) -> tuple[Any, pathlib.Path]:
        """Looks an object up and reports any failure as an access error."""
        try:
            return self._lookup(ref)
        except dataview.DataAccessError:
            raise
        except Exception as exc:
            raise dataview.DataAccessError(
                ref, "unreadable", f"Cannot read {ref}: {exc}"
            ) from exc

    def _validity_companions(
        self, ref: dataview.DataRef, name: str
    ) -> tuple[dataview.DataRef, ...]:
        """Returns the validity objects stored next to a signal.

        The companions of a signal leaf ``X`` are the entries ``X__valid__``
        and ``X_mask`` of the dictionary that contains the leaf.
        """
        parent = self.view._load_state()
        parts = (name, *ref.path)
        for part in parts[:-1]:
            parent = parent[part]
        leaf = parts[-1]
        if not isinstance(leaf, str) or not isinstance(parent, dict):
            return ()
        candidates = [leaf + suffix for suffix in _VALIDITY_SUFFIXES]
        return tuple(
            dataview.DataRef("validity", key)
            if not ref.path
            else dataview.DataRef("validity", name, (*ref.path[:-1], key))
            for key in candidates
            if key in parent
        )

    def _descriptor(
        self, ref: dataview.DataRef, value: Any, source: pathlib.Path
    ) -> dataview.DataDescriptor:
        """Builds the descriptor of an object that was found.

        Unit, coordinate frame, role and timeline of a top-level signal come
        from ``signal_specs`` in ``meta.json``. Nested leaves have no declared
        semantics.
        """
        shape = dtype = timeline_id = unit = coordinate_frame = role = None
        validity: tuple[dataview.DataRef, ...] = ()
        if ref.kind in _NUMERIC_KINDS:
            if deps.is_tensor(value):
                shape, dtype = (
                    tuple(value.shape),
                    str(value.dtype).removeprefix("torch."),
                )
            elif isinstance(value, numbers.Number):
                shape, dtype = (), type(value).__name__
            name = self._bound_name(ref)
            spec = self.view.signal_metadata(name) if not ref.path else {}
            timeline_id = spec.get("timeline_id")
            unit, coordinate_frame, role = (
                spec.get("unit"),
                spec.get("frame"),
                spec.get("role"),
            )
            if ref.kind == "validity" or _is_validity(
                str(ref.path[-1] if ref.path else name)
            ):
                role = "validity"
            if ref.kind == "signal":
                validity = self._validity_companions(ref, name)
        elif ref.kind == "timeline":
            timeline_id = ref.name
            if isinstance(value, dict):
                unit = value.get("unit")
        return dataview.DataDescriptor(
            ref,
            "present",
            shape=shape,
            dtype=dtype,
            timeline_id=timeline_id,
            unit=unit,
            coordinate_frame=coordinate_frame,
            role=role,
            validity=validity,
            source=str(source),
        )

    def describe_data(self, ref: dataview.DataRef) -> dataview.DataDescriptor:
        """Describes one logical object without raising.

        Args:
            ref: Object to describe.

        Returns:
            The descriptor of the object. When the object cannot be accessed,
            the descriptor carries the failed availability and the reason.
        """
        try:
            value, source = self._get(ref)
            return self._descriptor(ref, value, source)
        except dataview.DataAccessError as exc:
            return dataview.DataDescriptor(
                ref, exc.availability, reason=str(exc)
            )
        except Exception as exc:  # noqa: BLE001
            # Probing reports every failure as a structured access state.
            return dataview.DataDescriptor(ref, "unreadable", reason=str(exc))

    def read_data(self, ref: dataview.DataRef) -> dataview.DataObject:
        """Reads one logical object.

        Args:
            ref: Object to read.

        Returns:
            The descriptor and an independent copy of the value. For a video
            the value is the container metadata (``width``, ``height``,
            ``declared_frames``, ``fps``), not the frames; use `iter_data` to
            decode frames.

        Raises:
            dataview.DataAccessError: If the object is missing, unbound,
                unsupported or unreadable.
        """
        value, source = self._get(ref)
        try:
            descriptor = self._descriptor(ref, value, source)
            if ref.kind == "video":
                value = self._video_metadata(source)
            return dataview.DataObject(descriptor, _copy(value))
        except dataview.DataAccessError:
            raise
        except Exception as exc:
            raise dataview.DataAccessError(
                ref, "unreadable", f"Cannot read {ref}: {exc}"
            ) from exc

    def _video_metadata(self, path: pathlib.Path) -> dict[str, Any]:
        """Reads the container metadata of a video without decoding it."""
        av = self._av()
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            return {
                "width": stream.codec_context.width,
                "height": stream.codec_context.height,
                "declared_frames": stream.frames,
                "fps": float(rate) if rate else None,
            }

    def list_data(self, kind: str) -> tuple[dataview.DataRef, ...]:
        """Lists every logical object of one kind.

        The result includes bound aliases, every numeric leaf of ``state.pt``
        and signals that ``meta.json`` declares but ``state.pt`` lacks.

        Args:
            kind: Data kind to enumerate.

        Returns:
            The references sorted by name and path, without duplicates.

        Raises:
            dataview.DataAccessError: With ``missing`` availability if the
                file that holds the inventory is absent and nothing is bound
                or declared, or ``unreadable`` if enumeration fails.
        """
        probe = dataview.DataRef(kind, "*")
        try:
            names = list(self.bindings.get(kind, {}))
            refs: list[dataview.DataRef] = []
            if kind in _NUMERIC_KINDS:
                refs = self._numeric_refs(kind, probe, names)
            elif kind == "camera":
                names += self.view.list_cameras()
                if (self.view._root / "camera.pt").is_file():
                    self._file(probe, "camera.pt")
                    self._check_aliases(kind, self.view._load_camera_file())
                    names += list(self.view._load_camera_file())
                elif not names:
                    raise dataview.DataAccessError(
                        probe,
                        "missing",
                        "Camera asset is absent; inventory unknown",
                    )
            elif kind == "video":
                names += self.view.list_cameras()
                names += list(
                    (self.view.meta.get("quality_context") or {}).get("cameras")
                    or {}
                )
                names += [
                    pathlib.Path(relative).stem
                    for relative in self.view.list_videos()
                ]
            elif kind == "timeline":
                names += self.view.list_timelines()
            elif kind == "mapping":
                directory = "mappings"
                names += [
                    path.stem
                    for path in sorted(
                        (self.view._root / directory).glob("*.json")
                    )
                ]
            else:
                names += list(_JSON_BINDINGS[kind])
            refs += [dataview.DataRef(kind, name) for name in names]
            return tuple(
                sorted(set(refs), key=lambda ref: (ref.name, repr(ref.path)))
            )
        except dataview.DataAccessError:
            raise
        except Exception as exc:
            raise dataview.DataAccessError(
                probe, "unreadable", f"Cannot enumerate {kind}: {exc}"
            ) from exc

    def _numeric_refs(
        self, kind: str, probe: dataview.DataRef, names: list[str]
    ) -> list[dataview.DataRef]:
        """Lists the numeric leaves of ``state.pt`` for one kind.

        Discovery covers the whole file; it is not restricted to the signals
        that ``meta.json`` declares or to frame-aligned arrays.

        Args:
            kind: ``"signal"`` or ``"validity"``.
            probe: Reference used in error reports.
            names: Top-level names collected so far, initially the bound
                aliases. The list is updated in place: declared signals
                without stored data are added, and aliases of nested
                containers are removed because their leaves are returned
                instead.

        Returns:
            The references of the numeric leaves, including those reached
            through aliases of nested containers.

        Raises:
            dataview.DataAccessError: With ``missing`` availability if
                ``state.pt`` is absent and nothing is bound or declared.
            TypeError: If ``state.pt`` does not hold a dictionary.
        """
        refs: list[dataview.DataRef] = []
        exists = (self.view._root / "state.pt").is_file()
        declared = self.view.meta.get("signals") or []
        if not exists and not (names or (kind == "signal" and declared)):
            raise dataview.DataAccessError(
                probe,
                "missing",
                "Numeric asset is absent; inventory unknown",
            )
        if exists:
            self._file(probe, "state.pt")
        state = self.view._load_state() if exists else {}
        if not isinstance(state, dict):
            raise TypeError("Numeric asset must contain a dictionary")
        self._check_aliases(kind, state)
        for name, value in state.items():
            for path in _leaves(value):
                if kind == "signal" or _is_validity(
                    str(path[-1] if path else name)
                ):
                    refs.append(dataview.DataRef(kind, name, path))
        if kind == "signal":
            for name in declared:
                if name not in state or not tuple(_leaves(state[name])):
                    names.append(name)
        # An alias of a nested container exposes the same numeric leaves as
        # its target.
        for alias, target in self.bindings.get(kind, {}).items():
            paths = tuple(_leaves(state[target])) if target in state else ()
            if paths:
                names.remove(alias)
                refs.extend(
                    dataview.DataRef(kind, alias, path) for path in paths
                )
        return refs

    @staticmethod
    def _av() -> Any:
        """Imports and returns the PyAV module.

        Raises:
            status.DependencyMissingError: If PyAV cannot be imported.
        """
        try:
            import av
        except ImportError as exc:
            raise status.DependencyMissingError(
                "Video reading requires PyAV (pip install ss-audition)"
            ) from exc
        return av

    def iter_data(
        self,
        ref: dataview.DataRef,
        *,
        chunk_size: int = 1024,
        start: int = 0,
        stop: int | None = None,
    ) -> Iterator[dataview.DataChunk]:
        """Iterates over a signal, a timeline or a video in chunks.

        Args:
            ref: Object to read. Signals, validity data, timelines and videos
                have an indexed representation.
            chunk_size: Largest number of leading-axis entries per chunk.
            start: First index to read.
            stop: Index after the last one to read; None reads to the end.

        Yields:
            Chunks with half-open index ranges that hold independent copies
            of the data. A scalar is yielded as the single chunk ``[0, 1)``.
            The value of a video chunk is a tuple of read-only RGB frames.

        Raises:
            ValueError: If the arguments are not valid integers or the
                requested range exceeds the object length.
            dataview.DataAccessError: If the object cannot be read or has no
                indexed representation.
        """
        _check_range(chunk_size, start, stop)
        if ref.kind == "video":
            yield from self._video_chunks(ref, chunk_size, start, stop)
            return
        if ref.kind not in ("signal", "validity", "timeline"):
            raise dataview.DataAccessError(
                ref, "unsupported", "Object has no indexed chunk representation"
            )
        value, _ = self._get(ref)
        scalar = _is_numeric(value) and (
            not deps.is_tensor(value) or value.ndim == 0
        )
        if ref.kind == "timeline":
            length = _timeline_length(ref, value)
        elif _is_numeric(value):
            length = 1 if scalar else value.shape[0]
        else:
            raise dataview.DataAccessError(
                ref, "unreadable", "Object is not a numeric leaf"
            )
        end = length if stop is None else stop
        if start > length or end > length:
            raise ValueError("Requested range exceeds object length")
        for low in range(start, end, chunk_size):
            high = min(low + chunk_size, end)
            if ref.kind == "timeline":
                # Slice before copying so that each chunk does not copy the
                # whole timeline.
                part = {
                    key: copy.deepcopy(
                        item[low:high]
                        if key in _INDEXED_TIMELINE_KEYS
                        else item
                    )
                    for key, item in value.items()
                }
            else:
                part = _copy(value if scalar else value[low:high])
            yield dataview.DataChunk(ref, low, high, part)

    def _video_chunks(
        self,
        ref: dataview.DataRef,
        chunk_size: int,
        start: int,
        stop: int | None,
    ) -> Iterator[dataview.DataChunk]:
        """Decodes a video and yields its frames in chunks.

        Raises:
            dataview.DataAccessError: If decoding fails or the video ends
                before the requested range.
        """
        path, _ = self._get(ref)
        if start == stop:
            return
        try:
            av = self._av()
            with av.open(str(path)) as container:
                frames, begin, count = [], start, 0
                for index, frame in enumerate(container.decode(video=0)):
                    count = index + 1
                    if index < start:
                        continue
                    pixels = frame.to_ndarray(format="rgb24")
                    pixels.setflags(write=False)
                    frames.append(pixels)
                    if len(frames) == chunk_size or count == stop:
                        yield dataview.DataChunk(
                            ref, begin, count, tuple(frames)
                        )
                        frames, begin = [], count
                    if count == stop:
                        return
                if frames:
                    yield dataview.DataChunk(ref, begin, count, tuple(frames))
                if count < start or (stop is not None and count < stop):
                    raise dataview.DataAccessError(
                        ref, "unreadable", "Video ended before requested range"
                    )
        except dataview.DataAccessError:
            raise
        except Exception as exc:
            raise dataview.DataAccessError(
                ref, "unreadable", f"Video decoding failed: {exc}"
            ) from exc
