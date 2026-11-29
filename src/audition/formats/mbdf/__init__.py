# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Motubrain Data Format (MBDF), the unified on-disk episode layout.

MBDF is the only episode format the core reads. Every converter writes it and
post-conversion operators read it through `MbdfView`. This module documents
the layout and provides episode enumeration and the minimal skeleton check.

One episode is one directory::

    <episode>/
        meta.json                      episode metadata, written last
        state.pt                       signals and validity flags
        camera.pt                      camera calibration (optional)
        quality_manifest.json          extra declarations (optional)
        timestamps/<timeline_id>.json  timelines (optional)
        mappings/<mapping_id>.json     timeline mappings (optional)
        <camera>.mp4                   videos (optional)
        instructions.json              JSON annotations (optional)

``meta.json``
    A JSON object. It is written last, so its presence marks a completely
    written episode. Keys read by the framework:

    *   ``schema_version``: MBDF schema version; ``"0.0.1"`` is assumed when
        the key is absent. See `SUPPORTED_SCHEMA_VERSIONS`.
    *   ``episode_id``: business identifier of the episode. It is itself
        subject to checks, may repeat across episodes and is never used to
        locate one.
    *   ``signals``: names of the signals in ``state.pt``.
    *   ``cameras``: names of the cameras in ``camera.pt``.
    *   ``frame_count``: positive number of frames on the state axis. When
        it is absent, the leading dimension of the first signal is used.
    *   ``signal_specs``: per signal, an object with the optional keys
        ``unit``, ``frame``, ``role``, ``source``, ``timeline_id`` and
        ``kind`` (one of the kinds in `audition.formats.signal_kinds`).
    *   ``quality_context.cameras.<camera>.video_path``: path of the video of
        a camera, relative to the episode directory.

    Episodes whose ``meta.json`` does not list ``signals`` or ``cameras`` are
    also readable: the names are then taken from the keys of ``state.pt`` and
    ``camera.pt``.

``state.pt``
    A dictionary saved with ``torch.save`` and loaded with
    ``weights_only=True``. Each signal name maps to a tensor whose leading
    axis is the frame axis, usually of shape ``[T, D]``. Values may also be
    nested dictionaries or lists of tensors and numbers; the logical data
    interface addresses each numeric leaf by its path. The validity companion
    of signal ``X`` is stored as ``X__valid__``, a boolean or integer tensor
    of shape ``[T]`` in which a non-zero entry marks a valid frame. The
    logical data interface treats names ending in ``_mask`` as validity data
    as well.

``camera.pt``
    A dictionary saved with ``torch.save``. Each camera name maps to a
    dictionary with ``intrinsic`` (tensor ``[3, 3]``) and, optionally,
    ``extrinsic`` (tensor ``[T, 4, 4]``).

``quality_manifest.json``
    Optional. ``camera_calibration.<camera>`` holds calibration details that
    do not fit ``camera.pt``, such as the distortion model.

``timestamps/<timeline_id>.json``
    One timeline: an object with ``timeline_id``, ``clock_id``, ``unit``,
    ``timestamp_ns`` (list of integers), ``source_index`` (list of the same
    length) and ``is_sensor_timestamp``. Episodes that are already aligned to
    one frame axis may have no timelines at all.

``mappings/<mapping_id>.json``
    One index mapping between two timelines: an object with ``mapping_id``,
    ``source_axis``, ``target_axis``, ``intervals`` (list of
    ``{"source": [start, end], "target": [start, end]}``),
    ``max_time_error_ns`` and ``coverage_gaps`` (list of ``[start, end]``).
    All intervals are closed.

Videos
    Any ``*.mp4`` file below the episode directory. The video of a camera is
    looked up in this order: the ``video_path`` declared in ``meta.json``,
    ``raw_video/<camera>.mp4``, ``<camera>.mp4``, then any other file named
    exactly ``<camera>.mp4``, preferring the shallowest path.

JSON annotations
    Further JSON files such as ``instructions.json`` and ``annotations.json``,
    addressed by their path relative to the episode directory.

``MANIFEST.json``
    Not part of the layout a converter writes. The conversion orchestrator
    adds it to a finished product; see `audition.formats.convert`.
"""

from collections.abc import Callable
import json
import os
import pathlib
from typing import Any

from audition.formats import inputs
from audition.formats.mbdf import schema
from audition.formats.mbdf import view

__all__ = [
    "SUPPORTED_SCHEMA_VERSIONS",
    "MbdfView",
    "check_skeleton",
    "enumerate_mbdf_root",
    "negotiate_schema",
]

# Re-exported so that callers can use the package as the single entry point.
SUPPORTED_SCHEMA_VERSIONS = schema.SUPPORTED_SCHEMA_VERSIONS
negotiate_schema = schema.negotiate_schema
MbdfView = view.MbdfView


def _episode_id_of(episode_dir: pathlib.Path) -> str:
    """Returns the identifier an episode directory declares.

    The identifier declared in ``meta.json`` wins. A partially written
    episode, or one whose ``meta.json`` is corrupt, falls back to the
    directory name: corruption is reported by the skeleton check, and
    enumeration must not reject the episode or stop for the others.
    """
    meta_path = episode_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            meta = None
        episode_id = meta.get("episode_id") if isinstance(meta, dict) else None
        if episode_id:
            return str(episode_id)
    return episode_dir.name


def check_skeleton(uri: str) -> dict[str, Any]:
    """Inspects the minimal MBDF skeleton of an episode directory.

    The framework runs this once before post-conversion operators so that
    incomplete inputs are intercepted in one place. The check only reads and
    never raises.

    Args:
        uri: Episode directory.

    Returns:
        A dictionary with three keys. ``meta`` is None when ``meta.json`` is
        a readable JSON object, ``"missing"`` when the file is absent and
        ``"corrupt"`` otherwise. ``state_pt`` tells whether ``state.pt``
        exists. ``has_assets`` tells whether the directory holds at least one
        entry other than ``meta.json``.
    """
    episode_dir = pathlib.Path(uri)
    meta_path = episode_dir / "meta.json"
    meta: str | None = None
    if not meta_path.is_file():
        meta = "missing"
    else:
        try:
            if not isinstance(
                json.loads(meta_path.read_text(encoding="utf-8")), dict
            ):
                meta = "corrupt"
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            meta = "corrupt"
    try:
        has_assets = any(
            entry.name != "meta.json" for entry in episode_dir.iterdir()
        )
    except OSError:
        has_assets = False
    return {
        "meta": meta,
        "state_pt": (episode_dir / "state.pt").is_file(),
        "has_assets": has_assets,
    }


def enumerate_mbdf_root(
    root: str, *, on_error: Callable[[OSError], None] | None = None
) -> list[inputs.EpisodeInput]:
    """Enumerates the MBDF episodes below a root directory.

    A directory is an episode when it contains ``meta.json`` (completely
    written) or ``state.pt`` (partially written). An empty directory directly
    below the root is also returned, as a candidate for a defective episode;
    empty directories deeper in the tree are not episodes.

    Args:
        root: Root directory. The root itself may be an episode.
        on_error: Called with the `OSError` of every subdirectory that cannot
            be read. Enumeration continues with the remaining directories.

    Returns:
        The episodes sorted by ``input_id``. The ``input_id`` is the path
        relative to the root, which is unique and stable (``"."`` when the
        root itself is the episode). The ``episode_id`` may repeat.

    Raises:
        ValueError: If the root does not exist or is not a directory.
    """
    root_path = pathlib.Path(root)
    if not root_path.is_dir():
        raise ValueError(
            f"MBDF root does not exist or is not a directory: {root}"
        )
    episodes: list[inputs.EpisodeInput] = []

    def handle(exc: OSError) -> None:
        if on_error is not None:
            on_error(exc)

    for dirpath, dirnames, filenames in os.walk(root_path, onerror=handle):
        episode_dir = pathlib.Path(dirpath)
        if (episode_dir / "meta.json").is_file() or (
            episode_dir / "state.pt"
        ).is_file():
            episodes.append(
                inputs.EpisodeInput(
                    input_id=str(episode_dir.relative_to(root_path)),
                    episode_id=_episode_id_of(episode_dir),
                    uri=str(episode_dir),
                    format="mbdf",
                )
            )
        elif episode_dir.parent == root_path and not dirnames and not filenames:
            episodes.append(
                inputs.EpisodeInput(
                    input_id=str(episode_dir.relative_to(root_path)),
                    episode_id=episode_dir.name,
                    uri=str(episode_dir),
                    format="mbdf",
                )
            )
    episodes.sort(key=lambda episode: episode.input_id)
    return episodes
