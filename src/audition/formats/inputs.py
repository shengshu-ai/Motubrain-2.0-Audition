# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Input enumeration, input digests and format detection.

A source format is claimed by an installed converter first; the built-in
fallback recognises MBDF directories. Detection does not require an episode
to be complete: a directory that exists but lacks content is reported by the
operators, not rejected by the format layer.
"""

from collections.abc import Iterable
import dataclasses
import hashlib
import pathlib
import threading
import time
from typing import Any

from audition import status
from audition.formats import fs

_CHUNK_SIZE = 1 << 20
_DIGEST_MODES = ("stat", "content")

# A file written this recently is hashed on every request. Its modification
# time may not have advanced past the clock tick of the write, so a second
# write of the same size would be indistinguishable from the first.
_RECENT_WRITE_NS = 2_000_000_000
_MAX_CACHED_FILE_DIGESTS = 1 << 16

_file_digests: dict[tuple[str, int, int], str] = {}
_file_digests_lock = threading.Lock()


@dataclasses.dataclass
class EpisodeInput:
    """One enumerated input episode.

    Attributes:
        input_id: Identifier that results are attributed to: a stable path
            relative to the root, or a stable id given by the converter.
        episode_id: Business identifier under inspection. It may repeat and
            is never used to locate data.
        uri: Location of the episode.
        format: Format of the episode, or None until the runner fills it in.
        meta: Converter-specific details of the episode.
        input_digest: Digest of the input, filled in by the runner after
            enumeration.
    """

    input_id: str
    episode_id: str
    uri: str
    format: str | None = None
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)
    input_digest: str = ""


class FormatDetectionError(status.InfrastructureError):
    """Raised when the format of an input cannot be determined.

    Attributes:
        message: Description of the failure.
        code: ``FORMAT_UNDETECTED`` when nothing recognises the input, or
            ``CONVERTER_AMBIGUOUS`` when several converters claim it.
        candidates: Ids of the converters that claim the input.
    """

    def __init__(
        self,
        message: str,
        code: str,
        candidates: Iterable[str] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.candidates = list(candidates or [])


def _hash_file(path: pathlib.Path) -> str:
    """Reads a file and returns the hex SHA-256 of its content."""
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    """Returns the hex SHA-256 of a file, hashing an unchanged file once.

    Datasets that store many episodes in one shared file would otherwise
    hash that file once per episode. The digest is remembered for the life
    of the process under the resolved path, the size and the modification
    time, so a file whose size or modification time changed is hashed again.
    A file modified within the last two seconds is never remembered; see
    `_RECENT_WRITE_NS`.

    Args:
        path: An existing file.

    Returns:
        The hex digest of the file content.
    """
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _file_digests_lock:
        cached = _file_digests.get(key)
    if cached is not None:
        return cached
    digest = _hash_file(path)
    if time.time_ns() - stat.st_mtime_ns >= _RECENT_WRITE_NS:
        with _file_digests_lock:
            if len(_file_digests) >= _MAX_CACHED_FILE_DIGESTS:
                _file_digests.clear()
            _file_digests[key] = digest
    return digest


def compute_input_digest(
    uri: str, mode: str = "content", *, extra_paths: Iterable[str] = ()
) -> str:
    """Computes the digest that identifies the content of an input.

    The digest makes results reproducible and attributable, and it is part
    of the conversion cache key.

    Args:
        uri: Local path or ``file://`` URI of a file or a directory.
        mode: ``"content"`` hashes file contents, ``"stat"`` hashes paths,
            sizes and modification times, and ``"uri"`` hashes the location
            only.
        extra_paths: Assets that the conversion reads from outside `uri`,
            such as dataset-level metadata or videos. Relative paths are
            resolved against `uri` when it is a directory and against its
            parent otherwise. They take part in the digest, because a
            change in them must invalidate cached conversions and resumed
            results. A missing asset is recorded as missing.

    Returns:
        The digest, prefixed with ``sha256:``, ``stat:`` or ``uri:``.

    Raises:
        fs.UnsupportedSchemeError: If the URI is not local.
        status.InfrastructureError: If the mode is unknown, or the input
            does not exist in content mode.
    """
    root = fs.assert_local(uri)
    if mode == "uri":
        return "uri:" + hashlib.sha256(str(root).encode()).hexdigest()
    if mode not in _DIGEST_MODES:
        raise status.InfrastructureError(f"unknown digest mode: {mode}")
    extra = _resolve_extra(root, extra_paths)
    if mode == "stat":
        return "stat:" + _stat_digest(root, extra)
    return "sha256:" + _content_digest(uri, root, extra)


def _stat_digest(
    root: pathlib.Path, extra: list[tuple[str, pathlib.Path]]
) -> str:
    """Hashes the path, size and modification time of every file."""
    parts = []
    for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
        if path.is_file():
            stat = path.stat()
            parts.append(f"{path}|{stat.st_size}|{stat.st_mtime_ns}")
    for label, path in extra:
        if path.is_file():
            stat = path.stat()
            parts.append(f"extra:{label}|{stat.st_size}|{stat.st_mtime_ns}")
        else:
            parts.append(f"extra:{label}|missing")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _content_digest(
    uri: str, root: pathlib.Path, extra: list[tuple[str, pathlib.Path]]
) -> str:
    """Hashes the relative path and the content of every file.

    Without extra assets the digest of a directory depends only on the
    relative paths and contents below it.
    """
    hasher = hashlib.sha256()
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                hasher.update(str(path.relative_to(root)).encode())
                hasher.update(b"\x00")
                hasher.update(_sha256_file(path).encode())
                hasher.update(b"\n")
    elif root.is_file():
        hasher.update(_sha256_file(root).encode())
    else:
        raise status.InfrastructureError(f"input does not exist: {uri}")
    for label, path in extra:
        hasher.update(f"\x00extra:{label}\x00".encode())
        hasher.update(
            _sha256_file(path).encode() if path.is_file() else b"missing"
        )
    return hasher.hexdigest()


def _resolve_extra(
    root: pathlib.Path, extra_paths: Iterable[str]
) -> list[tuple[str, pathlib.Path]]:
    """Resolves declared extra assets to labelled absolute paths.

    A directory expands to the files below it. The result is sorted by
    label and contains each label once.
    """
    base = root if root.is_dir() else root.parent
    resolved: dict[str, pathlib.Path] = {}
    for item in extra_paths:
        path = pathlib.Path(item)
        path = path if path.is_absolute() else base / path
        if path.is_dir():
            for member in sorted(path.rglob("*")):
                if member.is_file():
                    label = f"{item}/{member.relative_to(path).as_posix()}"
                    resolved[label] = member
        else:
            resolved[str(item)] = path
    return sorted(resolved.items())


def _looks_like_mbdf(root: pathlib.Path) -> bool:
    """Returns whether a directory is an MBDF episode or a root of episodes.

    A directory with ``meta.json`` is an episode. A directory is a root of
    episodes when a child directory holds ``meta.json`` or ``state.pt``, or
    is empty: an empty episode directory counts as a defective MBDF episode,
    which the framework reports, rather than as an unknown format.
    """
    if (root / "meta.json").is_file():
        return True
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (
                (child / "meta.json").is_file()
                or (child / "state.pt").is_file()
                or not any(child.iterdir())
            ):
                return True
        # Match nested task/episode trees accepted by enumerate_mbdf_root.
        return any(
            (path.parent / "state.pt").is_file()
            for path in root.rglob("meta.json")
        )
    return False


def detect_format(uri: str, converter_infos: Iterable[Any]) -> str:
    """Detects the format of an input whose format was not declared.

    Installed converters are asked first; an input that no converter claims
    is recognised as MBDF by its directory layout.

    Args:
        uri: Local path or ``file://`` URI of the input.
        converter_infos: Registry entries of the installed converters. Each
            provides ``cls``, ``converter_id`` and ``source_format``.

    Returns:
        The source format of the claiming converter, or ``"mbdf"``.

    Raises:
        fs.UnsupportedSchemeError: If the URI is not local.
        FormatDetectionError: If several converters claim the input, or
            nothing recognises it.
    """
    root = fs.assert_local(uri)
    matches = [info for info in converter_infos if info.cls().matches(uri)]
    if len(matches) > 1:
        candidates = [match.converter_id for match in matches]
        raise FormatDetectionError(
            f"multiple installed converters claim {uri}: {candidates} "
            "(specify converter explicitly)",
            "CONVERTER_AMBIGUOUS",
            candidates=candidates,
        )
    if matches:
        return matches[0].source_format
    if _looks_like_mbdf(root):
        return "mbdf"
    raise FormatDetectionError(
        f"cannot recognize input format: {uri} (undeclared and no "
        "installed converter claimed it)",
        "FORMAT_UNDETECTED",
    )


def enumerate_with_converter(
    root: str, converter_info: Any, resolved_params: dict[str, Any]
) -> list[EpisodeInput]:
    """Enumerates the episodes of a source dataset through its converter.

    Args:
        root: Location of the source data.
        converter_info: Registry entry of the converter. It provides ``cls``
            and ``converter_id``.
        resolved_params: Fully resolved conversion parameters.

    Returns:
        The episodes in the order the converter yields them.

    Raises:
        status.InfrastructureError: If the converter returns an empty or a
            repeated ``input_id``. Results are attributed by ``input_id``,
            so the framework enforces its uniqueness.
    """
    converter_id = converter_info.converter_id
    episodes = list(converter_info.cls().iter_episodes(root, resolved_params))
    seen: set[str] = set()
    for episode in episodes:
        if not episode.input_id or not episode.input_id.strip():
            raise status.InfrastructureError(
                f"converter {converter_id} returned an empty input_id "
                f"(episode_id={episode.episode_id})"
            )
        if episode.input_id in seen:
            raise status.InfrastructureError(
                f"converter {converter_id} returned duplicate input_id: "
                f"{episode.input_id}"
            )
        seen.add(episode.input_id)
    return episodes
