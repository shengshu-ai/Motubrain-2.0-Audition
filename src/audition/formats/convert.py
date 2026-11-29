# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Conversion orchestration with an atomic cache.

Conversion products are reused across runs, machines and time. Correctness
comes first: the cache key covers everything that influences the output, and
a cache hit can still be verified against the stored checksums.

On-disk layout: ``<cache_dir>/<key>/`` holds the MBDF product together with
``MANIFEST.json``. A conversion writes into a staging directory that is
renamed into place atomically once it is complete. Concurrent cache writers
use separate staging directories and keep the first published product.
"""

import dataclasses
import errno
import hashlib
import json
import logging
import os
import pathlib
import shutil
import tempfile
import time
from typing import Any

from audition import reporting
from audition import status
from audition.formats import inputs

_LOGGER = logging.getLogger(__name__)
_CHUNK = 1 << 20
_VERIFY_MODES = ("sample", "all", "none")


def cache_key(
    source_uri: str,
    input_digest: str,
    converter_id: str,
    converter_version: str,
    resolved_params: dict[str, Any],
    *,
    episode_id: str | None = None,
) -> str:
    """Computes the cache key of one conversion.

    Every argument takes part in the key, so a change of the source location,
    the input content, the converter or any resolved parameter yields a
    different cache entry.

    Args:
        source_uri: Location of the source episode.
        input_digest: Digest of the source content.
        converter_id: Identifier of the converter.
        converter_version: Version of the converter.
        resolved_params: Fully resolved conversion parameters.
        episode_id: Identifier embedded in the converted product.

    Returns:
        A 32-character hexadecimal key.
    """
    hasher = hashlib.sha256()
    for part in (
        source_uri,
        input_digest,
        converter_id,
        converter_version,
        json.dumps(resolved_params, sort_keys=True, ensure_ascii=False),
    ):
        hasher.update(part.encode())
        hasher.update(b"\x1f")
    if episode_id is not None:
        hasher.update(episode_id.encode())
        hasher.update(b"\x1f")
    return hasher.hexdigest()[:32]


@dataclasses.dataclass
class ConvertOutcome:
    """Result of ensuring that an episode is available as MBDF.

    Attributes:
        mbdf_uri: Directory of the MBDF product, or None when the conversion
            failed.
        report: Conversion report. On a cache hit it is the report of the
            original conversion, marked as selected by the cache.
        cache_hit: Whether an existing product was reused.
    """

    mbdf_uri: str | None
    report: reporting.ConversionReport
    cache_hit: bool


def _sha256_file(path: pathlib.Path) -> str:
    """Returns the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()


def _declared_inputs(
    converter_info: Any,
    episode: inputs.EpisodeInput,
    resolved_params: dict[str, Any],
) -> list[str]:
    """Returns the input assets a converter reads outside the episode.

    A converter that declares nothing, or whose declaration fails, adds
    nothing to the input digest. An incomplete declaration therefore only
    affects the cache entries of that converter, and a failing asset probe
    never blocks the conversion. A failure is logged, because the digest
    then misses the declared files.
    """
    try:
        return list(
            converter_info.cls().input_assets(episode, resolved_params) or []
        )
    except Exception:  # noqa: BLE001  # A probe must not block conversion.
        _LOGGER.warning(
            "converter %s failed to declare its input assets for episode "
            "%s; the input digest omits them",
            converter_info.converter_id,
            episode.episode_id,
            exc_info=True,
        )
        return []


def _read_manifest(cache_entry: pathlib.Path) -> dict[str, Any] | None:
    """Reads the manifest of a cache entry.

    Returns:
        The manifest, or None when the entry is unusable: the manifest is
        absent, unreadable, not marked complete, or lacks the conversion
        report.
    """
    path = cache_entry / "MANIFEST.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None
    if not isinstance(manifest, dict) or not manifest.get("complete"):
        return None
    # An entry that stores only the asset list cannot restore the conversion
    # audit evidence (mapping and so on) on a hit, and a conversion audit
    # could then turn from fail to pass. Such an entry counts as incomplete
    # and is converted again.
    if not isinstance(manifest.get("conversion_report"), dict):
        return None
    return manifest


def _verify(
    cache_entry: pathlib.Path, manifest: dict[str, Any], mode: str
) -> bool:
    """Checks the files of a cache entry against its manifest.

    Args:
        cache_entry: Directory of the cache entry.
        manifest: Manifest of the entry.
        mode: ``"all"`` checks every file; any other mode checks only the
            first and the last file of the manifest.

    Returns:
        Whether every checked file exists with the recorded size and digest.
        An entry without files never verifies.
    """
    files = manifest.get("files", [])
    if not files:
        return False
    checked = files if mode == "all" else files[:1] + files[-1:]
    root = cache_entry.resolve()
    for entry in checked:
        if not isinstance(entry, dict):
            return False
        rel_str = entry.get("path")
        if not isinstance(rel_str, str) or not rel_str or "\x00" in rel_str:
            return False
        rel = pathlib.Path(rel_str)
        if rel.is_absolute() or ".." in rel.parts:
            return False
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            return False
        if not path.is_file() or path.stat().st_size != entry.get("size"):
            return False
        if _sha256_file(path) != entry.get("sha256"):
            return False
    return True


def _clear_directory(directory: pathlib.Path) -> pathlib.Path:
    """Creates an empty directory, removing any previous content."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    return directory


class ConvertOrchestrator:
    """Converts source episodes to MBDF and caches the products.

    Attributes:
        cache_dir: Root of the conversion cache, or None to convert without
            caching.
        output_dir: Directory that receives one product per episode, named
            by ``input_id``, or None to leave products where they are made.
        verify: How a cache hit is verified: ``"sample"`` checks the first
            and the last file, ``"all"`` checks every file and ``"none"``
            trusts the manifest.
        cleanup: ``"always"`` removes staging leftovers and failed products;
            any other value keeps them for inspection.
    """

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        verify: str = "sample",
        cleanup: str = "never",
    ):
        if verify not in _VERIFY_MODES:
            raise status.InfrastructureError(f"unknown verify mode: {verify}")
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else None
        self.output_dir = pathlib.Path(output_dir) if output_dir else None
        self.verify = verify
        self.cleanup = cleanup
        # Number of conversions actually run; tests observe it.
        self._convert_calls = 0

    def ensure(
        self,
        episode: inputs.EpisodeInput,
        converter_info: Any,
        resolved_params: dict[str, Any],
    ) -> ConvertOutcome:
        """Returns the MBDF product of an episode, converting if needed.

        A valid cache entry is reused. A corrupt or incomplete entry is
        discarded and the episode is converted again.

        Args:
            episode: Source episode.
            converter_info: Registry entry of the converter. It provides
                ``converter_id``, ``version``, ``source_format`` and ``cls``.
            resolved_params: Fully resolved conversion parameters.

        Returns:
            The outcome. A failed conversion is reported through the report
            of the outcome and does not raise.

        Raises:
            status.InfrastructureError: If the product cannot be moved into
                the cache.
        """
        digest = inputs.compute_input_digest(
            episode.uri,
            extra_paths=_declared_inputs(
                converter_info, episode, resolved_params
            ),
        )
        key = cache_key(
            episode.uri,
            digest,
            converter_info.converter_id,
            converter_info.version,
            resolved_params,
            episode_id=episode.episode_id,
        )
        entry = self.cache_dir / key if self.cache_dir else None
        if entry is not None and entry.is_dir():
            manifest = _read_manifest(entry)
            if manifest and (
                self.verify == "none" or _verify(entry, manifest, self.verify)
            ):
                report = self._hit_report(episode, manifest)
                return ConvertOutcome(
                    mbdf_uri=self._publish(entry, episode),
                    report=report,
                    cache_hit=True,
                )
            shutil.rmtree(entry, ignore_errors=True)
        return self._convert(
            episode, converter_info, resolved_params, key, entry
        )

    def _hit_report(
        self, episode: inputs.EpisodeInput, manifest: dict[str, Any]
    ) -> reporting.ConversionReport:
        """Restores the conversion report of a cache hit.

        The full report of the original conversion is restored, including
        audit evidence such as the mapping and the validation findings. Only
        the provenance fields are rewritten. `_read_manifest` guarantees that
        the manifest holds the report.
        """
        report = reporting.ConversionReport.from_json_dict(
            manifest["conversion_report"]
        )
        report.episode_id = episode.episode_id
        report.converter = {**(report.converter or {}), "selected_by": "cache"}
        report.artifacts = list(manifest.get("files", []))
        report.warnings = [
            "reusing existing conversion output (convert cache)",
            *report.warnings,
        ]
        report.elapsed_ms = 0.0
        return report

    def _manifest_for(
        self,
        directory: pathlib.Path,
        converter_id: str,
        converter_version: str,
        schema_version: str | None,
    ) -> dict[str, Any]:
        """Builds the manifest of a finished product directory."""
        files = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name != "MANIFEST.json":
                files.append(
                    {
                        "path": str(path.relative_to(directory)),
                        "size": path.stat().st_size,
                        "sha256": _sha256_file(path),
                    }
                )
        return {
            "files": files,
            "mbdf_schema_version": schema_version,
            "converter_id": converter_id,
            "converter_version": converter_version,
            "complete": True,
        }

    def _prepare_workdir(
        self,
        episode: inputs.EpisodeInput,
        key: str,
        entry: pathlib.Path | None,
    ) -> pathlib.Path:
        """Creates the empty directory a conversion writes into.

        With a cache the directory is a staging directory next to the cache
        entry. With only an output directory it is a staging directory inside
        the output directory, so that the product can be moved into place
        atomically and never stays next to the source data. Without either,
        it is a hidden directory next to the source episode.
        """
        if entry is not None:
            entry.parent.mkdir(parents=True, exist_ok=True)
            return pathlib.Path(
                tempfile.mkdtemp(prefix=f"{key}.staging-", dir=entry.parent)
            )
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            return _clear_directory(
                self.output_dir / f".staging-{episode.input_id}-{os.getpid()}"
            )
        return _clear_directory(
            pathlib.Path(episode.uri).parent
            / f".audition-convert-{episode.input_id}"
        )

    def _run_converter(
        self,
        converter: Any,
        converter_info: Any,
        episode: inputs.EpisodeInput,
        workdir: pathlib.Path,
        resolved_params: dict[str, Any],
    ) -> reporting.ConversionReport:
        """Runs the converter and turns an unexpected exception into a report.

        Returns:
            The report of the converter, or an error report of kind
            ``infrastructure`` when the converter raised.
        """
        try:
            return converter.convert(episode, workdir, resolved_params)
        except Exception as exc:  # noqa: BLE001
            return reporting.ConversionReport(
                episode_id=episode.episode_id,
                converter={
                    "converter_id": converter_info.converter_id,
                    "version": converter_info.version,
                    "source_format": converter_info.source_format,
                    "target_format": "mbdf",
                    "selected_by": "explicit",
                },
                params=dict(resolved_params),
                execution_status="error",
                error={
                    "type": type(exc).__name__,
                    "kind": "infrastructure",
                    "message": f"converter error: {exc}",
                },
            )

    @staticmethod
    def _install_in_cache(workdir: pathlib.Path, entry: pathlib.Path) -> None:
        """Publishes the directory unless a concurrent writer finished first."""
        try:
            workdir.rename(entry)
        except OSError as exc:
            if (
                exc.errno not in (errno.EEXIST, errno.ENOTEMPTY)
                or not entry.is_dir()
            ):
                raise status.InfrastructureError(
                    f"failed to publish conversion cache entry {entry}: {exc}"
                ) from exc
            shutil.rmtree(workdir)

    def _convert(
        self,
        episode: inputs.EpisodeInput,
        converter_info: Any,
        resolved_params: dict[str, Any],
        key: str,
        entry: pathlib.Path | None,
    ) -> ConvertOutcome:
        """Converts one episode and stores the product.

        Args:
            episode: Source episode.
            converter_info: Registry entry of the converter.
            resolved_params: Fully resolved conversion parameters.
            key: Cache key of the conversion.
            entry: Cache entry directory, or None when no cache is used.

        Returns:
            The outcome, with ``mbdf_uri`` set to None when the conversion
            did not complete.
        """
        self._convert_calls += 1
        started = time.monotonic()
        converter = converter_info.cls()
        workdir = self._prepare_workdir(episode, key, entry)
        direct_output = entry is None and self.output_dir is not None
        try:
            report = self._run_converter(
                converter, converter_info, episode, workdir, resolved_params
            )
            report.elapsed_ms = (time.monotonic() - started) * 1000
            if report.execution_status != "completed":
                if self.cleanup == "always" or direct_output:
                    # Do not leave a half-written product in output_dir.
                    shutil.rmtree(workdir, ignore_errors=True)
                return ConvertOutcome(
                    mbdf_uri=None, report=report, cache_hit=False
                )
            manifest = self._manifest_for(
                workdir,
                converter_info.converter_id,
                converter_info.version,
                report.mbdf_schema_version,
            )
            # The full report is stored with the product and restored on a
            # cache hit, because conversion audits rely on its evidence.
            manifest["conversion_report"] = {
                **report.to_json_dict(),
                "artifacts": list(manifest["files"]),
            }
            (workdir / "MANIFEST.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            if entry is None:
                if self.output_dir is None:
                    return ConvertOutcome(
                        mbdf_uri=str(workdir), report=report, cache_hit=False
                    )
                published = self.output_dir / episode.input_id
                if published.exists():
                    shutil.rmtree(published)
                os.replace(workdir, published)
                report.artifacts = list(manifest["files"])
                return ConvertOutcome(
                    mbdf_uri=str(published), report=report, cache_hit=False
                )
            self._install_in_cache(workdir, entry)
            report.artifacts = list(manifest["files"])
            return ConvertOutcome(
                mbdf_uri=self._publish(entry, episode),
                report=report,
                cache_hit=False,
            )
        finally:
            if direct_output or (
                entry is not None and self.cleanup == "always"
            ):
                # Only remove the staging directory owned by this invocation.
                shutil.rmtree(workdir, ignore_errors=True)

    def _publish(
        self, cache_entry: pathlib.Path, episode: inputs.EpisodeInput
    ) -> str:
        """Copies a cache entry to the output directory, if one is set.

        The copy is independent of the cache, so the caller decides how to
        store and clean up the published product.

        Returns:
            The directory the product can be read from.
        """
        if self.output_dir is None:
            return str(cache_entry)
        published = self.output_dir / episode.input_id
        if published.exists():
            shutil.rmtree(published)
        shutil.copytree(cache_entry, published)
        return str(published)
