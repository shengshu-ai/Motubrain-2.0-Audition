# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-002: episode matching is unique across the inputs of a run.

A run-scoped source check that runs before conversion. It reads the input
manifest of the run (`ctx.run.input_manifest`, falling back to
`ctx.run.inputs`), extracts a grouping key from every entry and reports the
keys that match more than one input.

Grouping keys are extracted as follows:

*   `episode_id`: the identifier assigned when the inputs were enumerated.
    When it is empty, the file or directory name is used instead.
*   `stem`, `name`, `parent`: taken directly from the path.
*   Any other key: the manifest field of that name.

Identifiers are taken from file names and paths first. Only when a group is
ambiguous are its MCAP members opened, and then only the summary section and
the metadata records are read; no message is decoded:

*   If the metadata records declare pairwise different episode identifiers,
    the conflict is resolved, because the real identifiers differ.
*   Otherwise the group stays non-unique and is classified. Equal summary
    fingerprints (message count, time range and channel set) or equal input
    digests mean the same data was submitted twice (`duplicate_copy`);
    anything else is a clash between different data (`id_collision`). A
    group whose members have different formats is marked `multi_source`.
"""

import collections
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_structure import _source
from audition.operators.fmt_structure import reasons

METADATA_ID_KEYS = ("episode_id", "episode", "episode_uuid")


class EpisodeMatchUniquenessCheck(protocols.Operator):
    """Checks that each grouping key matches exactly one input of the run.

    The verdict is decided as follows:

    *   pass: every group holds one input, every ambiguous group is resolved
        by MCAP metadata, or `enforce_single_match` is false, in which case
        the remaining conflicts are only recorded.
    *   fail: a grouping key cannot be extracted from an input (reason
        `FMT_EPISODE_KEY_UNBOUND`), or a group matches several inputs while
        `enforce_single_match` is true (reason
        `FMT_EPISODE_MATCH_NON_UNIQUE`).
    *   not applicable: the run has no input manifest entries.

    The check depends only on the input manifest, not on the input format.

    Plan parameters (see `params_spec`):
        group_keys: Keys that form the grouping tuple: `episode_id`, `stem`,
            `name`, `parent` or a manifest field. Defaults to
            `["episode_id"]`.
        enforce_single_match: Whether a group with several inputs fails the
            check. Defaults to true.
    """

    operator_id = "FMT-002"
    variant_id = "manifest"
    version = "0.1.0"
    supported_formats = ("mbdf", "mcap", "lerobot")
    scope = "run"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "group_keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "default": ["episode_id"],
                    "description": (
                        "grouping keys (episode_id/stem/name/"
                        "parent/inventory fields)"
                    ),
                },
                "enforce_single_match": {
                    "type": "boolean",
                    "default": True,
                    "description": "when False, multiple matches are "
                    "recorded only, not failed",
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that no episode view is read."""
        return protocols.AssetRequirements(
            view_required=False, note="run-level submitted inventory"
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Groups the manifest entries and reports non-unique groups.

        Args:
            ctx: Evaluation context holding the run information.

        Returns:
            A passing report when the grouping is unique or conflicts are
            only recorded, or a `not_applicable` report for an empty
            manifest.

        Raises:
            status.DataDefectError: If a grouping key cannot be extracted, or
                a group matches several inputs while `enforce_single_match`
                is true.
            status.DependencyMissingError: If an ambiguous group contains
                MCAP files and the `mcap` library is not installed.
        """
        keys = list(self.params.get("group_keys") or ["episode_id"])
        enforce = bool(self.params.get("enforce_single_match", True))
        entries = _manifest_entries(ctx)
        if not entries:
            return _source.not_applicable(
                "submitted inventory is empty; episode matching check not "
                "applicable"
            )
        groups, unbound = _group_entries(entries, keys)
        if unbound:
            unbound_keys = sorted(
                {key for item in unbound for key in item["unbound_keys"]}
            )
            raise status.DataDefectError(
                f"grouping keys cannot be extracted for {len(unbound)} "
                f"inputs: {unbound_keys}",
                reason_code=reasons.FMT_EPISODE_KEY_UNBOUND,
                observed={
                    "unbound": unbound[:50],
                    "unbound_count": len(unbound),
                },
                thresholds={"group_keys": keys},
                suggestion=(
                    "complete the inventory fields or adjust group_keys so "
                    "every input yields a grouping key"
                ),
            )
        collisions, probe_count = _find_collisions(groups, keys)
        observed = {
            "inputs": len(entries),
            "groups": len(groups),
            "non_unique": collisions,
            "summary_probes": probe_count,
        }
        if collisions and enforce:
            raise status.DataDefectError(
                f"{len(collisions)} groups matched multiple inputs: "
                f"{[collision['group'] for collision in collisions[:5]]}",
                reason_code=reasons.FMT_EPISODE_MATCH_NON_UNIQUE,
                observed=observed,
                thresholds={
                    "group_keys": keys,
                    "enforce_single_match": enforce,
                },
                impact={
                    "affected_inputs": sum(
                        len(collision["inputs"]) for collision in collisions
                    )
                },
                suggestion=(
                    "remove duplicate submissions, or fix colliding "
                    "episode identifiers and resubmit"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"{len(entries)} inputs grouped uniquely by {keys}"
                if not collisions
                else f"{len(collisions)} groups with multiple matches "
                "(enforce_single_match=False, recorded only)"
            ),
            observed=observed,
            thresholds={"group_keys": keys, "enforce_single_match": enforce},
        )


def _manifest_entries(ctx: protocols.EvaluationContext) -> list[dict]:
    """Returns the manifest entries of the run as plain dictionaries.

    The input manifest is preferred. Without one, an entry is derived from
    each enumerated input of the run.
    """
    run = ctx.run
    if run is None:
        return []
    if run.input_manifest:
        return [
            dict(entry)
            for entry in run.input_manifest
            if isinstance(entry, dict)
        ]
    return [
        {
            "input_id": getattr(episode, "input_id", None),
            "episode_id": getattr(episode, "episode_id", None),
            "uri": getattr(episode, "uri", None),
            "format": getattr(episode, "format", None),
            "input_digest": getattr(episode, "input_digest", None),
        }
        for episode in run.inputs or []
    ]


def _group_entries(
    entries: list[dict], keys: list[str]
) -> tuple[dict[tuple, list[dict]], list[dict[str, Any]]]:
    """Groups the manifest entries by their grouping key values.

    Args:
        entries: Manifest entries of the run.
        keys: Grouping keys from the plan.

    Returns:
        A pair `(groups, unbound)`. `groups` maps each tuple of key values to
        the entries that share it. `unbound` describes the entries for which
        at least one key value is missing; they belong to no group.
    """
    groups: dict[tuple, list[dict]] = collections.defaultdict(list)
    unbound = []
    for entry in entries:
        values = tuple(_key_value(entry, key) for key in keys)
        unbound_keys = [
            key
            for key, value in zip(keys, values, strict=True)
            if value in (None, "")
        ]
        if unbound_keys:
            unbound.append(
                {
                    "input_id": entry.get("input_id"),
                    "uri": entry.get("uri"),
                    "unbound_keys": unbound_keys,
                }
            )
            continue
        groups[values].append(entry)
    return groups, unbound


def _find_collisions(
    groups: dict[tuple, list[dict]], keys: list[str]
) -> tuple[list[dict[str, Any]], int]:
    """Collects the groups that still match several inputs.

    Args:
        groups: Entries keyed by their tuple of grouping key values.
        keys: Grouping keys from the plan, in the order of the tuple.

    Returns:
        A pair `(collisions, probe_count)`. `collisions` describes every
        group that disambiguation could not resolve, ordered by group key;
        `probe_count` is the number of MCAP summaries that were read.
    """
    collisions = []
    probe_count = 0
    for values, members in sorted(
        groups.items(), key=lambda item: str(item[0])
    ):
        if len(members) < 2:
            continue
        resolved, classification, probes = _disambiguate(members)
        probe_count += probes
        if resolved:
            continue
        collisions.append(
            {
                "group": dict(zip(keys, values, strict=True)),
                **classification,
                "inputs": [
                    {
                        "input_id": member.get("input_id"),
                        "uri": member.get("uri"),
                        "format": member.get("format"),
                    }
                    for member in members
                ],
            }
        )
    return collisions, probe_count


def _path_id(uri: str | None) -> str:
    """Returns the file stem or directory name of a URI, or an empty string."""
    if not uri:
        return ""
    path = pathlib.Path(str(uri).rstrip("/"))
    return path.stem if path.suffix else path.name


def _key_value(entry: dict, key: str) -> str | int | float | bool | None:
    """Extracts the value of one grouping key from a manifest entry.

    Args:
        entry: Manifest entry.
        key: Grouping key: `episode_id`, `stem`, `name`, `parent` or the
            name of a manifest field.

    Returns:
        The key value. Path-derived keys yield an empty string when the entry
        has no URI. Manifest fields that are not scalars are converted to
        strings.
    """
    uri = entry.get("uri")
    if key == "episode_id":
        return entry.get("episode_id") or _path_id(uri)
    if key == "stem":
        return _path_id(uri)
    if key == "name":
        return pathlib.Path(str(uri)).name if uri else ""
    if key == "parent":
        return pathlib.Path(str(uri)).parent.name if uri else ""
    value = entry.get(key)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _disambiguate(members: list[dict]) -> tuple[bool, dict[str, Any], int]:
    """Tries to tell apart the inputs that share one grouping key.

    Args:
        members: Manifest entries of an ambiguous group.

    Returns:
        A triple `(resolved, classification, probe_count)`. `resolved` is
        true when MCAP metadata declares a different episode identifier for
        every member. Otherwise `classification` holds the conflict `kind`,
        the `formats` involved and, when any were found, the declared
        `metadata_episode_ids`. `probe_count` is the number of MCAP
        summaries read.
    """
    probes: list[dict | None] = []
    probe_count = 0
    for member in members:
        uri = member.get("uri") or ""
        if member.get("format") == "mcap" and pathlib.Path(uri).is_file():
            probes.append(_probe_mcap(uri))
            probe_count += 1
        else:
            probes.append(None)
    metadata_ids = [
        probe.get("metadata_episode_id") if probe else None for probe in probes
    ]
    if all(metadata_ids) and len(set(metadata_ids)) == len(metadata_ids):
        return True, {}, probe_count
    formats = sorted({str(member.get("format")) for member in members})
    fingerprints = [
        probe.get("fingerprint") if probe else None for probe in probes
    ]
    digests = [member.get("input_digest") for member in members]
    if (
        all(fingerprints)
        and len({repr(fingerprint) for fingerprint in fingerprints}) == 1
    ) or (all(digests) and len(set(digests)) == 1):
        kind = "duplicate_copy"
    else:
        kind = "id_collision"
    if len(formats) > 1:
        kind = "multi_source"
    classification: dict[str, Any] = {"kind": kind, "formats": formats}
    if any(metadata_ids):
        classification["metadata_episode_ids"] = metadata_ids
    return False, classification, probe_count


def _probe_mcap(path: str) -> dict[str, Any]:
    """Reads the summary and metadata records of an MCAP file.

    No message is decoded. A file that cannot be read yields empty evidence
    and an `error` entry instead of an exception.

    Args:
        path: Path of the MCAP file.

    Returns:
        A dictionary with `fingerprint` (message count, time range and
        sorted topics, or None) and `metadata_episode_id` (the first
        identifier declared by a metadata record, or None).

    Raises:
        status.DependencyMissingError: If the `mcap` library is not
            installed.
    """
    try:
        # Imported as a submodule so that a missing `mcap.reader` is detected
        # even when the `mcap` package itself is already loaded.
        import mcap.reader
    except ImportError as exc:
        raise status.DependencyMissingError(
            f"FMT-002 mcap disambiguation requires the mcap library "
            f"(pip install ss-audition): {exc}"
        ) from exc
    probe: dict[str, Any] = {"fingerprint": None, "metadata_episode_id": None}
    try:
        with open(path, "rb") as stream:
            reader = mcap.reader.make_reader(stream)
            summary = reader.get_summary()
            if summary is not None and summary.statistics is not None:
                statistics = summary.statistics
                probe["fingerprint"] = (
                    int(statistics.message_count),
                    int(statistics.message_start_time),
                    int(statistics.message_end_time),
                    tuple(
                        sorted(
                            channel.topic
                            for channel in summary.channels.values()
                        )
                    ),
                )
            for record in reader.iter_metadata():
                for key in METADATA_ID_KEYS:
                    if record.metadata.get(key):
                        probe["metadata_episode_id"] = str(record.metadata[key])
                        break
                if probe["metadata_episode_id"]:
                    break
    except Exception as exc:  # noqa: BLE001
        # A corrupt container is reported by EXT-050; here it only costs the
        # evidence used for disambiguation.
        probe["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return probe
