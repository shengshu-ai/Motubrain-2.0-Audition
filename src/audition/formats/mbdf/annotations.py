# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reads atomic-action annotations of an MBDF episode.

A vision-language model labels what each body part does over time. This
module turns those labels into segments and intervals that operators use as
evidence.

Annotation layout. The fine segments are a list that an annotation file
stores in one of these places:

*   ``<file>[<key>]`` is the list itself, as in ``instructions.json``;
*   ``<file>[<key>]`` is an object whose ``fines`` entry is the list;
*   with an empty key, the content of a standalone annotation file is the
    list or an object whose ``fines`` entry is the list.

Each fine segment carries one list of atomic segments per body part::

    [
        {
            "fine_index": 0,
            "start_frame": 0,
            "end_frame": 29,
            "instruction": "...",
            "skill": "...",
            "status": "...",
            "left_arm": [
                {
                    "start_frame": 0,
                    "end_frame": 9,
                    "atomic_action": "Idle",
                    "target": "...",
                    "confidence": 0.9,
                }
            ],
            "right_arm": [...],
            "head": [...],
        }
    ]

Frame numbers refer to source video frames and both ends are inclusive. The
annotations come from a model, so they are evidence for review only: callers
drop segments below ``min_confidence``, and a conclusion drawn from them
should not fail an episode directly.
"""

from collections.abc import Iterable, Iterator
import dataclasses
from typing import Any

from audition import protocols

DEFAULT_ATOMIC_KEY = "qwen3.8max_atomic_v11"
DEFAULT_MIN_CONFIDENCE = 0.8

# Shared by operator `params_spec` definitions: where annotation evidence
# comes from.
ANNOTATION_SOURCE_SPEC: dict[str, Any] = {
    "type": "object",
    "description": (
        "MBDF atomic-action annotation evidence (file / key / labels / "
        "parts / min_confidence); "
        "model annotations are review-pending evidence only"
    ),
    "properties": {
        "file": {"type": "string", "default": "instructions.json"},
        "key": {"type": "string", "default": DEFAULT_ATOMIC_KEY},
        "labels": {"type": "array", "items": {"type": "string"}, "default": []},
        "parts": {"type": "array", "items": {"type": "string"}, "default": []},
        "min_confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": DEFAULT_MIN_CONFIDENCE,
        },
    },
}


@dataclasses.dataclass(frozen=True)
class AtomicSegment:
    """One atomic action of one body part.

    Attributes:
        part: Body part, for example ``left_arm``, ``right_arm`` or ``head``.
        label: Atomic action, for example ``Idle``, ``Hold`` or ``Grasp``.
        start: First frame of the segment (inclusive).
        end: Last frame of the segment (inclusive).
        confidence: Model confidence of the label.
        target: Object the action is directed at, if annotated.
        fine_index: Index of the fine segment that contains this segment.
    """

    part: str
    label: str | None
    start: int
    end: int
    confidence: float | None
    target: str | None
    fine_index: int | None


def _fines(payload: Any, key: str) -> list[Any] | None:
    """Returns the fine-segment list of a payload, or None if absent."""
    node = payload.get(key) if isinstance(payload, dict) and key else payload
    if isinstance(node, dict):
        node = node.get("fines")
    return node if isinstance(node, list) else None


def _candidate_segments(
    fines: list[Any], parts: set[str], labels: set[str]
) -> Iterator[tuple[dict[str, Any], str, dict[str, Any]]]:
    """Yields the well-formed atomic segments that match the filters.

    Args:
        fines: Fine-segment list as stored in the annotation file.
        parts: Body parts to keep; empty keeps all parts.
        labels: Lower-case atomic actions to keep; empty keeps all actions.

    Yields:
        Triples ``(fine, part, segment)`` for every atomic segment that is an
        object with a ``start_frame``.
    """
    for fine in fines:
        if not isinstance(fine, dict):
            continue
        for part, segments in fine.items():
            if not isinstance(segments, list) or (parts and part not in parts):
                continue
            for segment in segments:
                if not isinstance(segment, dict):
                    continue
                if "start_frame" not in segment:
                    continue
                label = segment.get("atomic_action")
                if labels and str(label).lower() not in labels:
                    continue
                yield fine, part, segment


def _frame_range(segment: dict[str, Any]) -> tuple[int, int] | None:
    """Returns the inclusive frame range of a segment, or None if invalid."""
    try:
        start, end = int(segment["start_frame"]), int(segment["end_frame"])
    except (KeyError, TypeError, ValueError):
        return None
    if end < start:
        return None
    return start, end


def load_atomic_segments(
    view: protocols.EpisodeView,
    *,
    file: str = "instructions.json",
    key: str = DEFAULT_ATOMIC_KEY,
    parts: Iterable[str] | None = None,
    labels: Iterable[str] | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[list[AtomicSegment], dict[str, Any]]:
    """Reads and filters the atomic-action segments of an episode.

    A missing file or key does not raise: the caller decides whether that
    makes the check not applicable or leaves it for review.

    Args:
        view: Episode view that provides `load_json`.
        file: Annotation file relative to the episode root.
        key: Key of the annotation inside the file.
        parts: Body parts to keep; None or empty keeps all parts.
        labels: Atomic actions to keep, compared case-insensitively; None or
            empty keeps all actions.
        min_confidence: Segments with a lower or absent confidence are
            dropped and counted as low confidence.

    Returns:
        A pair ``(segments, stats)``. The segments are sorted by part and
        start frame. The stats hold ``source``, ``n_total``, ``n_kept``,
        ``n_low_confidence`` and ``min_confidence``, plus ``missing`` with an
        explanation when the file or the key is absent.
    """
    stats: dict[str, Any] = {
        "source": f"{file}:{key}",
        "n_total": 0,
        "n_kept": 0,
        "n_low_confidence": 0,
        "min_confidence": float(min_confidence),
    }
    try:
        payload = view.load_json(file)
    except Exception as exc:  # noqa: BLE001
        # A missing file and a corrupt file are both recorded as missing.
        stats["missing"] = f"{file}: {exc}"
        return [], stats
    fines = _fines(payload, key)
    if fines is None:
        stats["missing"] = f"{file} has no annotation key {key}"
        return [], stats
    wanted_parts = set(parts or ())
    wanted_labels = {str(label).lower() for label in (labels or ())}
    kept: list[AtomicSegment] = []
    for fine, part, segment in _candidate_segments(
        fines, wanted_parts, wanted_labels
    ):
        stats["n_total"] += 1
        confidence = segment.get("confidence")
        confidence = (
            float(confidence) if isinstance(confidence, (int, float)) else None
        )
        if confidence is None or confidence < float(min_confidence):
            stats["n_low_confidence"] += 1
            continue
        frame_range = _frame_range(segment)
        if frame_range is None:
            continue
        kept.append(
            AtomicSegment(
                part=part,
                label=segment.get("atomic_action"),
                start=frame_range[0],
                end=frame_range[1],
                confidence=confidence,
                target=segment.get("target"),
                fine_index=fine.get("fine_index"),
            )
        )
    kept.sort(key=lambda segment: (segment.part, segment.start))
    stats["n_kept"] = len(kept)
    return kept, stats


def intervals_by_part(
    segments: list[AtomicSegment], length: int | None = None
) -> dict[str, list[tuple[int, int]]]:
    """Merges the segments of each part into closed intervals.

    Args:
        segments: Segments to merge.
        length: Number of frames of the episode. When given, intervals are
            clipped to ``[0, length - 1]`` and segments outside are dropped.

    Returns:
        For every part, the sorted closed intervals obtained by merging
        overlapping and adjacent segments.
    """
    merged: dict[str, list[tuple[int, int]]] = {}
    for segment in sorted(segments, key=lambda item: (item.part, item.start)):
        start, end = segment.start, segment.end
        if length is not None:
            start, end = max(0, start), min(length - 1, end)
            if end < start:
                continue
        runs = merged.setdefault(segment.part, [])
        if runs and start <= runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], max(runs[-1][1], end))
        else:
            runs.append((start, end))
    return merged
