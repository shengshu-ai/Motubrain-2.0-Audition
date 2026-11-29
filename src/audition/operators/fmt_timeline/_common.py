# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Timeline readers shared by the timeline checks.

The helpers only read the MBDF `timestamps/` directory and
`quality_manifest.json`; they never modify an artifact.

Timelines are reported as recorded: every timeline is converted to integer
nanoseconds and its origin is kept (no zeroing, no shifting). Epoch-domain
nanoseconds (about 1.7e18) exceed the range in which float64 represents
integers exactly, so nanosecond axes are int64 throughout.
"""

from typing import Any

import numpy as np

from audition import protocols
from audition import status
from audition.operators.fmt_timeline import reasons

UNIT_TO_NS = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}
NS_PER_MS = 1_000_000
# Upper bound on the number of positions listed in evidence.
MAX_LISTED = 20


class TimelineMissingError(Exception):
    """The timeline file does not exist.

    The exception is internal to this package; the caller decides whether the
    absence is a defect or makes the check not applicable.
    """


def load_manifest(view: protocols.EpisodeView) -> dict[str, Any]:
    """Loads `quality_manifest.json` of an episode.

    Args:
        view: Episode view.

    Returns:
        The manifest, or an empty dict when the file is absent or does not
        hold a JSON object.

    Raises:
        status.DataDefectError: If the file cannot be parsed. The reason code
            is ``FMT_TIMESTAMP_INPUT_MISSING``.
    """
    try:
        data = view.load_json("quality_manifest.json")
    except status.AuditionError:
        return {}
    except ValueError as exc:
        # json.JSONDecodeError is a ValueError.
        raise status.DataDefectError(
            f"cannot parse quality_manifest.json: {exc}",
            reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
            observed={"file": "quality_manifest.json"},
        ) from exc
    return data if isinstance(data, dict) else {}


def declared_timelines(view: protocols.EpisodeView) -> list[str]:
    """Lists the timelines that the conversion output declares or contains.

    The result is the union of the keys of `timelines` in the manifest and
    the `timestamps/*.json` files.

    Args:
        view: Episode view.

    Returns:
        The timeline ids in sorted order.
    """
    ids = set((load_manifest(view).get("timelines") or {}).keys())
    if callable(list_timelines := getattr(view, "list_timelines", None)):
        return sorted(ids.union(list_timelines()))
    # Older views have no public way to enumerate timeline files, so the episode
    # root is probed directly.
    root = getattr(view, "_root", None)
    if root is not None and (root / "timestamps").is_dir():
        ids.update(path.stem for path in (root / "timestamps").glob("*.json"))
    return sorted(ids)


def _defect(
    timeline_id: str, message: str, **observed: Any
) -> status.DataDefectError:
    """Builds a timeline input defect with the given observed values."""
    return status.DataDefectError(
        f"timeline {timeline_id} {message}",
        reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
        observed={"timeline": timeline_id, **observed},
        suggestion="check the converter timeline output (timestamps/{id}.json)",
    )


def load_timeline_ns(
    view: protocols.EpisodeView, timeline_id: str
) -> np.ndarray:
    """Loads `timestamps/<timeline_id>.json` as int64 nanoseconds.

    The values are converted by the declared unit; the origin is kept.

    Args:
        view: Episode view.
        timeline_id: Timeline to load.

    Returns:
        The timestamps in nanoseconds.

    Raises:
        TimelineMissingError: If the file does not exist.
        status.DataDefectError: If the content is corrupt. The reason code is
            ``FMT_TIMESTAMP_INPUT_MISSING``.
    """
    try:
        payload = view.load_timestamps(timeline_id)
    except status.AuditionError as exc:
        raise TimelineMissingError(timeline_id) from exc
    except ValueError as exc:
        # json.JSONDecodeError is a ValueError.
        raise _defect(
            timeline_id, f"has unparseable JSON: {exc}", problem="corrupt_json"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(
        payload.get("timestamp_ns"), list
    ):
        raise _defect(
            timeline_id, "lacks a timestamp_ns list", problem="malformed"
        )
    unit = payload.get("unit", "ns")
    if unit not in UNIT_TO_NS:
        raise _defect(
            timeline_id,
            f"has unsupported time unit {unit!r}",
            problem="bad_unit",
        )
    raw = payload["timestamp_ns"]
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in raw
    ):
        raise _defect(
            timeline_id, "has non-numeric timestamps", problem="non_numeric"
        )
    scale = UNIT_TO_NS[unit]
    if all(isinstance(value, int) for value in raw):
        return np.asarray(raw, dtype=np.int64) * np.int64(scale)
    values = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise _defect(
            timeline_id, "has non-finite timestamps", problem="non_finite"
        )
    return np.rint(values * scale).astype(np.int64)


def require_timeline(
    view: protocols.EpisodeView, timeline_id: str
) -> np.ndarray:
    """Loads a timeline that must exist and must not be empty.

    Args:
        view: Episode view.
        timeline_id: Timeline to load.

    Returns:
        The timestamps in nanoseconds.

    Raises:
        status.DataDefectError: If the timeline is absent, empty or corrupt.
            The reason code is ``FMT_TIMESTAMP_INPUT_MISSING``.
    """
    try:
        stamps = load_timeline_ns(view, timeline_id)
    except TimelineMissingError:
        raise _defect(
            timeline_id,
            "is missing (no such file in timestamps/)",
            problem="missing",
        ) from None
    if stamps.size == 0:
        raise _defect(timeline_id, "is empty", problem="empty")
    return stamps


def monotonic_violations(
    stamps: np.ndarray, *, strict: bool = True
) -> dict[str, Any]:
    """Finds the backward and duplicate timestamps of a timeline.

    A backward step has a negative difference and a duplicate a zero
    difference. Each position is the index of the later of the two frames.

    Args:
        stamps: Timestamps.
        strict: Whether duplicates count as violations.

    Returns:
        A dict with the keys `backward_positions`, `backward_count`,
        `duplicate_positions` and `duplicate_count`. At most `MAX_LISTED`
        positions are listed per kind.
    """
    steps = np.diff(stamps)
    backward = (np.nonzero(steps < 0)[0] + 1).tolist()
    duplicate = (np.nonzero(steps == 0)[0] + 1).tolist() if strict else []
    return {
        "backward_positions": backward[:MAX_LISTED],
        "backward_count": len(backward),
        "duplicate_positions": duplicate[:MAX_LISTED],
        "duplicate_count": len(duplicate),
    }


def require_strictly_increasing(timeline_id: str, stamps: np.ndarray) -> None:
    """Checks the precondition of time alignment: strictly increasing time.

    Args:
        timeline_id: Timeline the timestamps belong to.
        stamps: Timestamps.

    Raises:
        status.DataDefectError: If a timestamp goes backwards or repeats. The
            reason code is ``FMT_TIMESTAMP_NON_MONOTONIC``.
    """
    violations = monotonic_violations(stamps, strict=True)
    if violations["backward_count"] or violations["duplicate_count"]:
        raise status.DataDefectError(
            f"timeline {timeline_id} is not strictly increasing; "
            "cannot align in time",
            reason_code=reasons.FMT_TIMESTAMP_NON_MONOTONIC,
            observed={"violations": {timeline_id: violations}},
            suggestion="first fix the backward/duplicate timestamps reported "
            "by FMT-010",
        )
