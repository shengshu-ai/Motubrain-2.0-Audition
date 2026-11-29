# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Timeline mapping helper: nearest-neighbour index mapping.

The helper is independent of any source format.

Contract: source and target timestamps are both non-decreasing, as timeline
semantics require. A violation is a data defect.

Rule: every target index maps to the nearest source index. A target whose time
error exceeds the tolerance is recorded as a coverage gap; gaps are closed
intervals on the target axis and consecutive gaps are merged. Matched targets
are merged into intervals ``{"source": [start, end], "target": [start, end]}``.
An interval continues while the source index stays the same or advances by
one, and a new interval starts when the source index jumps.
"""

from collections.abc import Sequence
import itertools

from audition import protocols
from audition import status

# One entry per target index: (target_index, source_index, time_error_ns).
# The source index and the error are None when the source axis is empty.
_Match = tuple[int, int | None, int | None]


def nearest_index_mapping(
    mapping_id: str,
    source_axis: str,
    target_axis: str,
    source_ts_ns: Sequence[int],
    target_ts_ns: Sequence[int],
    *,
    tol_ns: int,
) -> protocols.TimelineMapping:
    """Maps every target timestamp to the nearest source index.

    Args:
        mapping_id: Identifier stored in the returned mapping.
        source_axis: Name of the source timeline.
        target_axis: Name of the target timeline.
        source_ts_ns: Source timestamps in nanoseconds, non-decreasing.
        target_ts_ns: Target timestamps in nanoseconds, non-decreasing.
        tol_ns: Largest accepted time error in nanoseconds. A target whose
            nearest source is further away becomes a coverage gap.

    Returns:
        The mapping with merged intervals, merged coverage gaps and the
        largest time error over all targets, including those in gaps.

    Raises:
        status.DataDefectError: If either timestamp sequence decreases.
    """
    source = [int(timestamp) for timestamp in source_ts_ns]
    target = [int(timestamp) for timestamp in target_ts_ns]
    for name, timestamps in (("source", source), ("target", target)):
        if any(
            later < earlier for earlier, later in itertools.pairwise(timestamps)
        ):
            raise status.DataDefectError(
                f"{name} timestamps are not non-decreasing: {mapping_id} "
                "(timeline semantics)"
            )

    matches = _nearest_matches(source, target)
    max_error = max(
        (error for _, _, error in matches if error is not None), default=0
    )
    return protocols.TimelineMapping(
        mapping_id=mapping_id,
        source_axis=source_axis,
        target_axis=target_axis,
        intervals=_matched_intervals(matches, tol_ns),
        max_time_error_ns=max_error,
        coverage_gaps=_coverage_gaps(matches, tol_ns),
    )


def _nearest_matches(source: list[int], target: list[int]) -> list[_Match]:
    """Returns the nearest source index and time error of every target.

    Both lists are non-decreasing, so the source cursor only moves forward.
    Between two equally near sources the later one is chosen.
    """
    matches: list[_Match] = []
    cursor = 0
    for target_index, timestamp in enumerate(target):
        if not source:
            matches.append((target_index, None, None))
            continue
        while cursor + 1 < len(source):
            next_error = abs(source[cursor + 1] - timestamp)
            if next_error > abs(source[cursor] - timestamp):
                break
            cursor += 1
        matches.append((target_index, cursor, abs(source[cursor] - timestamp)))
    return matches


def _is_gap(source_index: int | None, error: int | None, tol_ns: int) -> bool:
    """Returns whether a target is unmatched or beyond the tolerance."""
    return source_index is None or error > tol_ns


def _coverage_gaps(matches: list[_Match], tol_ns: int) -> list[list[int]]:
    """Merges consecutive gap targets into closed target intervals."""
    gaps: list[list[int]] = []
    for target_index, source_index, error in matches:
        if not _is_gap(source_index, error, tol_ns):
            continue
        if gaps and target_index == gaps[-1][1] + 1:
            gaps[-1][1] = target_index
        else:
            gaps.append([target_index, target_index])
    return gaps


def _matched_intervals(
    matches: list[_Match], tol_ns: int
) -> list[dict[str, list[int]]]:
    """Merges matched targets into source/target interval pairs.

    An interval is extended while the targets are consecutive and the source
    index stays the same or advances by one; otherwise a new interval starts.
    """
    intervals: list[dict[str, list[int]]] = []
    previous_target = previous_source = None
    for target_index, source_index, error in matches:
        if _is_gap(source_index, error, tol_ns):
            previous_target = previous_source = None
            continue
        if (
            intervals
            and previous_target is not None
            and target_index == previous_target + 1
            and source_index in (previous_source, previous_source + 1)
        ):
            intervals[-1]["source"][1] = source_index
            intervals[-1]["target"][1] = target_index
        else:
            intervals.append(
                {
                    "source": [source_index, source_index],
                    "target": [target_index, target_index],
                }
            )
        previous_target, previous_source = target_index, source_index
    return intervals
