# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-005: segment reference axis and interval validity.

MBDF has no native segment asset, so the check reads a segment JSON file from
the conversion output (`segments.json` by default; when it is absent the
check is not applicable). A record looks like `{"start", "end"}` or
`{"start_frame", "end_frame"}`; the file holds a list of records or
`{"segments": [...]}`. Bounds are rounded to frame numbers. With
`inclusive_end` the end is incremented by one to obtain a half-open interval.
The length of the reference axis is the number of points of
`reference_timeline` when that is given, otherwise `meta.frame_count`,
otherwise the frame count of the first signal.
"""

import itertools
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons


class SegmentIntervalValidityCheck(protocols.Operator):
    """Checks that segment intervals are valid on their reference axis.

    Every segment must be a well-formed, non-reversed interval inside
    `[0, reference length)`, and the segments must not overlap. Empty
    intervals are rejected unless they are allowed.

    The check is not applicable when the segment file is absent. It fails
    with ``FMT_SEGMENT_INTERVAL_INVALID`` when the file cannot be parsed, has
    an unexpected structure or holds an invalid interval. A reference
    timeline that is absent, empty or unreadable is reported as
    ``FMT_TIMESTAMP_INPUT_MISSING``; the framework treats that code as
    missing evidence and downgrades it to an unverified warning, except when
    a read actually failed. When the length of the reference axis cannot be
    determined, the evidence is insufficient and the verdict is a warning.
    Otherwise the check passes.

    Plan parameters (see `params_spec`):
        inclusive_end: Whether the end bound of a record is inclusive.
        allow_empty_interval: Whether an interval of zero length is valid.
        segments_json: Name of the segment file relative to the episode root.
        reference_timeline: Timeline whose number of points is the length of
            the reference axis. When empty, the frame count of the episode is
            used.
    """

    operator_id = "FMT-005"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "inclusive_end": {"type": "boolean", "default": False},
                "allow_empty_interval": {"type": "boolean", "default": False},
                "segments_key": {"type": "string", "default": "segments"},
                "segments_json": {"type": "string", "default": "segments.json"},
                "reference_timeline": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the reference timeline, if one is configured."""
        reference = self.params.get("reference_timeline") or ""
        return protocols.AssetRequirements(
            timelines=(reference,) if reference else ()
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Validates every segment interval against the reference axis.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or a not-applicable report when the segment
            file is absent.

        Raises:
            status.DataDefectError: If the segment file is corrupt or
                malformed, an interval is invalid, or the reference timeline
                cannot be used.
            status.EvidenceInsufficientError: If the length of the reference
                axis cannot be determined.
        """
        view = ctx.view
        name = self.params.get("segments_json") or "segments.json"
        inclusive = bool(self.params.get("inclusive_end", False))
        allow_empty = bool(self.params.get("allow_empty_interval", False))
        try:
            raw = view.load_json(name)
        except status.AuditionError:
            return reporting.OperatorReport.make(
                execution_status="not_applicable",
                reason_code=status.NOT_APPLICABLE,
                summary=(
                    f"conversion output has no segment file {name}; "
                    "segment interval check skipped"
                ),
            )
        except ValueError as exc:
            raise status.DataDefectError(
                f"cannot parse segment file {name}: {exc}",
                reason_code=reasons.FMT_SEGMENT_INTERVAL_INVALID,
                observed={"file": name, "problem": "corrupt_json"},
            ) from exc
        records = (
            raw.get(self.params.get("segments_key", "segments"))
            if isinstance(raw, dict)
            else raw
        )
        if not isinstance(records, list):
            raise status.DataDefectError(
                f"segment file {name} has an invalid structure "
                "(expected a list or a segments list)",
                reason_code=reasons.FMT_SEGMENT_INTERVAL_INVALID,
                observed={"file": name, "problem": "malformed"},
            )
        length, reference = self._reference_length(view)
        thresholds = {
            "inclusive_end": inclusive,
            "allow_empty_interval": allow_empty,
            "reference_length": length,
            "reference": reference,
        }

        invalid = _invalid_intervals(records, length, inclusive, allow_empty)
        if invalid:
            raise status.DataDefectError(
                f"{len(invalid)} invalid segment intervals "
                f"(reference axis length {length})",
                reason_code=reasons.FMT_SEGMENT_INTERVAL_INVALID,
                observed={
                    "invalid": invalid[: _common.MAX_LISTED],
                    "invalid_count": len(invalid),
                    "segment_count": len(records),
                },
                thresholds=thresholds,
                suggestion="check segment bounds against the reference axis "
                "(frame index / timestamp scale)",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"{len(records)} segment intervals lie within reference "
                f"axis [0,{length}) "
                "without overlap"
            ),
            observed={
                "segment_count": len(records),
                "reference_length": length,
            },
            thresholds=thresholds,
        )

    def _reference_length(self, view: protocols.EpisodeView) -> tuple[int, str]:
        """Determines the length of the reference axis and where it is from.

        Args:
            view: Episode view.

        Returns:
            A `(length, source)` pair. The source is `timeline:<id>`,
            `meta.frame_count` or `signal_frames`.

        Raises:
            status.DataDefectError: If the reference timeline is absent,
                empty or corrupt.
            status.EvidenceInsufficientError: If neither the metadata nor a
                readable signal gives a frame count.
        """
        reference = self.params.get("reference_timeline") or ""
        if reference:
            stamps = _common.require_timeline(view, reference)
            return int(stamps.size), f"timeline:{reference}"
        frame_count = view.meta.get("frame_count")
        if (
            isinstance(frame_count, int)
            and not isinstance(frame_count, bool)
            and frame_count >= 0
        ):
            return frame_count, "meta.frame_count"
        try:
            return view.frame_count(), "signal_frames"
        except (status.AuditionError, IndexError) as exc:
            raise status.EvidenceInsufficientError(
                "cannot determine the segment reference axis length "
                "(meta has no frame_count and no readable signal)",
                observed={"reference": "unavailable", "error": str(exc)},
                suggestion="set reference_timeline or fill in meta.frame_count",
            ) from exc


def _bound(record: dict[str, Any], *keys: str) -> int | None:
    """Returns the first present bound rounded to a frame number.

    Args:
        record: Segment record.
        *keys: Candidate keys in order of preference.

    Returns:
        The rounded value of the first key found in the record, or None when
        no key is present or the value is not a number.
    """
    for key in keys:
        if key in record:
            value = record[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return round(float(value))
    return None


def _invalid_intervals(
    records: list[Any], length: int, inclusive: bool, allow_empty: bool
) -> list[dict[str, Any]]:
    """Describes the segment records that are not valid intervals.

    Args:
        records: Segment records in file order.
        length: Length of the reference axis.
        inclusive: Whether the end bound of a record is inclusive.
        allow_empty: Whether an interval of zero length is valid.

    Returns:
        One description per invalid record, with the bounds as a half-open
        interval. Overlaps between otherwise valid intervals come last.
    """
    invalid: list[dict[str, Any]] = []
    spans: list[tuple[int, int, int]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            invalid.append({"index": index, "problem": "malformed"})
            continue
        start = _bound(record, "start", "start_frame")
        raw_end = _bound(record, "end", "end_frame")
        if start is None or raw_end is None:
            invalid.append({"index": index, "problem": "malformed"})
            continue
        # Normalise to the half-open interval [start, end).
        end = raw_end + 1 if inclusive else raw_end
        item = {"index": index, "start": start, "end": end}
        if end < start:
            invalid.append({**item, "problem": "reversed"})
        elif end == start and not allow_empty:
            invalid.append({**item, "problem": "empty"})
        elif start < 0 or end > length:
            invalid.append({**item, "problem": "out_of_range"})
        else:
            spans.append((start, end, index))
    spans.sort()
    for (_, prev_end, prev_index), (start, end, index) in itertools.pairwise(
        spans
    ):
        if start < prev_end:
            invalid.append(
                {
                    "index": index,
                    "start": start,
                    "end": end,
                    "problem": "overlap",
                    "overlaps_with": prev_index,
                }
            )
    return invalid
