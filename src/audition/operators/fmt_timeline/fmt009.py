# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-009: completeness of the inputs of timestamp alignment.

The master stream and every stream that must be aligned to it need a
non-empty timeline. A signal bound to such a timeline through
`meta.signal_specs[*].frame` must have as many frames as the timeline has
timestamps, and the `length` declared in the manifest must match the actual
number of timestamps.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_timeline import _common
from audition.operators.fmt_timeline import reasons


class TimestampAlignmentInputCheck(protocols.Operator):
    """Checks that the streams to be aligned have complete timestamps.

    A timeline of the master stream or of a required stream that is absent,
    empty or unreadable is reported as ``FMT_TIMESTAMP_INPUT_MISSING``; the
    framework treats that code as missing evidence and downgrades it to an
    unverified warning, except when a read actually failed. The check fails
    with ``FMT_TIMESTAMP_LENGTH_MISMATCH`` when the number of timestamps
    differs from the frame count of a bound signal or from the length
    declared in the manifest. Otherwise the check passes. Bound signals that
    cannot be read are only recorded.

    Plan parameters (see `params_spec`):
        master_stream: Timeline id of the stream the others are aligned to.
        required_aligned_streams: Timeline ids of the streams that must be
            aligned to the master stream.
    """

    operator_id = "FMT-009"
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
                "master_stream": {"type": "string"},
                "required_aligned_streams": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
            },
            "required": ["master_stream"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the timelines of the master and the required streams."""
        return protocols.AssetRequirements(timelines=tuple(self._streams()))

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks the timeline of every stream and the signals bound to it.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report with the timestamp count and the bound signals
            of every stream.

        Raises:
            status.DataDefectError: If a timeline is absent, empty or
                corrupt, or a length does not match.
        """
        view = ctx.view
        streams = self._streams()
        declared = _common.load_manifest(view).get("timelines") or {}
        try:
            specs = view.meta.get("signal_specs") or {}
        except (status.AuditionError, ValueError):
            specs = {}
        missing: list[str] = []
        empty: list[str] = []
        mismatches: list[dict[str, Any]] = []
        info: dict[str, dict[str, Any]] = {}
        for timeline_id in streams:
            try:
                stamps = _common.load_timeline_ns(view, timeline_id)
            except _common.TimelineMissingError:
                missing.append(timeline_id)
                continue
            if stamps.size == 0:
                empty.append(timeline_id)
                continue
            entry, stream_mismatches = _inspect_stream(
                view, timeline_id, int(stamps.size), declared, specs
            )
            mismatches.extend(stream_mismatches)
            info[timeline_id] = entry
        if missing or empty:
            raise status.DataDefectError(
                "streams required for alignment lack timestamps: "
                f"missing {missing}, empty {empty}",
                reason_code=reasons.FMT_TIMESTAMP_INPUT_MISSING,
                observed={
                    "missing_streams": missing,
                    "empty_streams": empty,
                    "streams": info,
                },
                thresholds={"master_stream": streams[0], "required": streams},
                suggestion=(
                    "check that the converter writes timestamps/{id}.json "
                    "for the stream"
                ),
            )
        if mismatches:
            raise status.DataDefectError(
                f"timestamp count differs from data frame count: "
                f"{len(mismatches)} mismatches",
                reason_code=reasons.FMT_TIMESTAMP_LENGTH_MISMATCH,
                observed={"length_mismatches": mismatches, "streams": info},
                suggestion=(
                    "timestamps must match data frame by frame; check the "
                    "converter for truncation/dropped frames"
                ),
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=(
                f"alignment inputs complete: {len(streams)} streams have "
                "timestamps matching their data frame counts"
            ),
            observed={"streams": info},
            thresholds={"master_stream": streams[0]},
        )

    def _streams(self) -> list[str]:
        """Returns the master stream followed by the other required ones."""
        master = self.params.get("master_stream", "")
        others = [
            stream
            for stream in self.params.get("required_aligned_streams", [])
            if stream != master
        ]
        return list(dict.fromkeys([master, *others]))


def _inspect_stream(
    view: protocols.EpisodeView,
    timeline_id: str,
    count: int,
    declared: Any,
    specs: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compares the length of a timeline with the manifest and its signals.

    Args:
        view: Episode view.
        timeline_id: Timeline being inspected.
        count: Number of timestamps of the timeline.
        declared: The `timelines` entry of the manifest.
        specs: Signal specifications from the episode metadata.

    Returns:
        An `(entry, mismatches)` pair. The entry records the timestamp count,
        the frame count of every bound signal and the bound signals that
        could not be read. The mismatches describe every length that differs
        from the timestamp count.
    """
    entry: dict[str, Any] = {
        "count": count,
        "bound_signals": {},
        "unreadable_signals": [],
    }
    mismatches: list[dict[str, Any]] = []
    declaration = (
        declared.get(timeline_id) if isinstance(declared, dict) else None
    )
    declared_length = (
        declaration.get("length") if isinstance(declaration, dict) else None
    )
    if isinstance(declared_length, int) and declared_length != count:
        mismatches.append(
            {
                "timeline": timeline_id,
                "manifest_length": declared_length,
                "timestamp_count": count,
            }
        )
    for signal, spec in specs.items():
        if not isinstance(spec, dict) or spec.get("frame") != timeline_id:
            continue
        try:
            frames = view.frame_count(signal)
        except status.AuditionError:
            # A missing signal tensor is an asset-integrity matter for
            # FLT-001. It is only recorded here, not judged.
            entry["unreadable_signals"].append(signal)
            continue
        entry["bound_signals"][signal] = frames
        if frames != count:
            mismatches.append(
                {
                    "timeline": timeline_id,
                    "signal": signal,
                    "signal_frames": frames,
                    "timestamp_count": count,
                }
            )
    return entry, mismatches
