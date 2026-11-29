# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FLT-002: video length against a reference signal.

The metadata of the main video must be readable. The reference signal must
be two-dimensional and non-empty, with as many rows as the video has frames.
Up to `n_probe` rows, evenly spaced over the common frame axis, are checked
for finite values.
"""

from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.operators.flt_video import reasons

DEFAULT_REFERENCE_SIGNAL = "endpose_left"
DEFAULT_N_PROBE = 20

_MANIFEST_FILE = "quality_manifest.json"


class VideoLengthMatchCheck(protocols.Operator):
    """Checks that a video and a reference signal cover the same frames.

    The video timeline is ``video_<camera>``. When the reference signal
    declares no timeline, or the same one, the number of video frames must
    equal the number of signal rows. When it declares a different timeline
    (a multi-rate episode), the lengths are not compared; a mapping between
    the two timelines must exist instead. In both cases up to `n_probe`
    evenly spaced rows of the signal are checked for finite values.

    Verdict:
        pass: The lengths match (or a timeline mapping exists) and every
            probed row is finite.
        warn: The signal is on a different timeline than the video and no
            mapping between the two is found.
        fail: The camera is not configured, the video metadata cannot be
            read, the reference signal is missing or not two-dimensional,
            the video or the signal is empty, the lengths differ, or a
            probed row contains non-finite values.

    A missing video file and a missing decoder dependency are not data
    verdicts; they propagate as access errors.

    Plan parameters (see `params_spec`):
        camera: Camera whose video is compared; required.
        reference_signal: Signal key whose row count is compared.
        n_probe: Largest number of rows probed for finite values.
    """

    operator_id = "FLT-002"
    variant_id = "mbdf"
    version = "0.2.0"
    supported_formats = ("mbdf",)

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "required": ["camera"],
            "properties": {
                "reference_signal": {
                    "type": "string",
                    "default": DEFAULT_REFERENCE_SIGNAL,
                },
                "camera": {
                    "type": "string",
                    "minLength": 1,
                },
                "n_probe": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_N_PROBE,
                },
            },
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the reference signal and the camera this instance reads."""
        params = self.params
        reference_signal = params.get(
            "reference_signal", DEFAULT_REFERENCE_SIGNAL
        )
        camera = params.get("camera")
        return protocols.AssetRequirements(
            signals=(reference_signal,),
            cameras=(camera,) if camera else (),
            videos=(),
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Compares the video length with the reference signal.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A passing report, or a warning when the signal is on another
            timeline and no mapping to the video timeline exists.

        Raises:
            ValueError: If `n_probe` is smaller than 1.
            status.DataDefectError: If the camera, the video metadata or the
                reference signal is unusable, the lengths differ, or a
                probed row is not finite.
            dataview.DataAccessError: If the video cannot be accessed.
            status.DependencyMissingError: If the video decoder is not
                installed.
        """
        params = self.params
        reference_signal = params.get(
            "reference_signal", DEFAULT_REFERENCE_SIGNAL
        )
        camera = params.get("camera")
        n_probe = int(params.get("n_probe", DEFAULT_N_PROBE))
        if n_probe < 1:
            raise ValueError(f"n_probe must be >= 1, got {n_probe}")

        view = ctx.view
        if view is None:
            raise status.DataDefectError(
                "no EpisodeView; cannot compare video length",
                reason_code=reasons.VIDEO_METADATA_MISSING,
            )
        if not camera:
            raise status.DataDefectError(
                "camera parameter not configured; cannot locate the video "
                "to compare",
                reason_code=reasons.VIDEO_METADATA_MISSING,
                observed={"camera": camera},
                suggestion="Set camera explicitly in the operator parameters",
            )

        video_info = _load_video_info(view, camera)
        values = _load_reference(view, reference_signal)
        n_video = int(video_info["n_frames"])
        n_reference = int(values.shape[0])
        counts = {
            "reference_signal": reference_signal,
            "camera": camera,
            "n_video": n_video,
            "n_reference": n_reference,
        }

        video_timeline = f"video_{camera}"
        reference_timeline = _reference_timeline(view, reference_signal)
        is_multi_rate = (
            reference_timeline is not None
            and reference_timeline != video_timeline
        )
        if is_multi_rate:
            counts["timeline_video"] = video_timeline
            counts["timeline_reference"] = reference_timeline

        if n_video < 1 or n_reference < 1:
            raise status.DataDefectError(
                "video or reference signal is empty",
                reason_code=reasons.VIDEO_SIGNAL_EMPTY,
                observed=counts,
                impact={"n_video": n_video, "n_reference": n_reference},
                suggestion=(
                    "Check that the capture source and video encoding are valid"
                ),
            )

        if is_multi_rate:
            mapping = _find_mapping(
                view, video_timeline, reference_timeline, camera
            )
            if mapping is None:
                return _missing_mapping_report(
                    counts, video_timeline, reference_timeline
                )
            return _mapped_report(counts, mapping, values, n_probe)
        return _equal_length_report(counts, values, n_probe)


def _load_video_info(
    view: protocols.EpisodeView, camera: str
) -> dict[str, Any]:
    """Reads the video metadata of a camera.

    Args:
        view: Episode view.
        camera: Camera name.

    Returns:
        The metadata reported by the view; `n_frames` is the frame count.

    Raises:
        status.DataDefectError: If the metadata cannot be read for a reason
            other than an access or dependency failure. The reason code is
            ``VIDEO_METADATA_MISSING``.
    """
    try:
        return view.video_info(camera)
    except (status.DependencyMissingError, dataview.DataAccessError):
        # Neither a missing decoder nor an inaccessible file says anything
        # about the data, so both are left to the framework.
        raise
    except status.InfrastructureError as exc:
        raise status.DataDefectError(
            f"camera {camera} video metadata missing or unreadable: {exc}",
            reason_code=reasons.VIDEO_METADATA_MISSING,
            observed={"camera": camera, "error": str(exc)},
            impact={"affected_camera": camera},
            suggestion="Check that the video file exists, or re-encode it",
        ) from exc


def _load_reference(view: protocols.EpisodeView, signal: str) -> np.ndarray:
    """Loads the reference signal as a two-dimensional array.

    Args:
        view: Episode view.
        signal: Reference signal key.

    Returns:
        The signal values of shape [T, D].

    Raises:
        status.DataDefectError: If the signal is absent
            (``MISSING_REQUIRED_ASSET``) or not two-dimensional
            (``SIGNAL_SHAPE_INVALID``).
    """
    if signal not in view.list_signals():
        raise status.DataDefectError(
            f"reference signal missing: {signal}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"reference_signal": signal},
            impact={"missing_signals": [signal]},
            suggestion=(
                "Check that state.pt contains the configured reference signal"
            ),
        )
    values = np.asarray(view.load_signal(signal))
    if values.ndim != 2:
        raise status.DataDefectError(
            f"reference signal {signal} must be 2-D, got shape {values.shape}",
            reason_code=reasons.SIGNAL_SHAPE_INVALID,
            observed={
                "reference_signal": signal,
                "shape": list(values.shape),
            },
            suggestion="Check that the reference signal has shape (T, D)",
        )
    return values


def _load_manifest(view: protocols.EpisodeView) -> dict[str, Any] | None:
    """Returns the quality manifest of the episode when it is a JSON object."""
    if not hasattr(view, "load_json"):
        return None
    try:
        manifest = view.load_json(_MANIFEST_FILE)
    except status.AuditionError:
        return None
    return manifest if isinstance(manifest, dict) else None


def _declared_frame(specs: Any, signal: str) -> str | None:
    """Returns the `frame` a signal spec table declares for a signal."""
    if isinstance(specs, dict) and signal in specs:
        return specs[signal].get("frame") or None
    return None


def _reference_timeline(view: protocols.EpisodeView, signal: str) -> str | None:
    """Returns the timeline the reference signal is sampled on, if declared.

    The signal spec of the view is consulted first, then the `signal_specs`
    table of the episode metadata, then the one of the quality manifest.

    Args:
        view: Episode view.
        signal: Reference signal key.

    Returns:
        The timeline identifier, or None when no source declares one.
    """
    if hasattr(view, "signal_spec"):
        try:
            spec = view.signal_spec(signal)
            if spec is not None and getattr(spec, "frame", None):
                return spec.frame
        except status.AuditionError:
            pass

    if hasattr(view, "meta") and isinstance(view.meta, dict):
        frame = _declared_frame(view.meta.get("signal_specs") or {}, signal)
        if frame:
            return frame

    manifest = _load_manifest(view)
    if manifest is not None:
        frame = _declared_frame(manifest.get("signal_specs") or {}, signal)
        if frame:
            return frame

    return None


def _try_load_mapping(view: protocols.EpisodeView, mapping_id: str) -> Any:
    """Returns a timeline mapping, or None when it cannot be loaded."""
    try:
        return view.load_mapping(mapping_id)
    except status.AuditionError:
        return None


def _declared_mapping_ids(view: protocols.EpisodeView) -> list[str]:
    """Lists the mapping identifiers named by the manifest and the metadata."""
    mapping_ids: list[str] = []
    manifest = _load_manifest(view)
    if manifest is not None and isinstance(manifest.get("mappings"), list):
        mapping_ids.extend(
            item for item in manifest["mappings"] if isinstance(item, str)
        )
    if (
        hasattr(view, "meta")
        and isinstance(view.meta, dict)
        and isinstance(view.meta.get("mappings"), list)
    ):
        mapping_ids.extend(
            item for item in view.meta["mappings"] if isinstance(item, str)
        )
    return mapping_ids


def _find_mapping(
    view: protocols.EpisodeView,
    video_timeline: str,
    reference_timeline: str,
    camera: str,
) -> Any:
    """Finds a mapping between the video and the reference timelines.

    Mappings named after the two timelines (or after the camera) are tried
    first, in both directions. After that, every mapping listed by the
    quality manifest or the episode metadata is accepted when its source and
    target axes are the two timelines.

    Args:
        view: Episode view.
        video_timeline: Timeline identifier of the video.
        reference_timeline: Timeline identifier of the reference signal.
        camera: Camera name, accepted as an alias of the video timeline.

    Returns:
        The mapping, or None when there is none.
    """
    if not hasattr(view, "load_mapping"):
        return None

    conventional_ids = [
        f"{video_timeline}_to_{reference_timeline}",
        f"{reference_timeline}_to_{video_timeline}",
        f"{camera}_to_{reference_timeline}",
        f"{reference_timeline}_to_{camera}",
    ]
    for mapping_id in conventional_ids:
        mapping = _try_load_mapping(view, mapping_id)
        if mapping:
            return mapping

    accepted_axes = [
        {video_timeline, reference_timeline},
        {camera, reference_timeline},
    ]
    for mapping_id in _declared_mapping_ids(view):
        mapping = _try_load_mapping(view, mapping_id)
        if isinstance(mapping, dict):
            axes = {mapping.get("source_axis"), mapping.get("target_axis")}
            if axes in accepted_axes:
                return mapping

    return None


def _probe_rows(n_rows: int, n_probe: int) -> list[int]:
    """Returns at most `n_probe` row indices spread evenly over `n_rows`."""
    if n_rows <= n_probe:
        return list(range(n_rows))
    picked = np.unique(np.linspace(0, n_rows - 1, num=n_probe).astype(int))
    return [int(row) for row in picked]


def _non_finite_rows(
    values: np.ndarray, rows: list[int]
) -> list[dict[str, Any]]:
    """Returns one record for every probed row that is not finite."""
    return [
        {"idx": row, "reason": "reference_nonfinite"}
        for row in rows
        if not np.all(np.isfinite(values[row]))
    ]


def _probe_details(
    values: np.ndarray, n_rows: int, n_probe: int
) -> dict[str, Any]:
    """Probes the signal for non-finite rows.

    Args:
        values: Reference signal values.
        n_rows: Number of leading rows the probes are spread over.
        n_probe: Largest number of rows to probe.

    Returns:
        Report entries: the probed rows, the number of non-finite rows and
        up to ten examples of them.
    """
    rows = _probe_rows(n_rows, n_probe)
    bad = _non_finite_rows(values, rows)
    return {"probed": rows, "n_bad": len(bad), "bad_examples": bad[:10]}


def _non_finite_error(details: dict[str, Any]) -> status.DataDefectError:
    """Builds the error for non-finite values in the probed rows."""
    n_bad = details["n_bad"]
    n_probed = len(details["probed"])
    return status.DataDefectError(
        f"reference signal has non-finite values in sampled rows "
        f"({n_bad}/{n_probed} sampled rows affected)",
        reason_code=reasons.SIGNAL_NON_FINITE,
        observed=details,
        impact={
            "bad_sampled_rows": n_bad,
            "total_probed_rows": n_probed,
        },
        suggestion=(
            "Clean or interpolate NaN / Inf values in the reference signal"
        ),
    )


def _missing_mapping_report(
    counts: dict[str, Any], video_timeline: str, reference_timeline: str
) -> reporting.OperatorReport:
    """Reports that the two timelines differ and no mapping relates them."""
    summary = (
        f"reference signal timeline ({reference_timeline}) differs "
        f"from video timeline ({video_timeline}) and no mapping "
        "was found"
    )
    failure = reporting.FailureDescription(
        summary=summary,
        detail=summary,
        reason_code=reasons.TIMELINE_MISMATCH,
        observed=counts,
        quantification_note=(
            "multi-rate timelines lack a mapping; frame counts "
            "cannot be compared directly"
        ),
        suggestion=(
            "Add a timeline mapping (TimelineMapping) to "
            "quality_manifest or the mappings directory"
        ),
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="warn",
        disposition="warn",
        reason_code=reasons.TIMELINE_MISMATCH,
        summary=summary,
        failures=[failure],
        observed=counts,
        details=counts,
    )


def _mapped_report(
    counts: dict[str, Any], mapping: Any, values: np.ndarray, n_probe: int
) -> reporting.OperatorReport:
    """Judges a signal that is related to the video by a timeline mapping.

    The raw lengths are not compared because the two timelines run at
    different rates; only the probed rows of the signal are checked.

    Args:
        counts: Report entries collected so far.
        mapping: Mapping between the video and the reference timelines.
        values: Reference signal values.
        n_probe: Largest number of rows to probe.

    Returns:
        A passing report.

    Raises:
        status.DataDefectError: If a probed row is not finite. The reason
            code is ``SIGNAL_NON_FINITE``.
    """
    if isinstance(mapping, dict):
        mapping_id = mapping.get("mapping_id")
    else:
        mapping_id = getattr(mapping, "mapping_id", "mapping")
    details = {
        **counts,
        "mapping_id": mapping_id,
        **_probe_details(values, counts["n_reference"], n_probe),
    }
    if details["n_bad"]:
        raise _non_finite_error(details)
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=(
            "video and reference signal aligned via timeline "
            "mapping; sampled finite-value check passed"
        ),
        observed=details,
        details=details,
    )


def _equal_length_report(
    counts: dict[str, Any], values: np.ndarray, n_probe: int
) -> reporting.OperatorReport:
    """Judges a signal that shares the frame axis of the video.

    With a single rate, or without a declared timeline, the video and the
    signal must have the same length.

    Args:
        counts: Report entries collected so far.
        values: Reference signal values.
        n_probe: Largest number of rows to probe.

    Returns:
        A passing report.

    Raises:
        status.DataDefectError: If the lengths differ
            (``VIDEO_SIGNAL_LENGTH_MISMATCH``) or a probed row is not finite
            (``SIGNAL_NON_FINITE``).
    """
    n_video = counts["n_video"]
    n_reference = counts["n_reference"]
    details = {
        **counts,
        **_probe_details(values, min(n_video, n_reference), n_probe),
    }
    if n_video != n_reference:
        raise status.DataDefectError(
            f"video frame count does not match reference signal rows: "
            f"video {n_video} frames, signal {n_reference} rows",
            reason_code=reasons.VIDEO_SIGNAL_LENGTH_MISMATCH,
            observed=details,
            impact={
                "difference": abs(n_video - n_reference),
                "n_video": n_video,
                "n_reference": n_reference,
            },
            suggestion=(
                "Check A/V transcoding and alignment settings, then re-check"
            ),
        )
    if details["n_bad"]:
        raise _non_finite_error(details)
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=(
            "video frame count matches the reference signal; "
            "sampled finite-value check passed"
        ),
        observed=details,
        details=details,
    )
