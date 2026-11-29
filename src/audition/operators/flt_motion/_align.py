# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Signal loading and alignment shared by the motion checks.

Signals that are checked together are first brought onto one time axis:

*   When every signal has a usable timeline of its own and the timelines are
    not all the same, the common time window is taken and every signal is
    resampled to the nearest timestamps of the first signal. A timeline is
    usable when it is stored under ``timestamps/<timeline>.json``, has one
    timestamp per sample and is strictly increasing. The signals cannot be
    aligned when their sample counts inside the window differ by more than
    ``length_tolerance_ratio``.
*   Otherwise (one shared timeline, or no timestamps) the signals are aligned
    at the head and truncated to the shortest length. The relative length
    difference is subject to the same tolerance.

The `timeline_id`, `axis_len` and `offset` of the result let a check write
its findings back as a mask on the reference axis.
"""

import dataclasses
from typing import Any

import numpy as np

from audition import dataview
from audition import protocols
from audition import status
from audition.mathutils import lengths
from audition.operators.flt_motion import reasons
from audition.tools import motion_time


@dataclasses.dataclass
class Aligned:
    """Signals aligned onto a common axis.

    Attributes:
        arrays: The aligned signals, all of length `n`; None when the lengths
            differ by more than the tolerance and no alignment was made.
        n: Number of aligned samples.
        ratio: Relative length difference that was compared with the
            tolerance.
        record: Description of the alignment, stored in the report under
            ``details["length_alignment"]``; None when the lengths already
            matched.
        timeline_id: Identifier of the reference axis.
        axis_len: Length of the reference axis.
        offset: Index on the reference axis of the first aligned sample.
    """

    arrays: list[np.ndarray] | None
    n: int
    ratio: float
    record: dict[str, Any] | None
    timeline_id: str
    axis_len: int
    offset: int

    def full_mask(self, mask: np.ndarray) -> np.ndarray:
        """Maps a mask over the aligned samples back onto the reference axis.

        Args:
            mask: Boolean mask over the `n` aligned samples.

        Returns:
            A boolean mask of length `axis_len`. Frames outside the aligned
            range are False.
        """
        full = np.zeros(self.axis_len, dtype=bool)
        aligned_mask = np.asarray(mask, dtype=bool)[: self.n]
        full[self.offset : self.offset + aligned_mask.shape[0]] = aligned_mask
        return full


@dataclasses.dataclass
class MotionSamples:
    """Aligned motion signals together with their time base.

    Attributes:
        aligned: Alignment of the selected signals.
        values: Scaled continuous signals stacked column-wise, shape [n, D].
        dt: Seconds between consecutive samples, shape [n - 1].
        connected: Whether each interval between consecutive samples is free
            of an acquisition gap, shape [n - 1].
        timing: Description of the time base, stored in the report details.
        inferred_scales: Observed per-channel scales, when used.
    """

    aligned: Aligned
    values: np.ndarray
    dt: np.ndarray
    connected: np.ndarray
    timing: dict[str, Any]
    inferred_scales: dict[str, list[float]] = dataclasses.field(
        default_factory=dict
    )

    @property
    def n_steps(self) -> int:
        """Number of aligned samples."""
        return self.aligned.n


def _signal_timeline(
    view: protocols.EpisodeView,
    name: str,
    length: int,
    use_logical_time: bool,
) -> tuple[str | None, np.ndarray | None]:
    """Returns the timeline of a signal and its timestamps when usable.

    Args:
        view: Episode view that holds the signal.
        name: Signal name.
        length: Number of samples of the signal.
        use_logical_time: Whether to take the timeline from the data
            descriptor of the signal instead of the `frame` of its spec.

    Returns:
        A `(timeline_id, timestamps)` pair. `timeline_id` is None when the
        signal declares no timeline. `timestamps` is None when the timeline
        cannot be read, does not have `length` entries or is not strictly
        increasing.
    """
    try:
        if use_logical_time:
            timeline_id = view.describe_data(
                dataview.DataRef("signal", name)
            ).timeline_id
        else:
            timeline_id = view.signal_spec(name).frame
    except Exception:  # noqa: BLE001
        # A view without signal specs has no timeline for the signal.
        return None, None
    if not timeline_id:
        return None, None
    try:
        timestamps = np.asarray(
            view.load_timestamps(timeline_id).get("timestamp_ns") or [],
            dtype=np.int64,
        )
    except Exception:  # noqa: BLE001
        # A missing or corrupt timeline falls back to alignment by index.
        return timeline_id, None
    if timestamps.shape[0] != length or (
        timestamps.shape[0] > 1 and np.any(np.diff(timestamps) <= 0)
    ):
        return timeline_id, None
    return timeline_id, timestamps


def _align_by_time(
    names: list[str],
    arrays: list[np.ndarray],
    sample_counts: dict[str, int],
    timeline_ids: dict[str, str | None],
    timestamps: dict[str, np.ndarray | None],
    tolerance_ratio: float,
) -> Aligned:
    """Resamples every signal to the timestamps of the first one."""
    reference = names[0]
    result = lengths.align_by_timestamps(timestamps, reference, tolerance_ratio)
    if not result["ok"]:
        return Aligned(
            arrays=None,
            n=0,
            ratio=result["ratio"],
            record=None,
            timeline_id=timeline_ids[reference],
            axis_len=sample_counts[reference],
            offset=0,
        )
    reference_index = result["ref_index"]
    record = {
        "mode": "timestamp",
        "reference": reference,
        "lengths": sample_counts,
        "in_window": result["in_window"],
        "window_ns": result["window_ns"],
        "ratio": result["ratio"],
        "tolerance": float(tolerance_ratio),
        "resampled_to": int(reference_index.shape[0]),
    }
    return Aligned(
        arrays=[
            array[result["index"][name]]
            for name, array in zip(names, arrays, strict=True)
        ],
        n=int(reference_index.shape[0]),
        ratio=result["ratio"],
        record=record,
        timeline_id=timeline_ids[reference],
        axis_len=sample_counts[reference],
        offset=int(reference_index[0]) if reference_index.size else 0,
    )


def _align_by_index(
    arrays: list[np.ndarray],
    sample_counts: dict[str, int],
    distinct_timelines: set[str],
    tolerance_ratio: float,
) -> Aligned:
    """Aligns the signals at the head and truncates them to the shortest."""
    common, ratio = lengths.align_lengths(sample_counts, tolerance_ratio)
    if len(distinct_timelines) == 1:
        timeline_id = next(iter(distinct_timelines))
    else:
        timeline_id = "state"
    axis_len = max(sample_counts.values(), default=0)
    if common is None:
        return Aligned(
            arrays=None,
            n=0,
            ratio=ratio,
            record=None,
            timeline_id=timeline_id,
            axis_len=axis_len,
            offset=0,
        )
    record = None
    if len(set(sample_counts.values())) > 1:
        record = {
            "mode": "index",
            **lengths.length_alignment_record(
                sample_counts, ratio, tolerance_ratio, common
            ),
        }
    return Aligned(
        arrays=[array[:common] for array in arrays],
        n=int(common),
        ratio=ratio,
        record=record,
        timeline_id=timeline_id,
        axis_len=axis_len,
        offset=0,
    )


def align_signals(
    view: protocols.EpisodeView,
    names: list[str],
    arrays: list[np.ndarray],
    tolerance_ratio: float,
    *,
    use_logical_time: bool = False,
) -> Aligned:
    """Aligns several signals onto one axis.

    Args:
        view: Episode view that holds the signals and their timelines.
        names: Signal names; the first one is the reference.
        arrays: Signal values, one array per name with samples along axis 0.
        tolerance_ratio: Largest accepted relative difference between the
            sample counts.
        use_logical_time: Whether to look up timelines through the data
            descriptors instead of the signal specs.

    Returns:
        The alignment. Its `arrays` attribute is None when the sample counts
        differ by more than the tolerance.
    """
    sample_counts = {
        name: int(array.shape[0])
        for name, array in zip(names, arrays, strict=True)
    }
    timeline_ids: dict[str, str | None] = {}
    timestamps: dict[str, np.ndarray | None] = {}
    for name, array in zip(names, arrays, strict=True):
        timeline_ids[name], timestamps[name] = _signal_timeline(
            view, name, int(array.shape[0]), use_logical_time
        )
    distinct_timelines = {
        timeline_id for timeline_id in timeline_ids.values() if timeline_id
    }
    if (
        len(names) > 1
        and len(distinct_timelines) > 1
        and all(values is not None for values in timestamps.values())
    ):
        return _align_by_time(
            names,
            arrays,
            sample_counts,
            timeline_ids,
            timestamps,
            tolerance_ratio,
        )
    return _align_by_index(
        arrays, sample_counts, distinct_timelines, tolerance_ratio
    )


def _load_signals(
    view: protocols.EpisodeView | None, names: list[str]
) -> list[np.ndarray]:
    """Loads the named signals as float64 arrays of shape [T, D].

    Args:
        view: Episode view, or None when the context carries none.
        names: Signal names to load.

    Returns:
        One array per name; one-dimensional signals gain a channel axis.

    Raises:
        status.DataDefectError: If there is no view or a signal is absent.
            The reason code is ``MISSING_REQUIRED_ASSET``.
    """
    if view is None:
        raise status.DataDefectError(
            "context has no data view",
            reason_code=status.MISSING_REQUIRED_ASSET,
        )
    available = set(view.list_signals())
    missing = [name for name in names if name not in available]
    if missing:
        raise status.DataDefectError(
            f"required action/joint signals missing: {missing}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"missing_signals": missing},
            impact={"affected_signals": len(missing), "ratio": 1.0},
            suggestion="Check the signal configuration or the converter output",
        )
    arrays = []
    for name in names:
        array = np.asarray(view.load_signal(name).numpy(), dtype=np.float64)
        if array.ndim == 1:
            array = array[:, None]
        arrays.append(array)
    return arrays


def load_motion_samples(
    view: protocols.EpisodeView | None,
    names: list[str],
    params: dict[str, Any],
    *,
    infer_scales: bool = False,
) -> MotionSamples:
    """Loads, aligns and scales the signals of a motion check.

    Args:
        view: Episode view, or None when the context carries none.
        names: Signal names to check together.
        params: Operator parameters. `length_tolerance_ratio`, `time_mode`
            and the keys of `motion_time.TIME_SPEC` are read here.
        infer_scales: Estimate scales when the caller supplied none.

    Returns:
        The aligned samples and their time base.

    Raises:
        status.DataDefectError: If there is no view or a signal is absent
            (``MISSING_REQUIRED_ASSET``), if the signal lengths differ by
            more than the tolerance (``SIGNAL_LENGTH_MISMATCH``), or if the
            aligned sequence is empty (``DATA_DEFECT``).
        status.EvidenceInsufficientError: If the time base or the units
            needed to compare the signals are not declared.
    """
    tolerance_ratio = float(
        params.get(
            "length_tolerance_ratio", lengths.DEFAULT_LENGTH_TOLERANCE_RATIO
        )
    )
    arrays = _load_signals(view, names)
    sample_counts = {
        name: int(array.shape[0])
        for name, array in zip(names, arrays, strict=True)
    }
    aligned = align_signals(
        view,
        names,
        arrays,
        tolerance_ratio,
        use_logical_time=params.get("time_mode", "timestamp") == "timestamp",
    )
    if aligned.arrays is None:
        raise status.DataDefectError(
            f"signal lengths differ: {sample_counts} "
            f"(relative difference {aligned.ratio:.3g} > tolerance "
            f"{tolerance_ratio:g})",
            reason_code=reasons.SIGNAL_LENGTH_MISMATCH,
            observed={
                "lengths": sample_counts,
                "ratio": aligned.ratio,
                "tolerance": tolerance_ratio,
            },
            suggestion="Check signal synchronization and truncation",
        )
    if aligned.n == 0:
        raise status.DataDefectError(
            "signal sequence is empty",
            reason_code=status.DATA_DEFECT,
            observed={"signals": names, "length": 0},
            suggestion="Check data capture and conversion",
        )
    dt, connected, timing = motion_time.motion_intervals(
        view, names, arrays, aligned, params
    )
    inferred_scales = {}
    if infer_scales and not params.get("signal_scales"):
        discrete = set(params.get("discrete_signals") or [])
        inferred_scales = {
            name: motion_time.observed_channel_scales(name, array)
            for name, array in zip(names, aligned.arrays, strict=True)
            if name not in discrete
        }
        params = {**params, "signal_scales": inferred_scales}
    values = motion_time.scaled_motion(view, names, aligned.arrays, params)
    return MotionSamples(
        aligned=aligned,
        values=values,
        dt=dt,
        connected=connected,
        timing=timing,
        inferred_scales=inferred_scales,
    )
