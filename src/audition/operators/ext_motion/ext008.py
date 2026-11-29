# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""EXT-008: gripper opening spikes and range violations.

The gripper opening is compared with the physical range the plan declares in
`range_min` and `range_max`. Continuous openings and discrete open/closed
states are handled separately. When no range is declared only the spike
check runs, because a range violation cannot be established. How a spike
should be read depends on the sampling interval, so the report states the
median frame interval of each signal.
"""

import dataclasses
import itertools
from typing import Any

import numpy as np

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.ext_motion import _common
from audition.operators.ext_motion import reasons

_OPERATOR_ID = "EXT-008"
_CONTINUOUS = "continuous"
_DEFAULT_RANGE_TOL = 0.0
_DEFAULT_SATURATION_TOL = 1e-6
_DEFAULT_BINARY_LEVELS = (0.0, 1.0)
_DEFAULT_LEVEL_TOL = 0.05
_DEFAULT_ROBUST_TAU = 8.0
_DEFAULT_SPIKE_RETURN_RATIO = 0.5
_DEFAULT_MIN_SPIKE_STEP = 0.0
_DEFAULT_MIN_SPIKE_TRAVEL_RATIO = 0.01
_DEFAULT_MIN_TOGGLE_INTERVAL_S = 0.1
# A spike needs a step into the frame and a step out of it.
_MIN_SPIKE_FRAMES = 3
_MAX_REPORTED_FRAMES = 50
_MAX_EVIDENCE_RUNS = 10
_MAX_EVIDENCE_FRAMES = 20


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Thresholds taken from the plan parameters.

    Attributes:
        mode: ``continuous``, or any other value for discrete levels.
        range_min: Declared lower bound of the opening, or None.
        range_max: Declared upper bound of the opening, or None.
        range_tol: Tolerance added to both bounds.
        saturation_tol: Distance from a bound within which a frame counts as
            saturated.
        levels: Legal values of a discrete gripper.
        level_tol: Largest distance from a legal level.
        tau: Multiplier of the automatic spike threshold.
        return_ratio: Largest relative two-step displacement of a spike.
        min_toggle_interval_s: Shortest plausible time between two toggles of
            a discrete gripper.
        gate: Whether the range defect mask takes part in gating.
    """

    mode: str
    range_min: float | None
    range_max: float | None
    range_tol: float
    saturation_tol: float
    levels: np.ndarray
    level_tol: float
    tau: float
    return_ratio: float
    min_toggle_interval_s: float
    gate: bool

    @property
    def continuous(self) -> bool:
        """Whether the opening is treated as a continuous quantity."""
        return self.mode == _CONTINUOUS

    @property
    def range_check(self) -> str:
        """Names the configured range or discrete-level check."""
        if not self.continuous:
            return "binary_levels"
        if self.range_min is not None and self.range_max is not None:
            return "two_sided"
        if self.range_min is not None:
            return "minimum_only"
        if self.range_max is not None:
            return "maximum_only"
        return "not_declared"


@dataclasses.dataclass
class _SideResult:
    """Outcome of checking one gripper side.

    Attributes:
        record: Diagnostic entry for the report details.
        masks: The range defect mask followed by the spike audit mask.
        defect: Finding for values outside the declared range or levels.
        review: Finding for spikes or rapid toggling.
    """

    record: dict[str, Any]
    masks: list[reporting.MaskEvidence]
    defect: reporting.FailureDescription | None = None
    review: reporting.FailureDescription | None = None


class GripperSpikeRangeCheck(protocols.Operator):
    """Checks gripper openings against a declared range and for spikes.

    Verdict in ``continuous`` mode:

    * A value outside the declared range, widened by `range_tol`: fail with
      ``EXT_MOTION_GRIPPER_OUT_OF_RANGE`` and a defect mask.
    * The share of frames saturated at a bound is reported only.
    * An out-and-back spike, meaning two consecutive steps that reverse,
      both exceed the spike threshold and return to where they started:
      warn with ``EXT_MOTION_GRIPPER_SPIKE``. The threshold is the robust
      step baseline, but never less than `min_spike_step` or
      `min_spike_travel_ratio` of the gripper travel. A gripper that rests
      most of the time has a baseline of zero, and without the floor every
      settling wiggle or quantisation step would count as a spike.

    Verdict in ``binary`` mode:

    * A value that is not within `level_tol` of one of `binary_levels`: fail
      with ``EXT_MOTION_GRIPPER_INVALID_LEVEL`` and a defect mask.
    * The gripper toggles and toggles back within less than
      `min_toggle_interval_s`: warn with ``EXT_MOTION_GRIPPER_SPIKE``.

    The check passes when neither occurs and is not applicable when none of
    the declared gripper signals exists.

    Plan parameters (see `params_spec`):
        grippers: Mapping from side to gripper signal name.
        dims: Mapping from side to the signal columns to use. All columns
            are used by default.
        mode: ``continuous`` or ``binary``.
        range_min: Declared lower bound in physical units. None disables
            the lower range check.
        range_max: Declared upper bound. None disables the upper range
            check.
        range_tol: Tolerance added to both bounds.
        saturation_tol: Distance from a bound within which a frame counts
            as saturated.
        binary_levels: Legal values in binary mode.
        level_tol: Largest distance from a legal level in binary mode.
        robust_tau: Number of scaled median absolute deviations above the
            median step that defines the automatic spike threshold.
        spike_return_ratio: Largest two-step displacement, relative to the
            first step, that still counts as returning.
        min_spike_step: Absolute lower bound of the spike threshold, in
            gripper units. Raise it to ignore quantisation jitter.
        min_spike_travel_ratio: Lower bound of the spike threshold as a
            share of the gripper travel. The travel is the declared range
            when both bounds are declared, otherwise the widest value range
            observed among the checked sides of the episode. 0 disables the
            floor.
        min_toggle_interval_s: Shortest plausible time between two toggles
            in binary mode.
        gate: Whether the range defect mask takes part in gating.
        timelines: Explicit mapping from signal to timeline id.
        fps: Frame rate used to derive time when no timeline is available.
    """

    operator_id = _OPERATOR_ID
    data_kinds = ("robot", "umi")
    variant_id = "mbdf"
    version = "0.4.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "grippers": {
                    "type": "object",
                    "minProperties": 1,
                    "description": "side → gripper signal name",
                },
                "dims": {"type": "object", "default": {}},
                "mode": {
                    "type": "string",
                    "enum": [_CONTINUOUS, "binary"],
                    "default": _CONTINUOUS,
                },
                "range_min": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": (
                        "Declared range lower bound (physical units); "
                        "None = skip range check"
                    ),
                },
                "range_max": {"type": ["number", "null"], "default": None},
                "range_tol": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_RANGE_TOL,
                },
                "saturation_tol": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_SATURATION_TOL,
                },
                "binary_levels": {
                    "type": "array",
                    "items": {"type": "number"},
                    "default": list(_DEFAULT_BINARY_LEVELS),
                },
                "level_tol": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_LEVEL_TOL,
                },
                "robust_tau": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_ROBUST_TAU,
                },
                "spike_return_ratio": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": _DEFAULT_SPIKE_RETURN_RATIO,
                },
                "min_spike_step": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_MIN_SPIKE_STEP,
                    "description": (
                        "Absolute minimum spike step (gripper units); "
                        "raise for quantization jitter"
                    ),
                },
                "min_spike_travel_ratio": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": _DEFAULT_MIN_SPIKE_TRAVEL_RATIO,
                    "description": (
                        "Minimum spike step as a share of the gripper "
                        "travel (declared range, else the widest observed "
                        "range); 0 disables the floor"
                    ),
                },
                "min_toggle_interval_s": {
                    "type": "number",
                    "minimum": 0,
                    "default": _DEFAULT_MIN_TOGGLE_INTERVAL_S,
                },
                "gate": {"type": "boolean", "default": True},
                "timelines": _common.timelines_spec(),
                "fps": _common.fps_spec(),
            },
            "required": ["grippers"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the gripper signals this instance reads."""
        return protocols.AssetRequirements(
            signals=tuple((self.params.get("grippers") or {}).values())
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks every declared gripper side that exists in the episode.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A pass, warn or fail report with a range mask and a spike mask per
            side, or a not-applicable report when no declared signal exists.

        Raises:
            status.DataDefectError: If the context has no view or a signal
                does not match its declaration.
            status.EvidenceInsufficientError: If a signal holds non-finite
                values or its real time cannot be resolved.
        """
        params = self.params
        view = _common.require_view(ctx)
        grippers = dict(params["grippers"])
        settings = _settings_from(params)
        present = {
            side: name
            for side, name in grippers.items()
            if not _common.missing_signals(view, [name])
        }
        if not present:
            return _common.not_applicable(
                "none of the declared gripper signals exist; "
                "gripper spike/range check not applicable",
                missing_signals=list(grippers.values()),
            )
        tables = {
            side: _common.as_2d(
                _common.load_array(view, name),
                name,
                (params.get("dims") or {}).get(side),
            )
            for side, name in present.items()
        }
        travel, travel_source = _travel(tables, settings)
        spike_floor = max(
            float(params.get("min_spike_step", _DEFAULT_MIN_SPIKE_STEP)),
            travel
            * float(
                params.get(
                    "min_spike_travel_ratio", _DEFAULT_MIN_SPIKE_TRAVEL_RATIO
                )
            ),
        )
        results = [
            _check_side(
                view, side, name, tables[side], params, settings, spike_floor
            )
            for side, name in present.items()
        ]
        records = [result.record for result in results]
        range_declared = (
            settings.range_min is not None or settings.range_max is not None
        )
        defects = [
            result.defect for result in results if result.defect is not None
        ]
        reviews = [
            result.review for result in results if result.review is not None
        ]
        missing = sorted(grippers.keys() - present.keys())
        short = [
            record["side"]
            for record in records
            if record["spike_check"] == "too_short"
        ]
        range_note = (
            " No range declared for continuous grippers."
            if settings.range_check == "not_declared"
            else ""
        )
        if defects:
            fail_summary = (
                f"{len(defects)} gripper side(s) violate the "
                "declared range/levels."
            )
        else:
            fail_summary = (
                f"{len(reviews)} gripper side(s) with spike findings."
            )
        verification = None
        if missing or short:
            gap = (
                f"{len(missing)} gripper side(s) missing and {len(short)} "
                f"side(s) shorter than {_MIN_SPIKE_FRAMES} frames."
            )
            verification = (
                "partial"
                if settings.range_check != "not_declared"
                or len(short) < len(records)
                else "unverified"
            )
            reviews.append(
                _common.failure(
                    "Gripper check coverage incomplete",
                    gap,
                    status.EVIDENCE_INSUFFICIENT,
                    observed={
                        "missing_sides": missing,
                        "too_short_sides": short,
                    },
                )
            )
            fail_summary += f" {gap}"
        return _common.finish(
            failures=defects + reviews,
            verdict_when_failed="fail" if defects else "warn",
            pass_summary=_pass_summary(len(records), settings, range_declared),
            fail_summary=fail_summary + range_note,
            observed={
                record["side"]: {
                    "n_out_of_spec": record["n_out_of_spec"],
                    "n_spike_frames": record["n_spike_frames"],
                }
                for record in records
            },
            thresholds={
                "mode": settings.mode,
                "range_min": settings.range_min,
                "range_max": settings.range_max,
                "range_tol": settings.range_tol,
            },
            masks=[mask for result in results for mask in result.masks],
            details={
                "per_side": records,
                "range_declared": range_declared,
                "range_check": settings.range_check,
                "missing_sides": missing,
                "spike_travel": travel,
                "spike_travel_source": travel_source,
                "spike_floor": spike_floor,
            },
            verification_status=verification,
        )


def _settings_from(params: dict[str, Any]) -> _Settings:
    """Reads the thresholds from the plan parameters."""
    return _Settings(
        mode=params.get("mode", _CONTINUOUS),
        range_min=params.get("range_min"),
        range_max=params.get("range_max"),
        range_tol=float(params.get("range_tol", _DEFAULT_RANGE_TOL)),
        saturation_tol=float(
            params.get("saturation_tol", _DEFAULT_SATURATION_TOL)
        ),
        levels=np.asarray(
            params.get("binary_levels") or list(_DEFAULT_BINARY_LEVELS),
            dtype=np.float64,
        ),
        level_tol=float(params.get("level_tol", _DEFAULT_LEVEL_TOL)),
        tau=float(params.get("robust_tau", _DEFAULT_ROBUST_TAU)),
        return_ratio=float(
            params.get("spike_return_ratio", _DEFAULT_SPIKE_RETURN_RATIO)
        ),
        min_toggle_interval_s=float(
            params.get("min_toggle_interval_s", _DEFAULT_MIN_TOGGLE_INTERVAL_S)
        ),
        gate=bool(params.get("gate", True)),
    )


def _travel(
    tables: dict[str, np.ndarray], settings: _Settings
) -> tuple[float, str]:
    """Returns the gripper travel that scales the spike floor.

    Args:
        tables: Gripper signal of every checked side, shape [T, D].
        settings: Thresholds read from the parameters.

    Returns:
        The travel in gripper units and where it comes from: the declared
        range when both bounds are declared, otherwise the widest value
        range any column of any checked side covers in the episode. The
        sides are taken together because a side that rests for the whole
        episode says nothing about how far the gripper can move.
    """
    if settings.range_min is not None and settings.range_max is not None:
        declared = float(settings.range_max) - float(settings.range_min)
        return max(declared, 0.0), "declared_range"
    observed = [
        float(np.ptp(table, axis=0).max())
        for table in tables.values()
        if table.size
    ]
    return max(observed, default=0.0), "observed_range"


def _pass_summary(
    n_sides: int, settings: _Settings, range_declared: bool
) -> str:
    """Describes a pass without claiming a range that nobody declared."""
    if not settings.continuous:
        return (
            f"{n_sides} gripper side(s) stay on the declared levels; no "
            "rapid toggling detected"
        )
    if range_declared:
        if settings.range_check == "minimum_only":
            bound = "above or at the declared lower bound"
        elif settings.range_check == "maximum_only":
            bound = "below or at the declared upper bound"
        else:
            bound = "within declared range"
        return (
            f"{n_sides} gripper side(s) {bound} within tolerance. "
            "No spikes detected."
        )
    return (
        f"no spikes detected on {n_sides} gripper side(s); no range "
        "declared, so the range was not judged"
    )


def _check_side(
    view: protocols.EpisodeView,
    side: str,
    name: str,
    table: np.ndarray,
    params: dict[str, Any],
    settings: _Settings,
    spike_floor: float,
) -> _SideResult:
    """Checks the range or levels and the spikes of one gripper side.

    Args:
        view: Episode view to read from.
        side: Side label from the `grippers` parameter.
        name: Gripper signal name.
        table: Gripper signal of the side, shape [T, D].
        params: Plan parameters of the operator.
        settings: Thresholds read from the parameters.
        spike_floor: Lower bound of the spike threshold, in gripper units.

    Returns:
        The diagnostic record, both masks and the findings of the side.
    """
    n_frames = table.shape[0]
    times, timeline, _ = _common.resolve_times(view, name, n_frames, params)
    dt = np.diff(times)
    record = {
        "side": side,
        "signal": name,
        "mode": settings.mode,
        "min": float(table.min()),
        "max": float(table.max()),
        "median_dt_s": float(np.median(dt)) if dt.size else None,
    }
    if settings.continuous:
        out_of_spec, spikes, metrics = _continuous_flags(
            table, settings, spike_floor
        )
        record.update(metrics)
    else:
        out_of_spec, spikes = _binary_flags(table, times, settings)
    n_out_of_spec = int(out_of_spec.sum())
    n_spike_frames = int(spikes.sum())
    spike_checked = n_frames >= _MIN_SPIKE_FRAMES
    record.update(
        n_out_of_spec=n_out_of_spec,
        n_spike_frames=n_spike_frames,
        spike_frames=np.where(spikes)[0][:_MAX_REPORTED_FRAMES].tolist(),
        spike_check="checked" if spike_checked else "too_short",
    )
    masks = []
    if settings.range_check != "not_declared":
        masks.append(
            _common.frame_mask(
                _OPERATOR_ID,
                f"{side}:{name}:range",
                timeline,
                out_of_spec,
                usage="defect",
                gate=settings.gate,
            )
        )
    if spike_checked:
        masks.append(
            _common.frame_mask(
                _OPERATOR_ID, f"{side}:{name}:spike", timeline, spikes
            )
        )
    result = _SideResult(record=record, masks=masks)
    if out_of_spec.any():
        result.defect = _out_of_spec_finding(
            side, name, record, out_of_spec, times, settings
        )
    if spikes.any():
        result.review = _common.failure(
            f"{side}-side gripper {name}: {n_spike_frames} frame(s) of "
            "open/close spikes or rapid toggling",
            "adjacent steps reverse and return to the start (continuous) "
            "or open/close toggles too close together (discrete); "
            "depends on the sampling interval; needs review",
            reasons.EXT_MOTION_GRIPPER_SPIKE,
            observed={"n_spike_frames": n_spike_frames},
            evidence={"frames": record["spike_frames"][:_MAX_EVIDENCE_FRAMES]},
            suggestion="Check the video to confirm actual opening/closing",
        )
    return result


def _continuous_flags(
    table: np.ndarray, settings: _Settings, spike_floor: float
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Flags range violations and spikes of a continuous opening.

    Args:
        table: Gripper signal of shape [T, D].
        settings: Thresholds read from the parameters.
        spike_floor: Lower bound of the spike threshold, in gripper units.

    Returns:
        A tuple of the frames outside the declared range, the spike frames
        and the saturation ratios and spike thresholds for the report.
    """
    n_frames = table.shape[0]
    out_of_range = np.zeros(n_frames, dtype=bool)
    metrics: dict[str, Any] = {}
    if settings.range_min is not None:
        lower = float(settings.range_min)
        out_of_range |= np.any(table < lower - settings.range_tol, axis=1)
        metrics["saturated_low_ratio"] = _saturated_ratio(
            table, lower, settings.saturation_tol
        )
    if settings.range_max is not None:
        upper = float(settings.range_max)
        out_of_range |= np.any(table > upper + settings.range_tol, axis=1)
        metrics["saturated_high_ratio"] = _saturated_ratio(
            table, upper, settings.saturation_tol
        )
    spikes = np.zeros(n_frames, dtype=bool)
    thresholds = []
    if n_frames >= _MIN_SPIKE_FRAMES:
        step = np.diff(table, axis=0)
        for column in range(table.shape[1]):
            column_step = step[:, column]
            step_size = np.abs(column_step)
            threshold = max(
                _common.robust_threshold(step_size, settings.tau), spike_floor
            )
            thresholds.append(threshold)
            spikes |= _common.spike_frames(
                step_size,
                column_step[:-1] * column_step[1:],
                np.abs(column_step[:-1] + column_step[1:]),
                threshold,
                settings.return_ratio,
            )
    metrics["spike_threshold_per_dim"] = thresholds
    return out_of_range, spikes, metrics


def _saturated_ratio(table: np.ndarray, bound: float, tol: float) -> float:
    """Returns the share of frames with a column within `tol` of `bound`."""
    return float(np.mean(np.any(np.abs(table - bound) <= tol, axis=1)))


def _binary_flags(
    table: np.ndarray, times: np.ndarray, settings: _Settings
) -> tuple[np.ndarray, np.ndarray]:
    """Flags illegal levels and rapid toggling of a discrete gripper.

    Args:
        table: Gripper signal of shape [T, D].
        times: Time of every frame in seconds.
        settings: Thresholds read from the parameters.

    Returns:
        A tuple of the frames that are not on a legal level and the frames of
        a toggle that is undone within `settings.min_toggle_interval_s`.
    """
    distance = np.abs(table[..., None] - settings.levels[None, None, :])
    off_level = np.any(distance.min(axis=2) > settings.level_tol, axis=1)
    nearest = np.argmin(distance, axis=2)
    spikes = np.zeros(table.shape[0], dtype=bool)
    for column in range(table.shape[1]):
        level = nearest[:, column]
        # Index k means the level changes between frame k and frame k + 1.
        changes = np.where(np.diff(level) != 0)[0]
        for first, second in itertools.pairwise(changes):
            toggled_back = level[first] == level[second + 1]
            interval = times[second + 1] - times[first + 1]
            if interval < settings.min_toggle_interval_s and toggled_back:
                spikes[first + 1 : second + 1] = True
    return off_level, spikes


def _out_of_spec_finding(
    side: str,
    name: str,
    record: dict[str, Any],
    out_of_spec: np.ndarray,
    times: np.ndarray,
    settings: _Settings,
) -> reporting.FailureDescription:
    """Describes the frames outside the declared range or levels.

    Args:
        side: Side label from the `grippers` parameter.
        name: Gripper signal name.
        record: Diagnostic record of the side with its value range.
        out_of_spec: Frames outside the declared range or levels.
        times: Time of every frame in seconds.
        settings: Thresholds read from the parameters.

    Returns:
        The failure description with runs, impact and thresholds.
    """
    n_frames = int(out_of_spec.sum())
    violation_runs = _common.runs_with_time(out_of_spec, times)
    levels = settings.levels.tolist()
    if settings.continuous:
        violation = " outside the declared range"
        declared = (
            f"[{settings.range_min}, {settings.range_max}]"
            f" ± {settings.range_tol}"
        )
        code = reasons.EXT_MOTION_GRIPPER_OUT_OF_RANGE
        thresholds = {
            "range_min": settings.range_min,
            "range_max": settings.range_max,
            "range_tol": settings.range_tol,
        }
    else:
        violation = " not on a declared discrete level"
        declared = f"levels {levels} ± {settings.level_tol}"
        code = reasons.EXT_MOTION_GRIPPER_INVALID_LEVEL
        thresholds = {"levels": levels, "level_tol": settings.level_tol}
    return _common.failure(
        f"{side}-side gripper {name}: {n_frames} frame(s)" + violation,
        f"value range [{record['min']:.4g}, {record['max']:.4g}]; "
        "declared " + declared,
        code,
        observed={
            "n_frames": n_frames,
            "min": record["min"],
            "max": record["max"],
        },
        thresholds=thresholds,
        evidence={"runs": violation_runs[:_MAX_EVIDENCE_RUNS]},
        impact={
            "affected_frames": n_frames,
            "ratio": float(out_of_spec.mean()),
        },
        suggestion=(
            "Check gripper units/normalization and the declared "
            "range; out-of-range frames should not be used as "
            "supervision"
        ),
    )
