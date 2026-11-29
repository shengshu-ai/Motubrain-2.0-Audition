# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Automatic dataset profile derived from the data itself.

Suite plans refer to data by generic names such as `cam_high` or
`endpose_left`. A profile binds those parameters to a concrete dataset.
Writing a profile by hand takes knowledge of both the dataset and the
checks, so this module derives one from a converted episode: it reads which
cameras, timelines and signals exist, uses the semantic kind the converter
attached to each signal, and fills in the parameters of every check it
knows.

A check whose required modality is absent from the dataset, for example a
gripper check on data without a gripper signal, is declared inapplicable
with the reason, instead of being left to fail on a missing asset. The
resulting profile is an ordinary profile dict: it can be dumped, edited and
passed back as a file.

Each check is bound by one rule function, registered by operator id.
"""

from collections.abc import Callable
import dataclasses
from typing import Any

from audition import dataview
from audition.formats import signal_kinds
from audition.formats.mbdf import view as mbdf_view

PROFILE_ID = "auto"
PROFILE_VERSION = "2"

_MAX_REQUIRED_SIGNALS = 16
_VIDEO_TIMELINE_PREFIX = "video_"
_INSTRUCTIONS_FILE = "instructions.json"


@dataclasses.dataclass
class Inventory:
    """What one converted episode contains.

    Attributes:
        signals: Signal name mapped to its declared spec.
        videos: Camera name mapped to the relative video path.
        calibrated_cameras: Cameras that have an intrinsic matrix.
        posed_cameras: Cameras that also have an extrinsic.
        timelines: Ids of all timelines.
        primary_timeline: Timeline that defines the frame count, if any.
        nominal_hz: Declared nominal rate per timeline.
        has_instructions: Whether instruction segments are present.
        signal_shapes: Signal name mapped to its array shape.
        instruction_keys: Source levels retained in the instruction file.
    """

    signals: dict[str, dict[str, Any]]
    videos: dict[str, str]
    calibrated_cameras: list[str]
    posed_cameras: list[str]
    timelines: list[str]
    primary_timeline: str | None
    nominal_hz: dict[str, float]
    has_instructions: bool
    signal_shapes: dict[str, tuple[int, ...]]

    instruction_keys: tuple[str, ...] = ()

    def of_kind(self, *kinds: str) -> list[str]:
        """Returns the signals of the given kinds, in name order."""
        return [
            name
            for name in sorted(self.signals)
            if self.signals[name].get("kind") in kinds
        ]

    def on_timeline(self, names: list[str], timeline: str | None) -> list[str]:
        """Filters signals down to those sampled on one timeline."""
        return [
            name
            for name in names
            if self.signals[name].get("timeline_id") == timeline
        ]

    @property
    def cameras(self) -> list[str]:
        """Cameras that have a video, in name order."""
        return sorted(self.videos)

    @property
    def primary_camera(self) -> str | None:
        """First camera that has a video."""
        return self.cameras[0] if self.cameras else None

    @property
    def poses(self) -> list[str]:
        """Signals storing end-effector positions and rotations."""
        return self.of_kind(signal_kinds.POSE, signal_kinds.POSE_ROT6D)

    @property
    def pose_layout(self) -> str:
        """Common motion layout for checks that take a single layout."""
        kinds = {self.signals[name]["kind"] for name in self.poses}
        if len(kinds) > 1:
            raise InapplicableError(
                "mixed pose layouts require separate configured instances"
            )
        return (
            "xyz_rot6d" if signal_kinds.POSE_ROT6D in kinds else "xyz_quat_xyzw"
        )

    @property
    def motion(self) -> list[str]:
        """Signals that describe motion on the primary timeline.

        Poses, joint positions and state vectors qualify. When none of them
        is sampled on the primary timeline, all of them are returned.
        """
        names = self.of_kind(
            signal_kinds.POSE,
            signal_kinds.JOINT_POSITION,
            signal_kinds.STATE_VECTOR,
        )
        # A named slice and its packed state would count the same joints twice.
        packed_sources = {
            self.signals[name]["source"]
            for name in self.of_kind(signal_kinds.STATE_VECTOR)
            if self.signals[name].get("source")
        }
        names = [
            name
            for name in names
            if not (
                self.signals[name].get("role") == "derived"
                and self.signals[name].get("source") in packed_sources
            )
        ]
        if not names:
            names = self.of_kind(signal_kinds.POSE_ROT6D)
        return self.on_timeline(names, self.primary_timeline) or names


def inspect_episode(view: mbdf_view.MbdfView) -> Inventory:
    """Builds the inventory of a converted episode.

    Args:
        view: View of an MBDF episode.

    Returns:
        The inventory. Signals without a declared kind count as `other`.
    """
    meta = view.meta
    specs = meta.get("signal_specs") or {}
    signals = {
        name: dict(specs.get(name) or {}) for name in view.list_signals()
    }
    cameras = view.list_cameras()
    videos = dict(meta.get("videos") or {})
    if not videos:
        videos = {
            relative.rsplit("/", 1)[-1][: -len(".mp4")]: relative
            for relative in view.list_videos()
        }
    posed = []
    for camera in cameras:
        if view.load_camera(camera).extrinsic is not None:
            posed.append(camera)
    timelines = view.list_timelines()
    primary = meta.get("primary_timeline")
    if primary not in timelines:
        primary = "state" if "state" in timelines else None
    nominal = {
        timeline: float(rate)
        for timeline, rate in (meta.get("nominal_hz") or {}).items()
        if rate
    }
    try:
        instructions = view.load_json(_INSTRUCTIONS_FILE)
    # Absent or unparseable both mean "not usable here".
    except (dataview.DataAccessError, ValueError):
        instructions = None
    has_instructions = instructions is not None
    shapes = {}
    for name in signals:
        shapes[name] = tuple(view.load_signal(name).shape)
    return Inventory(
        signals=signals,
        videos=videos,
        calibrated_cameras=sorted(cameras),
        posed_cameras=sorted(posed),
        timelines=sorted(timelines),
        primary_timeline=primary,
        nominal_hz=nominal,
        has_instructions=has_instructions,
        signal_shapes=shapes,
        instruction_keys=tuple(meta.get("instruction_keys") or ()),
    )


class InapplicableError(Exception):
    """Raised by a rule when the dataset lacks what the check needs."""


_Rule = Callable[[Inventory], dict[str, Any]]
_RULES: dict[str, _Rule] = {}


def _rule(*operator_ids: str) -> Callable[[_Rule], _Rule]:
    """Registers a rule function for the given operator ids."""

    def decorator(function: _Rule) -> _Rule:
        for operator_id in operator_ids:
            _RULES[operator_id] = function
        return function

    return decorator


def build_profile(
    inventory: Inventory, operator_ids: list[str]
) -> dict[str, Any]:
    """Builds a profile for the checks of a plan.

    Args:
        inventory: Inventory of a representative episode.
        operator_ids: Operator ids present in the plan. Rules for other
            checks are not emitted, because a profile may not name a check
            that the plan does not contain.

    Returns:
        A profile dict with `params` and `inapplicable` sections.
    """
    params: dict[str, dict[str, Any]] = {}
    inapplicable: dict[str, str] = {}
    for operator_id in sorted(set(operator_ids)):
        rule = _RULES.get(operator_id)
        if rule is None:
            continue
        try:
            bound = rule(inventory)
        except InapplicableError as exc:
            inapplicable[operator_id] = str(exc)
            continue
        if bound:
            params[operator_id] = bound
    return {
        "profile_id": PROFILE_ID,
        "version": PROFILE_VERSION,
        "description": "Bindings inferred automatically from data content",
        "params": params,
        "inapplicable": inapplicable,
    }


def _require(items: list[str], reason: str) -> list[str]:
    if not items:
        raise InapplicableError(reason)
    return items


def _video_timeline(camera: str) -> str:
    return f"{_VIDEO_TIMELINE_PREFIX}{camera}"


def _reference_signal(inventory: Inventory) -> str:
    """Returns a signal sampled on the primary timeline."""
    on_primary = inventory.on_timeline(
        sorted(inventory.signals), inventory.primary_timeline
    )
    candidates = [n for n in inventory.motion if n in on_primary] or on_primary
    return _require(
        candidates, "dataset has no signal sampled on the primary timeline"
    )[0]


@_rule("FLT-001")
def _required_assets(inventory: Inventory) -> dict[str, Any]:
    signals = inventory.motion or sorted(inventory.signals)
    json_files = [_INSTRUCTIONS_FILE] if inventory.has_instructions else []
    return {
        "required_signals": signals[:_MAX_REQUIRED_SIGNALS],
        "required_cameras": inventory.calibrated_cameras,
        "required_videos": [inventory.videos[c] for c in inventory.cameras],
        "required_json_files": json_files,
    }


@_rule("FLT-002")
def _video_length(inventory: Inventory) -> dict[str, Any]:
    camera = inventory.primary_camera
    if camera is None:
        raise InapplicableError("dataset has no video")
    return {"reference_signal": _reference_signal(inventory), "camera": camera}


@_rule("FLT-004")
def _motion_signals(inventory: Inventory) -> dict[str, Any]:
    signals = _require(
        inventory.motion, "dataset has no motion or state signal"
    )
    state = inventory.signals[signals[0]]
    params: dict[str, Any] = {"signals": signals}
    if (
        len(signals) == 1
        and state.get("kind") == signal_kinds.STATE_VECTOR
        and not state.get("unit")
    ):
        params["infer_signal_scales"] = True
    return params


@_rule("FLT-007")
def _origin_distance(inventory: Inventory) -> dict[str, Any]:
    if inventory.of_kind(signal_kinds.POSE_ROT6D):
        return {"signal": inventory.of_kind(signal_kinds.POSE_ROT6D)[0]}
    if inventory.posed_cameras:
        return {"signal": f"camera.{inventory.posed_cameras[0]}"}
    return {
        "signal": _require(inventory.poses, "dataset has no pose signal")[0]
    }


@_rule("FMT-007")
def _pose_structure(inventory: Inventory) -> dict[str, Any]:
    return {
        "signals": _require(inventory.poses, "dataset has no pose signal"),
        "layout": "rot6d"
        if inventory.pose_layout == "xyz_rot6d"
        else "xyz_quat",
        "quat_order": "xyzw",
    }


@_rule("FMT-009", "FMT-011")
def _master_stream(inventory: Inventory) -> dict[str, Any]:
    if inventory.primary_timeline is None:
        raise InapplicableError("dataset has no timeline")
    return {"master_stream": inventory.primary_timeline}


@_rule("FMT-013")
def _interpolation_inputs(inventory: Inventory) -> dict[str, Any]:
    actions = _require(
        inventory.of_kind(signal_kinds.ACTION), "dataset has no action signal"
    )
    dimensions = sorted(
        {int(inventory.signal_shapes[name][-1]) for name in actions}
    )
    return {"signals": actions, "supported_action_dimensions": dimensions}


@_rule("FMT-014")
def _action_channels(inventory: Inventory) -> dict[str, Any]:
    actions = inventory.of_kind(signal_kinds.ACTION)
    return {"action_keys": _require(actions, "dataset has no action signal")}


@_rule("FMT-018", "CAM-001", "CAM-002", "EXT-062")
def _calibrated_cameras(inventory: Inventory) -> dict[str, Any]:
    cameras = _require(
        inventory.calibrated_cameras, "dataset has no camera calibration"
    )
    return {"cameras": cameras}


@_rule("FMT-019", "CAM-003")
def _posed_cameras(inventory: Inventory) -> dict[str, Any]:
    return {
        "cameras": _require(
            inventory.posed_cameras, "dataset has no camera extrinsics"
        )
    }


@_rule(
    "FMT-022",
    "FMT-023",
    "FMT-024",
    "VID-002",
    "EXT-014",
    "EXT-015",
    "EXT-019",
    "EXT-040",
    "EXT-043",
    "EXT-044",
    "EXT-055",
)
def _video_cameras(inventory: Inventory) -> dict[str, Any]:
    return {"cameras": _require(inventory.cameras, "dataset has no video")}


@_rule("FMT-025", "FMT-026", "FMT-027", "FMT-032")
def _instructions(inventory: Inventory) -> dict[str, Any]:
    if not inventory.has_instructions:
        raise InapplicableError(
            "dataset has no instruction segment annotations"
        )
    return (
        {"instruction_keys": list(inventory.instruction_keys)}
        if inventory.instruction_keys
        else {}
    )


@_rule("FMT-029", "FMT-030", "FMT-031")
def _instruction_intervals(inventory: Inventory) -> dict[str, Any]:
    params = _instructions(inventory)
    if inventory.primary_camera:
        params["reference_camera"] = inventory.primary_camera
    return params


@_rule("EXT-026")
def _sampling_rate(inventory: Inventory) -> dict[str, Any]:
    expected = {
        timeline: rate
        for timeline, rate in inventory.nominal_hz.items()
        if timeline in inventory.timelines
    }
    if not expected:
        raise InapplicableError("dataset declares no nominal sampling rate")
    return {"expected_hz": expected}


@_rule("FMT-012")
def _frame_alignment(inventory: Inventory) -> dict[str, Any]:
    master = inventory.primary_timeline
    followers = [
        _video_timeline(camera)
        for camera in inventory.cameras
        if _video_timeline(camera) in inventory.timelines
        and _video_timeline(camera) != master
    ]
    if not master or master not in inventory.timelines or not followers:
        raise InapplicableError(
            "alignment requires a master and a camera timeline"
        )
    return {
        "master_stream": master,
        "tolerance_ms": dict.fromkeys(followers, 50.0),
    }


@_rule("EXT-027")
def _stream_coverage(inventory: Inventory) -> dict[str, Any]:
    streams = [
        timeline
        for timeline in (
            inventory.primary_timeline,
            *(_video_timeline(camera) for camera in inventory.cameras),
        )
        if timeline in inventory.timelines
    ]
    if len(streams) < 2:
        raise InapplicableError(
            "dataset has only one timeline; no multi-stream coverage to compare"
        )
    return {"streams": streams}


@_rule("EXT-006", "EXT-008")
def _grippers(inventory: Inventory) -> dict[str, Any]:
    grippers = _require(
        inventory.of_kind(signal_kinds.GRIPPER), "dataset has no gripper signal"
    )
    return {"grippers": {name: name for name in grippers}}


@_rule("EXT-007")
def _motion_rates(inventory: Inventory) -> dict[str, Any]:
    joints = inventory.of_kind(signal_kinds.JOINT_POSITION)
    channels = [{"signal": name, "kind": "joint"} for name in joints]
    channels += [
        {"signal": name, "kind": "pose", "layout": "xyz_rot6d"}
        if inventory.signals[name]["kind"] == signal_kinds.POSE_ROT6D
        else {"signal": name, "kind": "pose"}
        for name in inventory.poses
    ]
    if not channels:
        raise InapplicableError("dataset has no joint or pose signal")
    return {"channels": channels, "pose_layout": "xyz_quat_xyzw"}


@_rule("EXT-009")
def _motion_envelope(inventory: Inventory) -> dict[str, Any]:
    return {
        "pose_signals": _require(inventory.poses, "dataset has no pose signal"),
        "pose_layout": inventory.pose_layout,
    }


@_rule("EXT-022")
def _idle_intervals(inventory: Inventory) -> dict[str, Any]:
    signals = inventory.on_timeline(
        inventory.motion, inventory.primary_timeline
    )
    return {
        "signals": _require(signals, "dataset has no motion or state signal"),
        "timeline_id": inventory.primary_timeline,
    }


@_rule("EXT-054")
def _asset_list(inventory: Inventory) -> dict[str, Any]:
    videos = [inventory.videos[camera] for camera in inventory.cameras]
    return {"required_assets": ["meta.json", "state.pt", *videos]}


@_rule("BIZ-XYZ-DISTRIBUTION")
def _position_distribution(inventory: Inventory) -> dict[str, Any]:
    return {"signals": _require(inventory.poses, "dataset has no pose signal")}


@_rule("BIZ-INSTRUCTION-SLICE-MASK")
def _instruction_slices(inventory: Inventory) -> dict[str, Any]:
    if not inventory.has_instructions:
        raise InapplicableError(
            "dataset has no instruction segment annotations"
        )
    return {"reference_signal": _reference_signal(inventory)}
