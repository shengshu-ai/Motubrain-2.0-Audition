# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Dataset profiles: binding the fixed checklist of a suite to one dataset.

A suite plan names data generically (`cam_high`, `endpose_left`). A profile
adapts the plan to a concrete dataset. It may rewrite the entries of the
suite, but it can never add, remove or skip one: any key that expresses
removal (see `REMOVAL_KEYS`) and any reference to an instance the suite does
not contain is rejected before the run starts. To check a subset, pass a
subset plan instead.

A profile is a mapping, usually a YAML file. Every section is optional:

    profile_id: my_dataset        # Defaults to the name it was loaded by.
    version: "1"                  # Copied into the report.
    description: free text        # Not interpreted.
    notes: free text              # Not interpreted.
    purpose: training             # Intended use of the data.
    data_kind: robot              # One of robot, ego, umi.
    input:
      source_format: lerobot      # Format assumed when none is given.
    conversion:
      converter_id: lerobot-to-mbdf
      params: {no_video: true}    # Parameters of the converter.
    bindings:
      cameras: [cam_front, cam_wrist]
      primary_camera: cam_front   # Defaults to the first camera.
      signals: {endpose_left: left_arm_pose}
    params:
      FLT-001: {required_signals: [left_arm_pose]}
    required:
      FLT-002: false
    inapplicable:
      EXT-006: the robot has no gripper
    sampling:
      default: {strategy: ratio, ratio: 0.1, seed: 7}
      EXT-040: {strategy: count, count: 20}
    native_mbdf:                 # Applied only to native MBDF inputs.
      state_reference: qpos
      state_fps: 30
      video_pts: true
      intrinsic_model: pinhole
      action_channels: [left, right]  # Packed state and next-state targets.
    data_bindings:
      lerobot:
        signal: {left_arm_pose: observation.state}

The sections mean:

*   `purpose` sets the purpose of the plan, which operators match their
    applicability against.
*   `data_kind` declares the kind of data. An operator that supports only
    other kinds reports not applicable.
*   `input` and `conversion` choose the source format, the converter and
    its parameters. `conversion` requires `input.source_format`. Both are
    ignored in filter mode, which reads the input as it is.
*   `bindings` renames data. `signals` maps a generic signal name to the
    actual one and is applied to every parameter value equal to the generic
    name. `cameras` and `primary_camera` replace the `cameras` and `camera`
    parameters of the instances that already declare them.
*   `params` merges parameters into an instance. Like `required`,
    `inapplicable` and `sampling`, it is keyed by instance id or, when no
    instance has that id, by operator id, which addresses every instance of
    the operator.
*   `required` sets whether the result of an instance is required.
*   `inapplicable` declares that a check does not apply to the dataset and
    gives the reason, a non-empty string. The instance stays in the plan and
    reports not applicable with that reason instead of running.
*   `sampling` selects the inputs an instance runs on. `default` applies to
    every instance. A sampling mapping has the keys in `SAMPLING_KEYS`;
    `strategy` is `all`, `ratio` or `count`.
*   `data_bindings` maps, per input format and per kind of data, a logical
    name to the native field that the data view reads for it.

Priority, highest first: arguments of the call, `params`, `bindings`, the
defaults of the suite.
"""

import copy
import json
import os
import pathlib
import pickle
from typing import Any

import yaml

from audition import deps
from audition import status
from audition.formats import names
from audition.formats.mbdf import native
from audition.quality import plan as plan_lib

ALLOWED_KEYS = frozenset(
    {
        "profile_id",
        "version",
        "description",
        "purpose",
        "data_kind",
        "input",
        "conversion",
        "bindings",
        "params",
        "required",
        "inapplicable",
        "sampling",
        "notes",
        "data_bindings",
        "native_mbdf",
    }
)
# Keys that express the intent to remove or skip suite entries. They are
# always rejected, so that a profile cannot silently narrow a suite.
REMOVAL_KEYS = frozenset(
    {
        "remove",
        "removed",
        "exclude",
        "excluded",
        "skip",
        "skipped",
        "disable",
        "disabled",
        "drop",
        "operators",
        "applicability",
        "only",
        "include",
    }
)
SAMPLING_KEYS = frozenset({"strategy", "ratio", "count", "seed"})

_MAPPING_SECTIONS = (
    "input",
    "conversion",
    "bindings",
    "params",
    "required",
    "inapplicable",
    "sampling",
)
_BINDING_KEYS = frozenset({"cameras", "primary_camera", "signals"})
_SAMPLING_STRATEGIES = ("all", "ratio", "count")

_Overrides = dict[str, dict[str, Any]]


def _load_yaml(path: pathlib.Path, name: str) -> Any:
    """Parses a profile file, reporting read and syntax errors uniformly."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise status.PlanResolutionError(
            f"failed to read profile {name} ({path}): {exc}"
        ) from exc


def bundled_profile_name(bundle: Any, source_format: str) -> str | None:
    """Returns the only suite profile declared for `source_format`.

    Args:
        bundle: Suite bundle whose `profiles` are searched.
        source_format: Detected input format, such as `lerobot` or `mbdf`.

    Returns:
        The profile name when exactly one profile declares that format.
        None when none do, or when more than one does, so the caller keeps
        per-episode inference instead of guessing.
    """
    wanted = names.canonical_format(source_format)
    if not wanted:
        return None
    matches = []
    profiles = getattr(bundle, "profiles", None) or {}
    for name, raw in profiles.items():
        if isinstance(raw, dict):
            data = raw
        elif isinstance(raw, (str, pathlib.Path)):
            data = _load_yaml(pathlib.Path(raw), name)
        else:
            continue
        if not isinstance(data, dict):
            continue
        section = data.get("input")
        declared = (
            section.get("source_format") if isinstance(section, dict) else None
        )
        declared_format = None
        if isinstance(declared, str):
            declared_format = names.canonical_format(declared)
        if declared_format == wanted:
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    return None


def required_cameras(profile: dict[str, Any]) -> set[str]:
    """Returns every camera name a profile writes into operator parameters."""
    found: set[str] = set()
    params = profile.get("params")
    groups = list(params.values()) if isinstance(params, dict) else []
    bindings = profile.get("bindings")
    if isinstance(bindings, dict):
        groups.append(bindings)
    for value in groups:
        if not isinstance(value, dict):
            continue
        cameras = value.get("cameras")
        if not isinstance(cameras, list):
            continue
        found.update(
            camera for camera in cameras if isinstance(camera, str) and camera
        )
    return found


def native_signal_names(profile: dict[str, Any]) -> set[str]:
    """Returns native signal names that identify an MBDF profile.

    LeRobot conversion keeps source names such as ``observation.state`` and
    can reuse the dual-arm camera filenames. Camera names alone would then
    select the native MBDF profile. ``state_reference`` and
    ``required_signals`` are native names conversion does not emit. A
    declared list identifies the profile when it contains any of these
    names. It does not have to contain every required signal; the asset
    check reports the ones that are missing.
    """
    found: set[str] = set()
    native = profile.get("native_mbdf")
    if isinstance(native, dict):
        reference = native.get("state_reference")
        if isinstance(reference, str) and reference:
            found.add(reference)
    params = profile.get("params")
    if isinstance(params, dict):
        for value in params.values():
            if not isinstance(value, dict):
                continue
            required = value.get("required_signals")
            if not isinstance(required, list):
                continue
            found.update(
                signal
                for signal in required
                if isinstance(signal, str) and signal
            )
    return found


def dataset_matches_profile(
    source: str, source_format: str, profile: dict[str, Any]
) -> bool:
    """Returns whether `source` matches the profile's cameras and layout.

    A format match is not enough. The bundled dual-arm profiles name a
    specific camera layout; applying them to a dataset that uses other
    cameras makes those checks fail. An empty camera declaration does not
    match, so the caller keeps per-episode inference. Cameras come from
    metadata, video filenames, or the keys of ``camera.pt``.

    For MBDF, an episode that omits ``signals`` keeps the camera match.
    A declared list matches when it contains any native signal name and no
    LeRobot observation column such as ``observation.state``. A recorded
    ``action`` is a native signal and still matches. A native list that
    omits a required signal still matches, so the asset check can report
    that signal. Unreadable paths and unreadable ``camera.pt`` files do
    not match, so the caller keeps per-episode inference.
    """
    cameras = required_cameras(profile)
    if not cameras:
        return False
    root = pathlib.Path(source)
    if names.canonical_format(source_format) == "mbdf":
        return _mbdf_matches(root, cameras, profile)
    present = _camera_sets(root, source_format)
    return bool(present) and all(cameras <= found for found in present)


def _mbdf_matches(
    root: pathlib.Path, cameras: set[str], profile: dict[str, Any]
) -> bool:
    """Returns whether every MBDF episode matches the profile's cameras."""
    inventory = _mbdf_inventory(root)
    if not inventory:
        return False
    if not all(cameras <= found for found, _signals in inventory):
        return False
    native_names = native_signal_names(profile)
    if not native_names:
        return True
    declared = [signals for _found, signals in inventory if signals is not None]
    if not declared:
        return True
    return all(
        _declared_signals_are_native(signals, native_names)
        for signals in declared
    )


def _is_converted_signal_name(name: str) -> bool:
    """Returns whether `name` is a LeRobot observation column.

    ``action`` is a native MBDF signal, including a recorded action that
    takes precedence over the derived next-state action. Only columns
    copied from LeRobot, such as ``observation.state``, mark a conversion.
    """
    return name.startswith("observation.")


def _declared_signals_are_native(
    declared: set[str], native_names: set[str]
) -> bool:
    """Returns whether a declared list identifies the native layout."""
    if any(_is_converted_signal_name(name) for name in declared):
        return False
    return bool(declared & native_names)


def _camera_sets(root: pathlib.Path, source_format: str) -> list[set[str]]:
    """Returns the camera names of each LeRobot dataset under `root`."""
    if names.canonical_format(source_format) == "lerobot":
        return [_lerobot_cameras(path) for path in _lerobot_roots(root)]
    return []


def _safe_is_file(path: pathlib.Path) -> bool:
    """Returns whether `path` is a file, treating access errors as absence."""
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: pathlib.Path) -> bool:
    """Returns whether `path` is a directory.

    Access errors count as absence.
    """
    try:
        return path.is_dir()
    except OSError:
        return False


def _lerobot_roots(path: pathlib.Path) -> list[pathlib.Path]:
    """Returns dataset roots that declare `meta/info.json`."""
    if _safe_is_file(path):
        for candidate in (path.parent, *path.parent.parents):
            if _safe_is_file(candidate / "meta" / "info.json"):
                return [candidate]
        return []
    if _safe_is_file(path / "meta" / "info.json"):
        return [path]
    if not _safe_is_dir(path):
        return []
    try:
        children = sorted(path.iterdir())
    except OSError:
        return []
    return [
        child
        for child in children
        if _safe_is_dir(child) and _safe_is_file(child / "meta" / "info.json")
    ]


def _lerobot_cameras(root: pathlib.Path) -> set[str]:
    """Returns camera names declared as video features."""
    info = _read_json(root / "meta" / "info.json")
    features = info.get("features") if isinstance(info, dict) else None
    if not isinstance(features, dict):
        return set()
    cameras = set()
    for key, feature in features.items():
        if (
            isinstance(key, str)
            and isinstance(feature, dict)
            and feature.get("dtype") == "video"
        ):
            cameras.add(key.rsplit(".", 1)[-1])
    return cameras


def _mbdf_episodes(root: pathlib.Path) -> list[pathlib.Path]:
    """Returns episode directories under an MBDF root."""
    try:
        is_episode = (root / "meta.json").is_file() or (
            root / "state.pt"
        ).is_file()
    except OSError:
        return []
    if is_episode:
        return [root]
    if not _safe_is_dir(root):
        return []
    episodes = []
    try:
        for dirpath, dirnames, _filenames in os.walk(root):
            episode = pathlib.Path(dirpath)
            try:
                is_episode = (episode / "meta.json").is_file() or (
                    episode / "state.pt"
                ).is_file()
            except OSError:
                dirnames.clear()
                continue
            if is_episode:
                episodes.append(episode)
                dirnames.clear()
    except OSError:
        return episodes
    return episodes


def _mbdf_inventory(
    root: pathlib.Path,
) -> list[tuple[set[str], set[str] | None]]:
    """Returns cameras and declared signals of every MBDF episode.

    Each episode's ``meta.json`` is read once, and ``camera.pt`` is loaded
    only when the metadata and the video filenames name no camera.
    """
    return [
        _mbdf_episode_inventory(episode) for episode in _mbdf_episodes(root)
    ]


def _mbdf_episode_inventory(
    episode: pathlib.Path,
) -> tuple[set[str], set[str] | None]:
    """Returns the cameras and the declared signal list of one episode."""
    meta = _read_json(episode / "meta.json")
    cameras: set[str] = set()
    signals: set[str] | None = None
    if isinstance(meta, dict):
        declared = meta.get("cameras")
        if isinstance(declared, (list, dict)):
            cameras = {
                camera
                for camera in declared
                if isinstance(camera, str) and camera
            }
        declared_signals = meta.get("signals")
        if isinstance(declared_signals, list):
            signals = {
                signal for signal in declared_signals if isinstance(signal, str)
            }
    if not cameras:
        cameras = _video_camera_names(episode)
    if not cameras:
        cameras = _camera_pt_names(episode)
    return cameras, signals


def _video_camera_names(episode: pathlib.Path) -> set[str]:
    """Returns camera names from the MP4 files of one episode."""
    cameras: set[str] = set()
    for directory in (episode / "raw_video", episode):
        if not _safe_is_dir(directory):
            continue
        try:
            cameras.update(path.stem for path in directory.glob("*.mp4"))
        except OSError:
            continue
    return cameras


def _camera_pt_names(episode: pathlib.Path) -> set[str]:
    """Returns camera names stored as keys of ``camera.pt``.

    The tensors are mapped to the meta device, so only the keys are read
    into memory.
    """
    path = episode / "camera.pt"
    if not _safe_is_file(path):
        return set()
    try:
        payload = deps.torch.load(path, weights_only=True, map_location="meta")
    except (
        OSError,
        EOFError,
        RuntimeError,
        ValueError,
        TypeError,
        ImportError,
        pickle.UnpicklingError,
        status.DependencyMissingError,
    ):
        return set()
    if not isinstance(payload, dict):
        return set()
    return {name for name in payload if isinstance(name, str) and name}


def _read_json(path: pathlib.Path) -> Any:
    """Returns parsed JSON, or None when the file is missing or invalid."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def available_profiles(bundle: Any) -> list[str]:
    """Returns the names of the profiles a suite ships, sorted.

    Args:
        bundle: Suite bundle. Entries of its `profiles` that are neither a
            mapping nor a YAML path are not counted.
    """
    profiles = getattr(bundle, "profiles", None) or {}
    return sorted(
        name
        for name, value in profiles.items()
        if isinstance(value, (dict, str, pathlib.Path))
    )


def load_profile(bundle: Any, name: str, *, suite: str) -> dict[str, Any]:
    """Loads a profile by name from a suite, or from a local YAML file.

    Args:
        bundle: Suite bundle whose `profiles` are searched first.
        name: Profile name in the suite. A name that the suite does not
            know is read as the path of a `.yaml` or `.yml` file.
        suite: Suite name, used in messages and in the recorded source.

    Returns:
        A copy of the profile. `profile_id` defaults to `name`, and the
        private key `_source` records where the profile came from.

    Raises:
        status.PlanResolutionError: If the profile is not found, cannot be
            read or is not a mapping.
    """
    profiles = getattr(bundle, "profiles", None) or {}
    raw = profiles.get(name)
    source = f"suite:{suite}"
    if not isinstance(raw, (dict, str, pathlib.Path)):
        raw = None
        path = pathlib.Path(name)
        if path.suffix in (".yaml", ".yml") and path.is_file():
            raw, source = path, f"file:{path}"
    if raw is None:
        raise status.PlanResolutionError(
            f"profile {name} not found in suite {suite}; "
            f"available profiles: {available_profiles(bundle) or '(none)'} "
            "(or pass a local .yaml file path)"
        )
    if isinstance(raw, (str, pathlib.Path)):
        data = _load_yaml(pathlib.Path(raw), name)
    else:
        data = copy.deepcopy(raw)
    if not isinstance(data, dict):
        raise status.PlanResolutionError(
            f"profile {name} must be a mapping (YAML object)"
        )
    data.setdefault("profile_id", name)
    data["_source"] = source
    return data


def _check_structure(profile: dict[str, Any]) -> None:
    """Rejects removal keys, unknown keys and sections of the wrong type."""
    profile_id = profile.get("profile_id")
    if not all(isinstance(key, str) for key in profile):
        raise status.PlanResolutionError("profile keys must be strings")
    removal = sorted(key for key in profile if key in REMOVAL_KEYS)
    if removal:
        raise status.PlanResolutionError(
            f"profile {profile_id} contains {removal}: "
            "profile cannot remove, skip, or reorder suite entries "
            "(may only change params and required; for a subset, pass an "
            "explicit subset plan)"
        )
    unknown = sorted(
        key
        for key in profile
        if key not in ALLOWED_KEYS and not key.startswith("_")
    )
    if unknown:
        raise status.PlanResolutionError(
            f"profile {profile_id} has unknown key {unknown}; "
            f"allowed: {sorted(ALLOWED_KEYS)}"
        )
    for section in _MAPPING_SECTIONS:
        if profile.get(section) is not None and not isinstance(
            profile[section], dict
        ):
            raise status.PlanResolutionError(
                f"profile {profile_id}.{section} must be a mapping"
            )


def _targets(
    plan: plan_lib.InspectionPlan, key: str, *, profile_id: str, section: str
) -> list[plan_lib.PlannedOperator]:
    """Returns the plan instances that a profile key addresses.

    The key is matched against instance ids first and operator ids second.

    Raises:
        status.PlanResolutionError: If nothing matches. A misspelt key must
            not be ignored silently.
    """
    matched = [
        planned for planned in plan.operators if planned.instance_id == key
    ]
    if not matched:
        matched = [
            planned for planned in plan.operators if planned.operator_id == key
        ]
    if not matched:
        raise status.PlanResolutionError(
            f"profile {profile_id}.{section} references an "
            "instance/operator absent from the suite: "
            f"{key} (profile cannot add entries)"
        )
    return matched


def _rename(value: Any, mapping: dict[str, str]) -> Any:
    """Replaces generic signal names in a parameter value.

    A string equal to a generic name is replaced by the actual name. Lists
    are renamed item by item, mappings by key and by value.
    """
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_rename(item, mapping) for item in value]
    if isinstance(value, dict):
        return {
            mapping.get(key, key) if isinstance(key, str) else key: _rename(
                item, mapping
            )
            for key, item in value.items()
        }
    return value


def _apply_bindings(
    plan: plan_lib.InspectionPlan, bindings: dict[str, Any], profile_id: str
) -> None:
    """Applies the camera and signal bindings to the plan parameters."""
    unknown = sorted(set(bindings) - _BINDING_KEYS)
    if unknown:
        raise status.PlanResolutionError(
            f"profile {profile_id}.bindings has unknown key {unknown}; "
            "allowed: cameras / primary_camera / signals"
        )
    cameras = bindings.get("cameras")
    primary = bindings.get("primary_camera")
    if cameras is not None:
        if (
            not isinstance(cameras, list)
            or not cameras
            or not all(isinstance(camera, str) for camera in cameras)
        ):
            raise status.PlanResolutionError(
                f"profile {profile_id}.bindings.cameras must be a "
                "non-empty list of strings"
            )
        primary = primary or cameras[0]
    signals = bindings.get("signals") or {}
    if not isinstance(signals, dict):
        raise status.PlanResolutionError(
            f"profile {profile_id}.bindings.signals must map canonical "
            "names to actual names"
        )
    for planned in plan.operators:
        if signals:
            planned.params = _rename(planned.params, signals)
        # Camera bindings only rewrite instances whose suite parameters
        # already declare `cameras` or `camera`; unrelated operators must
        # not receive parameters they do not know.
        if cameras is not None and isinstance(
            planned.params.get("cameras"), list
        ):
            planned.params["cameras"] = list(cameras)
        if primary is not None and isinstance(
            planned.params.get("camera"), str
        ):
            planned.params["camera"] = primary


def _sampling(spec: Any, profile_id: str, key: str) -> plan_lib.SamplingSpec:
    """Builds a sampling spec from one entry of the `sampling` section."""
    if not isinstance(spec, dict) or set(spec) - SAMPLING_KEYS:
        raise status.PlanResolutionError(
            f"profile {profile_id}.sampling.{key} must be a mapping of "
            f"{sorted(SAMPLING_KEYS)}"
        )
    strategy = spec.get("strategy", "all")
    if strategy not in _SAMPLING_STRATEGIES:
        raise status.PlanResolutionError(
            f"profile {profile_id}.sampling.{key}: unknown sampling "
            f"strategy {strategy}"
        )
    return plan_lib.SamplingSpec(
        strategy=strategy,
        ratio=spec.get("ratio"),
        count=spec.get("count"),
        seed=spec.get("seed", 0),
    )


def _apply_data_kind(
    plan: plan_lib.InspectionPlan, profile: dict[str, Any], profile_id: str
) -> None:
    """Sets the data kind of the plan when the profile declares one."""
    data_kind = profile.get("data_kind")
    if data_kind is None:
        return
    if data_kind not in status.DATA_KINDS:
        raise status.PlanResolutionError(
            f"profile {profile_id}.data_kind invalid: {data_kind!r}; "
            f"allowed {list(status.DATA_KINDS)}"
        )
    plan.data_kind = str(data_kind)


def _apply_conversion(
    plan: plan_lib.InspectionPlan, profile: dict[str, Any], profile_id: str
) -> tuple[str | None, str | None]:
    """Applies the `input` and `conversion` sections to the plan.

    Returns:
        The declared source format and converter id; each may be None.

    Raises:
        status.PlanResolutionError: If a conversion is declared without a
            source format.
    """
    source_format = (profile.get("input") or {}).get("source_format")
    source_format = names.canonical_format(source_format)
    conversion = profile.get("conversion") or {}
    converter_id = conversion.get("converter_id")
    if converter_id is not None:
        converter_id = names.canonical_converter(converter_id)
    converter_params = conversion.get("params") or {}
    if (converter_id or converter_params) and not source_format:
        raise status.PlanResolutionError(
            f"profile {profile_id} declares conversion but lacks "
            "input.source_format"
        )
    if converter_id:
        plan.converters = {**plan.converters, source_format: converter_id}
    if converter_params:
        plan.convert_params = {
            **plan.convert_params,
            source_format: {
                **plan.convert_params.get(source_format, {}),
                **copy.deepcopy(converter_params),
            },
        }
    return source_format, converter_id


def _apply_params(
    plan: plan_lib.InspectionPlan,
    profile: dict[str, Any],
    profile_id: str,
    overrides: _Overrides,
) -> None:
    """Merges the `params` section into the addressed instances."""
    for key, value in (profile.get("params") or {}).items():
        if not isinstance(value, dict):
            raise status.PlanResolutionError(
                f"profile {profile_id}.params.{key} must be a parameter "
                "mapping; "
                "cannot use null/false to remove or disable entries"
            )
        for planned in _targets(
            plan, key, profile_id=profile_id, section="params"
        ):
            planned.params.update(copy.deepcopy(value))
            record = overrides.setdefault(planned.instance_id, {})
            record["params"] = sorted(
                set(record.get("params", [])) | set(value)
            )


def _apply_required(
    plan: plan_lib.InspectionPlan,
    profile: dict[str, Any],
    profile_id: str,
    overrides: _Overrides,
) -> None:
    """Applies the `required` section to the addressed instances."""
    for key, value in (profile.get("required") or {}).items():
        if not isinstance(value, bool):
            raise status.PlanResolutionError(
                f"profile {profile_id}.required.{key} must be true/false"
            )
        for planned in _targets(
            plan, key, profile_id=profile_id, section="required"
        ):
            planned.required = value
            overrides.setdefault(planned.instance_id, {})["required"] = value


def _apply_inapplicable(
    plan: plan_lib.InspectionPlan, profile: dict[str, Any], profile_id: str
) -> dict[str, str]:
    """Marks the instances that the profile declares inapplicable.

    Returns:
        The reason per instance id.
    """
    reasons: dict[str, str] = {}
    for key, reason in (profile.get("inapplicable") or {}).items():
        if not isinstance(reason, str) or not reason.strip():
            raise status.PlanResolutionError(
                f"profile {profile_id}.inapplicable.{key} must give a "
                "reason for inapplicability"
            )
        for planned in _targets(
            plan, key, profile_id=profile_id, section="inapplicable"
        ):
            planned.inapplicable = reason
            reasons[planned.instance_id] = reason
    return reasons


def _apply_sampling(
    plan: plan_lib.InspectionPlan,
    profile: dict[str, Any],
    profile_id: str,
    overrides: _Overrides,
) -> Any:
    """Applies the `sampling` section to the plan.

    Returns:
        The `default` entry of the section as written, or None.
    """
    sampling = dict(profile.get("sampling") or {})
    default = sampling.pop("default", None)
    if default is not None:
        spec = _sampling(default, profile_id, "default")
        for planned in plan.operators:
            planned.sampling = copy.deepcopy(spec)
    for key, value in sampling.items():
        spec = _sampling(value, profile_id, key)
        for planned in _targets(
            plan, key, profile_id=profile_id, section="sampling"
        ):
            planned.sampling = copy.deepcopy(spec)
            overrides.setdefault(planned.instance_id, {})["sampling"] = value
    return default


def _instance_keys(plan: plan_lib.InspectionPlan) -> list[tuple[str, str]]:
    """Returns the instance and operator id of every plan entry, in order."""
    return [
        (planned.instance_id, planned.operator_id) for planned in plan.operators
    ]


def normalize_native_profile(profile: dict[str, Any]) -> None:
    """Validates the native MBDF section of a profile."""
    if "native_mbdf" in profile:
        native.validate(profile["native_mbdf"])


def apply_profile(
    plan: plan_lib.InspectionPlan,
    profile: dict[str, Any],
    *,
    suite: str,
    mode: str = "full",
) -> dict[str, Any]:
    """Applies a profile to a suite plan in place.

    Args:
        plan: Plan of the suite; it is modified.
        profile: Profile mapping, as returned by `load_profile`. It must
            carry a `profile_id`.
        suite: Suite name, recorded in the result.
        mode: Run mode. In `filter` mode the `input` and `conversion`
            sections are not applied, because the input is read as it is.

    Returns:
        The record of the applied profile that goes into the report: its
        identity and source, the declared format and converter, the
        bindings, and per instance the overridden parameters, `required`
        flag, sampling and inapplicability reason.

    Raises:
        status.PlanResolutionError: If the profile contains a removal key,
            an unknown key, a malformed section or a reference to an
            instance that the plan does not contain.
    """
    profile = dict(profile)
    normalize_native_profile(profile)
    _check_structure(profile)
    profile_id = str(profile["profile_id"])
    before = _instance_keys(plan)

    if profile.get("purpose"):
        plan.purpose = str(profile["purpose"])
    _apply_data_kind(plan, profile, profile_id)
    source_format = converter_id = None
    if mode != "filter":
        source_format, converter_id = _apply_conversion(
            plan, profile, profile_id
        )
    plan.data_bindings.update(
        copy.deepcopy(
            names.canonical_format_keys(profile.get("data_bindings") or {})
        )
    )
    _apply_bindings(plan, profile.get("bindings") or {}, profile_id)

    overrides: _Overrides = {}
    _apply_params(plan, profile, profile_id, overrides)
    _apply_required(plan, profile, profile_id, overrides)
    inapplicable = _apply_inapplicable(plan, profile, profile_id)
    sampling_default = _apply_sampling(plan, profile, profile_id, overrides)

    # Invariant: a profile neither adds nor removes plan entries.
    if _instance_keys(plan) != before:
        raise status.PlanResolutionError(
            f"profile {profile_id} changed the suite instance inventory "
            "(add/remove not allowed)"
        )

    return {
        "profile_id": profile_id,
        "version": str(profile.get("version", "")),
        "source": profile.get("_source", ""),
        "suite": suite,
        "purpose": profile.get("purpose"),
        "data_kind": profile.get("data_kind"),
        **(
            {"native_mbdf": copy.deepcopy(profile["native_mbdf"])}
            if "native_mbdf" in profile
            else {}
        ),
        "source_format": source_format,
        "converter_id": converter_id,
        "bindings": copy.deepcopy(profile.get("bindings") or {}),
        "sampling_default": copy.deepcopy(sampling_default),
        "overrides": {key: overrides[key] for key in sorted(overrides)},
        "inapplicable": {
            key: inapplicable[key] for key in sorted(inapplicable)
        },
    }
