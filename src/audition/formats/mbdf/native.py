# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Profile-declared interpretations of frame-aligned native MBDF exports."""

from __future__ import annotations

import copy
import pathlib
from typing import Any

from audition import dataview
from audition import deps
from audition import protocols
from audition import status


def validate(settings: dict[str, Any]) -> None:
    """Validates native bindings before executing the inspection plan."""
    errors = protocols.validate_params_against_spec(
        settings,
        {
            "properties": {
                "action_channels": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string"},
                },
                "state_reference": {"type": "string"},
                "state_fps": {"type": "number", "exclusiveMinimum": 0},
                "video_pts": {"type": "boolean"},
                "intrinsic_model": {"type": "string"},
            },
            "additionalProperties": False,
        },
    )
    if not errors:
        channels = settings.get("action_channels", [])
        if len(channels) != len(set(channels)) or any(
            not name.strip() for name in channels
        ):
            errors.append(
                "action_channels needs distinct, nonempty signal names"
            )
        if ("state_fps" in settings) != bool(settings.get("state_reference")):
            errors.append(
                "declare a finite state_fps and a state_reference together"
            )
    if errors:
        raise status.PlanResolutionError("native_mbdf: " + ", ".join(errors))


def packed_state(state: dict[str, Any], channels: list[str]) -> Any:
    """Concatenates configured channels that share a frame axis."""
    blocks = []
    for name in channels:
        block = state.get(name)
        if block is None or not deps.is_tensor(block) or block.ndim != 2:
            return None
        blocks.append(block)
    if len({len(block) for block in blocks}) != 1:
        return None
    return deps.torch.cat(blocks, dim=1)


def calibration(
    meta: dict, camera: str, intrinsic_model: str | None
) -> dict | None:
    """Reads camera-to-parent metadata and keeps both lens models distinct."""
    entry: object = meta
    for key in ("resolved_config", "camera_calibration", "cameras", camera):
        if not isinstance(entry, dict):
            return None
        entry = entry.get(key)
    if not isinstance(entry, dict):
        return None
    return {
        **copy.deepcopy(entry),
        "intrinsic_model": entry.get("intrinsic_model", intrinsic_model),
        "distortion_model": entry.get("distortion_model", entry.get("model")),
        "image_resolution": copy.deepcopy(entry.get("video_resolution")),
        "source": "meta.json:resolved_config.camera_calibration.cameras",
    }


def presentation_times(path: pathlib.Path, timeline: str) -> list[int]:
    """Reads timestamps in decoder presentation order, preserving gaps."""
    import av

    stamps = []
    try:
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("missing video presentation timestamp")
                stamps.append(
                    round(frame.pts * frame.time_base * 1_000_000_000)
                )
        if not stamps:
            raise ValueError("video contains no decoded frames")
    except (av.error.FFmpegError, ValueError, OSError, IndexError) as exc:
        raise dataview.DataAccessError(
            dataview.DataRef("timeline", timeline), "unreadable", str(exc)
        ) from exc
    return stamps
