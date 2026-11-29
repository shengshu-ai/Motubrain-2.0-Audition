# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Adapters for named calibration and instruction fields in episode records."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from audition import status


def calibration(record: Mapping[str, Any], camera: str) -> dict[str, Any]:
    """Reads the episode's pinhole intrinsics and camera-to-parent transform."""
    values = record.get(f"camera_intrinsics/{camera}")
    if values is None:
        return {}
    names = record.get(f"camera_intrinsics_parameter_names/{camera}")
    if not (
        isinstance(values, list)
        and isinstance(names, list)
        and all(isinstance(name, str) for name in names)
        and len(set(names)) == len(names) == len(values)
    ):
        raise status.DataDefectError(
            f"invalid intrinsic parameter names for {camera}"
        )
    params = dict(zip(names, values, strict=True))
    if not {"fx", "fy", "cx", "cy"} <= params.keys():
        return {}
    fields = {
        "source": f"meta/episodes:camera_intrinsics/{camera}",
        "intrinsic_model": record.get(f"camera_model/{camera}"),
        "calibration_resolution": record.get(
            f"camera_calibration_resolution/{camera}"
        ),
        "image_resolution": record.get(f"camera_resolution/{camera}"),
        "image_geometry": record.get("calibration/image_geometry"),
        "resolution_basis": record.get("calibration/resolution_basis"),
        "translation_unit": record.get("calibration/translation_unit"),
        "parent_link": record.get(f"camera_parent_link/{camera}"),
        "optical_axes": record.get("calibration/optical_axes"),
        "distortion_parameter_names": record.get(
            f"camera_distortion_parameter_names/{camera}"
        ),
        "distortion_model": record.get(f"camera_distortion_model/{camera}"),
        "distortion": record.get(f"camera_distortion/{camera}"),
    }
    result = {
        "intrinsic": [
            [params["fx"], 0, params["cx"]],
            [0, params["fy"], params["cy"]],
            [0, 0, 1],
        ],
        "metadata": {k: v for k, v in fields.items() if v is not None},
    }
    parent = record.get(f"camera_parent_frame/{camera}")
    transform = record.get(f"camera_extrinsics/T_{parent}_{camera}")
    if parent and transform is not None:
        layout = record.get("calibration/matrix_layout")
        matrix = np.asarray(transform)
        if matrix.shape == (16,) and layout in ("row-major", "column-major"):
            matrix = matrix.reshape(
                4, 4, order="C" if layout == "row-major" else "F"
            )
        if matrix.shape != (4, 4):
            raise status.DataDefectError(
                f"invalid extrinsic matrix or layout for {camera}"
            )
        result.update(
            extrinsic=matrix.tolist(),
            maps_from=camera,
            maps_to=parent,
            convention=record.get("calibration/transform_convention"),
        )
    return result


def instruction_levels(
    record: Mapping[str, Any], info: Mapping[str, Any]
) -> tuple[dict, str | None]:
    """Reads instruction intervals without merging levels or filling gaps."""
    annotations = info.get("subtask_annotation") or {}
    records = record.get("instruction_segments")
    inclusive = annotations.get("end_frame_inclusive")
    if records is None or not isinstance(inclusive, bool):
        return {}, None
    if not isinstance(records, list):
        raise status.DataDefectError("instruction_segments must be a list")
    levels: dict[str, list] = {}
    for item in records:
        if not isinstance(item, dict) or not isinstance(
            item.get("instruction_key"), str
        ):
            raise status.DataDefectError(
                "instruction segment lacks a level name"
            )
        segment = instruction_interval(item, "instruction", inclusive)
        levels.setdefault(item["instruction_key"], []).append(segment)
    return levels, default_level(levels, annotations.get("default_level"))


def instruction_interval(
    row: Mapping[str, Any], text_column: str, inclusive: bool
) -> dict[str, Any]:
    """Converts source frame bounds to MBDF's inclusive instruction bounds."""
    start, end = row.get("start_frame"), row.get("end_frame")
    if type(start) is not int or type(end) is not int:
        raise status.DataDefectError(
            "instruction segment bounds must be integers"
        )
    end = end if inclusive else end - 1
    return {
        "instruction": row.get(text_column),
        "start_frame": start,
        "end_frame": end,
        **({"frame_count": row["frame_count"]} if "frame_count" in row else {}),
    }


def default_level(levels: Mapping[str, list], default: Any) -> str | None:
    """Resolves the declared default to an exact or unique localized level."""
    if not isinstance(default, str):
        return None
    if default in levels:
        return default
    matches = [key for key in levels if key.startswith(f"{default}_")]
    return matches[0] if len(matches) == 1 else None
