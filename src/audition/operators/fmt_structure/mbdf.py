# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Checks for the containers, frame axes and source assets of native MBDF."""

import collections
import pathlib
import pickle
from typing import Any, cast

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as mbdf_view
from audition.operators.fmt_structure import reasons
from audition.tools import video_packets


def _episode_view(ctx: protocols.EvaluationContext) -> mbdf_view.MbdfView:
    """Returns the native view selected for these MBDF-only variants."""
    if ctx.view is None:
        raise status.EvidenceInsufficientError("Missing native MBDF view")
    return cast(mbdf_view.MbdfView, ctx.view)


def _passed(summary: str, observed: dict) -> reporting.OperatorReport:
    """Builds a completed report with the evidence used for the verdict."""
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict="pass",
        disposition="accept",
        summary=summary,
        observed=observed,
    )


class SourceMatchCheck(protocols.Operator):
    """Checks the required physical streams and signal inventory."""

    operator_id = "FMT-001"
    variant_id = "mbdf"
    supported_formats = ("mbdf",)
    version = "0.1.0"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted inspection parameters."""
        return {
            "properties": {
                "required_sources": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string"},
                }
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Matches required sources against named streams and signals."""
        view = _episode_view(ctx)
        signals = set()
        for name in view.list_signals():
            data = view.describe_data(dataview.DataRef("signal", name))
            if (
                data.availability == "present"
                and data.shape
                and data.shape[0] > 0
            ):
                signals.add(name)
        files = view.list_videos()
        root = pathlib.Path(view.uri)
        videos = {
            pathlib.Path(f).stem for f in files if (root / f).stat().st_size
        }
        sources = set(videos) | signals
        if videos:
            sources.add("video")
        if signals:
            sources.add("data")
        required = self.params.get("required_sources", ["data"])
        missing = sorted(set(required) - sources)
        observed = {
            "required_sources": required,
            "videos": sorted(videos),
            "signals": sorted(signals),
        }
        if missing:
            raise status.DataDefectError(
                f"Missing required MBDF sources: {missing}",
                reason_code=reasons.FMT_SOURCE_MISSING_REQUIRED,
                observed=observed,
            )
        return _passed("Required MBDF sources are present", observed)


class FrameAxisCheck(protocols.Operator):
    """Compares the leading dimensions of signals on each shared axis."""

    operator_id = "FMT-006"
    variant_id = "mbdf"
    supported_formats = ("mbdf",)
    version = "0.1.0"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted inspection parameters."""
        return {
            "properties": {
                "signals": {
                    "type": "array",
                    "minItems": 2,
                    "items": {"type": "string"},
                }
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Checks lengths within explicitly shared frame axes."""
        view = _episode_view(ctx)
        groups = collections.defaultdict(list)
        if self.params.get("signals"):
            groups["configured"] = self.params["signals"]
        else:
            for name, spec in (view.meta.get("signal_specs") or {}).items():
                if spec.get("timeline_id"):
                    groups[spec["timeline_id"]].append(name)
        lengths = {}
        for axis, names in groups.items():
            if len(set(names)) < 2:
                continue
            sizes = {}
            for name in names:
                descriptor = view.describe_data(
                    dataview.DataRef("signal", name)
                )
                if descriptor.availability != "present":
                    raise status.EvidenceInsufficientError(
                        f"Cannot read signal {name}: {descriptor.reason}"
                    )
                sizes[name] = descriptor.shape[0] if descriptor.shape else None
            lengths[axis] = sizes
            if None in sizes.values() or len(set(sizes.values())) != 1:
                raise status.DataDefectError(
                    f"Signals on {axis} have inconsistent frame dimensions",
                    reason_code=reasons.FMT_SHAPE_LENGTH_MISMATCH,
                    observed={"lengths": lengths},
                )
        if not lengths:
            raise status.EvidenceInsufficientError(
                "No pair of signals declared on a shared frame axis"
            )
        return _passed(
            "Signals on each shared frame axis have equal lengths",
            {"lengths": lengths},
        )


class VideoPacketCheck(protocols.Operator):
    """Checks whole MP4 packet indices, sizes and an optional state axis."""

    operator_id = "FMT-008"
    variant_id = "mbdf"
    supported_formats = ("mbdf",)
    version = "0.1.0"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the accepted inspection parameters."""
        return {
            "properties": {"reference_signal": {"type": "string"}},
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Demuxes every episode video and checks its packet accounting."""
        view = _episode_view(ctx)
        files = view.list_videos()
        if not files:
            return reporting.OperatorReport.make(
                execution_status="not_applicable",
                reason_code=status.NOT_APPLICABLE,
                summary="Episode contains no encoded video",
            )
        signal = self.params.get("reference_signal")
        frames = view.frame_count(signal) if signal else None
        config = {
            "require_size_key": True,
            "verify_payload_sum": True,
            "check_declared_codec": False,
            "frame_count_tolerance": 0,
        }
        results = [
            video_packets.check_video_packets(
                name,
                video_packets.VideoSpan(pathlib.Path(view.uri) / name),
                {},
                frames,
                config,
                axis_label="reference_frames",
            )
            for name in files
        ]
        observed = {
            "videos": results,
            "reference_signal": signal,
            "reference_frames": frames,
        }
        if any(r["problems"] for r in results):
            raise status.DataDefectError(
                "MBDF video packet integrity check failed",
                reason_code=reasons.FMT_VIDEO_PACKET_CORRUPTED,
                observed=observed,
            )
        return _passed(
            "MBDF video packet indices and payload sizes are consistent",
            observed,
        )


class ContainerCheck(protocols.Operator):
    """Parses episode JSON and tensor containers and checks mandatory roots."""

    operator_id = "EXT-050"
    variant_id = "mbdf"
    supported_formats = ("mbdf",)
    version = "0.1.0"

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Reads native episode containers and validates their root types."""
        view = _episode_view(ctx)
        root = pathlib.Path(view.uri)
        # The built-in view can share parsed tensor roots with later checks.
        # Third-party episode views can still supply the raw loader.
        load_pt = (
            view._load_tensor_container
            if isinstance(view, mbdf_view.MbdfView)
            else view.load_pt
        )
        checked = []
        for name in sorted(
            {
                "meta.json",
                "state.pt",
                *(
                    p.name
                    for p in root.iterdir()
                    if p.suffix in (".pt", ".json")
                ),
            }
        ):
            path = root / name
            if not path.is_file():
                raise status.DataDefectError(
                    f"Missing MBDF container {name}",
                    reason_code=status.MISSING_REQUIRED_ASSET,
                )
            try:
                value = (
                    load_pt(name)
                    if path.suffix == ".pt"
                    else view.load_json(name)
                )
            except (
                ValueError,
                RuntimeError,
                EOFError,
                pickle.UnpicklingError,
            ) as exc:
                raise status.DataDefectError(
                    f"Unreadable MBDF container {name}: {exc}",
                    reason_code=status.CONTAINER_CORRUPTED,
                ) from exc
            if name in (
                "meta.json",
                "state.pt",
                "camera.pt",
            ) and not isinstance(value, dict):
                raise status.DataDefectError(
                    f"{name} must hold a mapping",
                    reason_code=status.CONTAINER_CORRUPTED,
                )
            checked.append(name)
        return _passed(
            "MBDF episode containers are readable", {"containers": checked}
        )
