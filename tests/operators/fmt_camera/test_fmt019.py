# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-019 (ExtrinsicConstructibilityCheck).

Covers the operator contract, the pass cases, every reason code and the
handling of defective input.
"""

from collections.abc import Callable
import json
import pathlib
from typing import Any

import pytest
import torch

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_camera import fmt019
from audition.tools import testing
from tests.operators.fmt_camera import fmtcamera_helpers as helpers

Op = fmt019.ExtrinsicConstructibilityCheck

ContextHook = Callable[[protocols.EvaluationContext], None]


def run(
    ep: pathlib.Path, ctx_hook: ContextHook | None = None, **params: Any
) -> reporting.OperatorReport:
    params.setdefault("cameras", ["cam_a"])
    ctx = helpers.make_ctx(ep, params)
    if ctx_hook:
        ctx_hook(ctx)
    return Op(params).evaluate(ctx)


def cam(extrinsic: Any) -> dict[str, dict[str, Any]]:
    return {"cam_a": {"intrinsic": helpers.k_tensor(), "extrinsic": extrinsic}}


class TestContract:
    def test_valid_operator(self) -> None:
        testing.assert_valid_operator(Op, {"cameras": ["cam_a"]})
        assert Op.operator_id == "FMT-019"
        assert Op.stage == "post_convert"
        assert Op.supported_formats == ("mbdf",)

    def test_params(self) -> None:
        spec = Op.params_spec()
        assert "cameras" in spec["required"]
        assert spec["properties"]["cameras"]["minItems"] == 1
        assert "default" not in spec["properties"]["cameras"]
        assert spec["properties"]["reference_timeline"]["default"] == "video"
        assert spec["properties"]["allow_broadcast_static"]["default"] is True

    def test_requirements(self) -> None:
        requirements = Op({"cameras": ["cam_a"]}).requirements()
        assert requirements.cameras == ("cam_a",)
        assert protocols.MODALITY_CAMERA_CALIBRATION in requirements.modalities


class TestPass:
    def test_per_frame_on_video_timeline(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(30)))
        helpers.write_timeline(ep, "video_cam_a", 30)
        report = run(ep)
        assert report.verdict == "pass"
        details = report.details["cameras"]["cam_a"]
        assert details["mode"] == "per_frame" and details["target_frames"] == 30
        assert details["reference_timeline_id"] == "video_cam_a"

    def test_static_4x4_broadcast(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4()))
        helpers.write_timeline(ep, "video_cam_a", 30)
        report = run(ep)
        assert report.details["cameras"]["cam_a"]["mode"] == "broadcast_static"

    def test_single_frame_broadcast(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(1)))
        helpers.write_timeline(ep, "video_cam_a", 30)
        assert run(ep).details["cameras"]["cam_a"]["mode"] == "broadcast_static"

    def test_mapped_via_state_timeline(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        # The extrinsics are on the state timeline (10 frames, 100 ms apart)
        # and the video timeline has 30 frames (33 ms apart), so they are
        # built by nearest-timestamp mapping.
        ep = episode(cam(helpers.eye4(10)))
        helpers.write_timeline(ep, "video_cam_a", 30)
        helpers.write_timeline(ep, "state", 10, step_ns=100_000_000)
        report = run(ep)
        details = report.details["cameras"]["cam_a"]
        assert report.verdict == "pass"
        assert (
            details["mode"] == "mapped"
            and details["extrinsic_timeline_id"] == "state"
        )

    def test_mapped_via_manifest_mapping(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(
            cam(helpers.eye4(10)),
            manifest_extra={"mappings": ["video_cam_a_to_tf"]},
        )
        helpers.write_timeline(ep, "video_cam_a", 30)
        helpers.write_timeline(ep, "tf", 10, step_ns=100_000_000)
        (ep / "mappings").mkdir()
        (ep / "mappings" / "video_cam_a_to_tf.json").write_text(
            json.dumps(
                {
                    "mapping_id": "video_cam_a_to_tf",
                    "source_axis": "video_cam_a",
                    "target_axis": "tf",
                    "intervals": [],
                }
            ),
            encoding="utf-8",
        )
        details = run(ep).details["cameras"]["cam_a"]
        assert (
            details["mode"] == "mapped"
            and details["extrinsic_timeline_id"] == "tf"
        )

    def test_custom_reference_timeline(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(20)))
        helpers.write_timeline(ep, "state", 20)
        report = run(ep, reference_timeline="state")
        details = report.details["cameras"]["cam_a"]
        assert details["reference_timeline_id"] == "state"

    def test_video_fallback_to_video_info(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(12)))

        def hook(ctx: protocols.EvaluationContext) -> None:
            ctx.view.video_info = lambda camera: {
                "n_frames": 12,
                "width": 1,
                "height": 1,
            }

        report = run(ep, ctx_hook=hook)
        details = report.details["cameras"]["cam_a"]
        assert details["reference_source"] == "video_info"


class TestFail:
    def test_length_mismatch(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode(cam(helpers.eye4(25)))
        helpers.write_timeline(ep, "video_cam_a", 30)
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        error = exc_info.value
        assert error.reason_code == fmt019.FMT_EXTRINSIC_TIME_MISMATCH
        observed = error.observed["cameras"]["cam_a"]
        assert (
            observed["extrinsic_frames"] == 25
            and observed["target_frames"] == 30
        )

    def test_static_broadcast_disallowed(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4()))
        helpers.write_timeline(ep, "video_cam_a", 30)
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep, allow_broadcast_static=False)
        assert exc_info.value.reason_code == fmt019.FMT_EXTRINSIC_TIME_MISMATCH

    def test_static_equal_one_frame_ok_even_without_broadcast(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(1)))
        helpers.write_timeline(ep, "video_cam_a", 1)
        assert run(ep, allow_broadcast_static=False).verdict == "pass"

    def test_mapped_timeline_disjoint(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(10)))
        helpers.write_timeline(ep, "video_cam_a", 30)
        helpers.write_timeline(ep, "state", 10, t0_ns=10**12)
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == fmt019.FMT_EXTRINSIC_TIME_MISMATCH

    @pytest.mark.parametrize(
        "bad",
        [
            torch.zeros(3, 4),
            torch.zeros(5, 4, 3),
            torch.zeros(16),
            torch.zeros(0, 4, 4),
        ],
    )
    def test_invalid_shape(
        self, episode: helpers.EpisodeBuilder, bad: torch.Tensor
    ) -> None:
        ep = episode(cam(bad))
        helpers.write_timeline(ep, "video_cam_a", 5)
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == fmt019.FMT_EXTRINSIC_INVALID_SHAPE

    def test_missing_extrinsic(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode({"cam_a": {"intrinsic": helpers.k_tensor()}})
        helpers.write_timeline(ep, "video_cam_a", 5)
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET

    def test_missing_camera(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode(cam(helpers.eye4()))
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep, cameras=["cam_z"])
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET


class TestReview:
    def test_reference_unavailable(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(5)))

        def hook(ctx: protocols.EvaluationContext) -> None:
            def boom(camera: str) -> dict[str, Any]:
                raise status.InfrastructureError("no video")

            ctx.view.video_info = boom

        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            run(ep, ctx_hook=hook)
        assert (
            exc_info.value.reason_code
            == fmt019.FMT_REFERENCE_TIMELINE_UNAVAILABLE
        )

    def test_custom_reference_missing(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(5)))
        with pytest.raises(status.EvidenceInsufficientError) as exc_info:
            run(ep, reference_timeline="nope")
        assert (
            exc_info.value.reason_code
            == fmt019.FMT_REFERENCE_TIMELINE_UNAVAILABLE
        )


class TestDefectiveInput:
    def test_view_none(self) -> None:
        with pytest.raises(status.InfrastructureError):
            Op({"cameras": ["cam_a"]}).evaluate(
                protocols.EvaluationContext(params={"cameras": ["cam_a"]})
            )

    def test_dependency_missing_propagates(
        self, episode: helpers.EpisodeBuilder
    ) -> None:
        ep = episode(cam(helpers.eye4(5)))

        def hook(ctx: protocols.EvaluationContext) -> None:
            def boom(camera: str) -> dict[str, Any]:
                raise status.DependencyMissingError("av missing")

            ctx.view.video_info = boom

        with pytest.raises(status.DependencyMissingError):
            run(ep, ctx_hook=hook)

    @pytest.mark.parametrize(
        "content",
        ["{bad", '{"timestamp_ns": "x"}', "[]", '{"timestamp_ns": [1, null]}'],
    )
    def test_corrupt_timeline(
        self, episode: helpers.EpisodeBuilder, content: str
    ) -> None:
        ep = episode(cam(helpers.eye4(5)))
        (ep / "timestamps").mkdir()
        (ep / "timestamps" / "video_cam_a.json").write_text(
            content, encoding="utf-8"
        )
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert (
            exc_info.value.reason_code
            == fmt019.FMT_REFERENCE_TIMELINE_UNAVAILABLE
        )

    def test_camera_pt_corrupted(self, episode: helpers.EpisodeBuilder) -> None:
        ep = episode(cam(helpers.eye4(5)))
        (ep / "camera.pt").write_bytes(b"garbage")
        with pytest.raises(status.DataDefectError) as exc_info:
            run(ep)
        assert exc_info.value.reason_code == status.MISSING_REQUIRED_ASSET
