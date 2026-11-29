# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for CAM-002 (CameraFovCheck)."""

from audition import protocols
from audition.operators.cam_geometry import cam002
from audition.tools import testing


class TestCam002Contract:
    def test_class_metadata(self) -> None:
        assert cam002.CameraFovCheck.operator_id == "CAM-002"
        assert cam002.CameraFovCheck.variant_id == "mbdf"
        testing.assert_valid_operator(cam002.CameraFovCheck)

    def test_requirements_declares_camera_calibration(self) -> None:
        op = cam002.CameraFovCheck({"cameras": ["cam_high"]})
        assert (
            protocols.MODALITY_CAMERA_CALIBRATION
            in op.requirements().modalities
        )
