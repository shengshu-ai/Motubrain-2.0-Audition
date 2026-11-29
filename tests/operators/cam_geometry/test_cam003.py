# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests for CAM-003 (CameraExtrinsicValidityCheck)."""

from audition.operators.cam_geometry import cam003
from audition.tools import testing


class TestCam003Contract:
    def test_class_metadata(self) -> None:
        assert cam003.CameraExtrinsicValidityCheck.operator_id == "CAM-003"
        assert cam003.CameraExtrinsicValidityCheck.variant_id == "mbdf"
        testing.assert_valid_operator(cam003.CameraExtrinsicValidityCheck)
