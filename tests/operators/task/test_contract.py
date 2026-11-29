# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract tests of the task annotation operators: class metadata."""

from audition.operators.task import task001
from audition.tools import testing


class TestContract:
    def test_metadata_task001(self) -> None:
        operator_class = task001.TaskTextValidityCheck
        assert operator_class.operator_id == "TASK-001"
        assert operator_class.variant_id == "mbdf"
        assert operator_class.version == "0.3.0"
        assert operator_class.supported_formats == ("mbdf",)
        testing.assert_valid_operator(operator_class)
