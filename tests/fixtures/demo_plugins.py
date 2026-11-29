# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Demonstration operator and converter classes for framework tests."""

from typing import Any, ClassVar

from audition import protocols
from audition import reporting
from audition import status


class DemoCheck(protocols.Operator):
    """Post-conversion operator that always passes."""

    operator_id = "FLT-001"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="demo passed",
        )


class DemoMcapCheck(protocols.Operator):
    """Pre-conversion operator for MCAP inputs that always passes."""

    operator_id = "EXT-050"
    variant_id = "mcap-input"
    version = "0.1.0"
    supported_formats = ("mcap",)
    stage = "pre_convert"

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed", verdict="pass", summary="demo passed"
        )


class DemoConverter(protocols.Converter):
    """Converter with class metadata only."""

    converter_id = "demo-to-mbdf"
    source_format = "demo"
    version = "0.1.0"
    emits_mbdf_schema = "0.0.1"
    source_view_api = "demo-view@1"


class DemoPortCheck(DemoCheck):
    """Operator with named ports.

    It declares a required multi-valued port and an optional single-valued
    one. The verdict passes when the ``expect`` parameter is among the bound
    ``pose_signals``, or, without ``expect``, when any signal is bound.
    """

    operator_id = "FLT-003"

    @classmethod
    def ports_spec(cls) -> dict[str, protocols.PortSpec]:
        return {
            "pose_signals": protocols.PortSpec(
                type="signal", multiple=True, description="list of pose signals"
            ),
            "reference": protocols.PortSpec(type="signal", required=False),
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        expect = self.params.get("expect")
        bound = self.ports.inputs.get("pose_signals", [])
        ok = (expect in bound) if expect else bool(bound)
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass" if ok else "fail",
            disposition="accept" if ok else "rework",
            summary=f"port binding check: {bound}",
            observed={"bound": bound},
        )


class BrokenRequirementsCheck(DemoCheck):
    """Faulty operator whose `requirements` raises.

    Used to verify that an exception outside `evaluate` still produces a
    result.
    """

    operator_id = "DEMO-BROKEN-REQ"

    def requirements(self) -> protocols.AssetRequirements:
        raise TypeError("unexpected keyword argument 'primary_video'")


class DemoDatasetDupCheck(protocols.DatasetOperator):
    """Dataset-scope operator that finds a key repeated across episodes.

    The key is ``episode_id`` by default. `map_episode` produces only a small
    feature, `reduce` merges the features into a table as they arrive and
    `finalize` produces the single dataset-level report.

    The other parameters exist only so that tests can inject faults:
    ``raise_inputs`` (`map_episode` raises a technical exception),
    ``insufficient_inputs`` (`map_episode` raises
    `EvidenceInsufficientError`), ``bad_partial_inputs`` (`map_episode`
    returns a partial that cannot be serialised to JSON) and
    ``finalize_raises``.
    """

    operator_id = "DEMO-DS-001"
    variant_id = "mbdf"
    version = "0.1.0"
    supported_formats = ("mbdf",)
    # Partial envelopes received by the main process, recorded at class
    # level so that tests can inspect them.
    reduce_log: ClassVar[list] = []

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "key": {"type": "string", "enum": ["episode_id", "input_id"]},
                "raise_inputs": {"type": "array", "items": {"type": "string"}},
                "insufficient_inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "bad_partial_inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "finalize_raises": {"type": "boolean"},
            },
            "additionalProperties": False,
        }

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        ports: protocols.PortBinding | None = None,
    ):
        super().__init__(params, ports)
        self._groups: dict[str, list[str]] = {}
        self._mapped = 0

    def map_episode(self, ctx: protocols.EvaluationContext) -> dict[str, Any]:
        input_id = ctx.episode.input_id
        if input_id in self.params.get("raise_inputs", []):
            raise RuntimeError(f"demo technical error {input_id}")
        if input_id in self.params.get("insufficient_inputs", []):
            raise status.EvidenceInsufficientError(
                f"demo evidence insufficient {input_id}",
                reason_code="EVIDENCE_INSUFFICIENT",
            )
        if input_id in self.params.get("bad_partial_inputs", []):
            return {"obj": object()}
        assert ctx.view is not None
        key = self.params.get("key", "episode_id")
        return {"key": getattr(ctx.episode, key)}

    def reduce(self, partial: dict[str, Any]) -> None:
        type(self).reduce_log.append(dict(partial))
        if partial["map_status"] != "completed":
            return
        self._mapped += 1
        self._groups.setdefault(partial["data"]["key"], []).append(
            partial["input_id"]
        )

    def finalize(self) -> reporting.OperatorReport:
        if self.params.get("finalize_raises"):
            raise RuntimeError("demo finalize error")
        # Partials arrive in completion order, which varies with
        # concurrency, so the reduced result must not depend on the order.
        duplicates = {
            key: sorted(input_ids)
            for key, input_ids in self._groups.items()
            if len(input_ids) > 1
        }
        if duplicates:
            return reporting.OperatorReport.make(
                execution_status="completed",
                verdict="fail",
                disposition="rework",
                reason_code="DATA_DEFECT",
                summary=f"{len(duplicates)} duplicate groups found",
                failures=[
                    reporting.FailureDescription(
                        summary=f"{key} duplicated",
                        detail=f"{key} appears in {input_ids}",
                        reason_code="DATA_DEFECT",
                        observed={"inputs": input_ids},
                    )
                    for key, input_ids in duplicates.items()
                ],
                observed={"duplicates": duplicates},
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"no duplicates in {self._mapped} inputs",
            observed={"mapped": self._mapped},
        )


class DemoWarnCheck(DemoCheck):
    """Operator that passes with a warning."""

    operator_id = "DEMO-WARN"

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary="passed with warnings",
            warnings=[{"code": "DEMO_WARNING", "message": "demo warning"}],
        )


class DemoRobotOnlyCheck(DemoCheck):
    """Operator that applies to robot data only (gated by `data_kinds`)."""

    operator_id = "DEMO-ROBOT"
    data_kinds = ("robot",)


class DemoRobotOnlyDatasetCheck(DemoDatasetDupCheck):
    """Dataset-scope operator that applies to robot and UMI data only.

    The `data_kinds` gate takes effect in the map stage.
    """

    operator_id = "DEMO-DS-ROBOT"
    data_kinds = ("robot", "umi")


class DemoTimelineCheck(DemoCheck):
    """Operator that requires the ``state`` timeline (native-timeline gate)."""

    operator_id = "DEMO-TIMELINE"

    def requirements(self) -> protocols.AssetRequirements:
        return protocols.AssetRequirements(timelines=("state",))
