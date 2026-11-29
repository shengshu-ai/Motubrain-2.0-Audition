# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Inspection plans: what a run checks, independent of what is installed.

An `InspectionPlan` lists operator instances explicitly, together with their
parameters, ordering constraints, sampling and applicability. The module also
validates the plan structure and serialises plans to and from YAML.
`SuiteBundle` packages ready-made plans and profiles for distribution.
"""

import dataclasses
import pathlib
import random
from typing import Any, Self

import yaml

from audition import protocols
from audition import status

_ON_FAIL_POLICIES = ("fail", "warn")


class PlanStructureError(status.AuditionError):
    """The plan structure is invalid.

    Raised for an empty operator list, duplicate instance ids, references to
    unknown instances and dependency cycles.
    """


@dataclasses.dataclass
class Applicability:
    """Restricts an operator instance to some purposes and input formats.

    Attributes:
        purposes: Plan purposes the instance applies to; empty means any.
        formats: Input formats the instance applies to; empty means any.
    """

    purposes: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()

    def applies(self, *, purpose: str, fmt: str) -> bool:
        """Returns whether the instance applies to a purpose and a format."""
        if self.purposes and purpose not in self.purposes:
            return False
        return not (self.formats and fmt not in self.formats)


@dataclasses.dataclass
class SamplingSpec:
    """Selects the inputs an operator instance is run on.

    Attributes:
        strategy: ``all``, ``ratio`` or ``count``.
        ratio: Fraction of the inputs to select for the ``ratio`` strategy.
        count: Number of inputs to select for the ``count`` strategy.
        seed: Seed of the random selection, which makes it reproducible.
    """

    strategy: str = "all"
    ratio: float | None = None
    count: int | None = None
    seed: int = 0

    def select(self, input_ids: list[str]) -> set[str]:
        """Returns the input ids selected from the given population.

        Args:
            input_ids: Ids of all inputs of the run.

        Returns:
            The selected ids; every id for the ``all`` strategy.

        Raises:
            PlanStructureError: If the strategy is unknown.
        """
        if self.strategy == "all" or not input_ids:
            return set(input_ids)
        rng = random.Random(self.seed)
        ids = list(input_ids)
        if self.strategy == "ratio":
            sample_size = round((self.ratio or 0.0) * len(ids))
        elif self.strategy == "count":
            sample_size = self.count or 0
        else:
            raise PlanStructureError(
                f"unknown sampling strategy: {self.strategy}"
            )
        return set(rng.sample(ids, max(0, min(len(ids), sample_size))))


@dataclasses.dataclass
class PlannedOperator:
    """One operator instance of a plan.

    Attributes:
        instance_id: Identifier unique within the plan, for example
            ``pose_jump_hands``.
        operator_id: Id of the operator to run.
        variant: Operator variant; None selects the only candidate.
        required: Whether the result takes part in the acceptance decision.
        params: Parameters passed to the operator.
        outputs: Optional extra diagnostics the operator should emit.
        applicability: Purposes and formats the instance is limited to.
        sampling: Input sampling; None runs the instance on every input.
        after: Instances that must run earlier. They need not pass.
        requires_pass: Instances that must complete with a pass verdict,
            otherwise this instance is skipped.
        ports: Binding of the operator's named input and output ports.
        affected_targets: Training purposes the result is relevant to.
        on_fail: ``fail`` keeps a failing verdict; ``warn`` reports the
            failure as an advisory warning.
        inapplicable: Reason why the check does not apply to the dataset,
            declared by a profile. None means the check applies.
    """

    instance_id: str
    operator_id: str
    variant: str | None = None
    required: bool = True
    params: dict = dataclasses.field(default_factory=dict)
    outputs: protocols.OutputSelection = dataclasses.field(
        default_factory=protocols.OutputSelection
    )
    applicability: Applicability | None = None
    sampling: SamplingSpec | None = None
    after: tuple[str, ...] = ()
    requires_pass: tuple[str, ...] = ()
    ports: protocols.PortBinding | None = None
    affected_targets: list[str] = dataclasses.field(default_factory=list)
    on_fail: str = "fail"
    inapplicable: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.affected_targets, list) or any(
            not isinstance(target, str) or not target
            for target in self.affected_targets
        ):
            raise PlanStructureError(
                f"{self.instance_id}: affected_targets must be a list of "
                "purpose names"
            )
        if self.on_fail not in _ON_FAIL_POLICIES:
            raise PlanStructureError(
                f"{self.instance_id}: on_fail must be fail or warn"
            )


@dataclasses.dataclass
class InspectionPlan:
    """The explicit scope of one inspection run.

    Attributes:
        plan_id: Plan identifier.
        version: Plan version.
        purpose: Intended use of the data, matched against `Applicability`.
        data_kind: Kind of data declared by the profile (one of
            `status.DATA_KINDS`). None means undeclared, in which case
            operators are not filtered by the data kinds they support.
        operators: Operator instances in plan order.
        converters: Converter id per source format.
        convert_params: Converter parameters per source format.
        profile: Record of the dataset profile that was applied, if any. It
            is copied into the report.
        excluded: Entries ``{operator_id, reason}`` that a suite leaves out
            on purpose. They are copied into the report so that a narrowed
            scope is never silent.
        data_bindings: Per input format, the bindings of logical data names
            to stored objects that the data views apply.
    """

    plan_id: str
    version: str
    purpose: str = "unspecified"
    data_kind: str | None = None
    operators: list[PlannedOperator] = dataclasses.field(default_factory=list)
    converters: dict[str, str] = dataclasses.field(default_factory=dict)
    convert_params: dict[str, dict] = dataclasses.field(default_factory=dict)
    profile: dict | None = None
    excluded: list[dict] = dataclasses.field(default_factory=list)

    data_bindings: dict[str, dict] = dataclasses.field(default_factory=dict)

    def validate(self) -> None:
        """Checks the plan structure.

        Raises:
            PlanStructureError: If the plan has no operators, an instance or
                operator id is empty or duplicated, an ``on_fail`` policy or
                an ``excluded`` entry is malformed, a dependency refers to
                an unknown instance, or the dependencies form a cycle. The
                message lists every problem found.
        """
        errors: list[str] = []
        if not self.operators:
            errors.append(
                "operators is empty: the run scope must be declared; "
                "empty plans are not supported"
            )
        seen: dict[str, int] = {}
        for index, planned in enumerate(self.operators):
            if not planned.instance_id:
                errors.append(f"operators[{index}]: instance_id is empty")
            elif planned.instance_id in seen:
                errors.append(
                    f"duplicate instance_id: {planned.instance_id} "
                    "(refusing to run)"
                )
            seen[planned.instance_id] = index
            if planned.on_fail not in _ON_FAIL_POLICIES:
                errors.append(
                    f"{planned.instance_id}: on_fail must be fail or warn"
                )
            if not planned.operator_id:
                errors.append(f"operators[{index}]: operator_id is empty")
        errors.extend(self._excluded_errors())
        for planned in self.operators:
            for ref in (*planned.after, *planned.requires_pass):
                if ref not in seen:
                    errors.append(
                        f"{planned.instance_id}: depends on missing "
                        f"instance {ref}"
                    )
        errors.extend(self._cycle_errors())
        if errors:
            raise PlanStructureError("; ".join(errors))

    def _excluded_errors(self) -> list[str]:
        """Returns the problems found in the ``excluded`` entries."""
        errors = []
        planned_ids = {planned.operator_id for planned in self.operators}
        for index, entry in enumerate(self.excluded):
            if (
                not isinstance(entry, dict)
                or not entry.get("operator_id")
                or not entry.get("reason")
            ):
                errors.append(
                    f"excluded[{index}] must be {{operator_id, reason}} "
                    "with both non-empty"
                )
            elif entry["operator_id"] in planned_ids:
                errors.append(
                    f"excluded[{index}]: {entry['operator_id']}"
                    " also appears in operators"
                )
        return errors

    def _cycle_errors(self) -> list[str]:
        """Returns one message per dependency cycle, found depth-first."""
        graph = {
            planned.instance_id: [*planned.after, *planned.requires_pass]
            for planned in self.operators
            if planned.instance_id
        }
        errors = []
        in_progress, done = 1, 2
        state: dict[str, int] = {}

        def visit(node: str, path: list[str]) -> None:
            state[node] = in_progress
            for successor in graph.get(node, ()):
                if state.get(successor) == in_progress:
                    cycle = " -> ".join([*path, node, successor])
                    errors.append(f"dependency cycle: {cycle}")
                elif state.get(successor) is None:
                    visit(successor, [*path, node])
            state[node] = done

        for node in graph:
            if state.get(node) is None:
                visit(node, [])
        return errors

    def to_dict(self) -> dict:
        """Returns the plan as a dict of plain, serialisable values.

        Optional sections (``profile``, ``excluded``, ``data_kind``,
        ``data_bindings``) appear only when they are set, so plans that do
        not use them keep their serialised form.
        """
        out = self._to_dict()
        if self.profile is not None:
            out["profile"] = self.profile
        if self.excluded:
            out["excluded"] = [dict(entry) for entry in self.excluded]
        if self.data_kind is not None:
            out["data_kind"] = self.data_kind
        if self.data_bindings:
            out["data_bindings"] = self.data_bindings
        return out

    def _to_dict(self) -> dict:
        """Returns the sections that every serialised plan contains."""
        return {
            "plan_id": self.plan_id,
            "version": self.version,
            "purpose": self.purpose,
            "operators": [
                _planned_operator_to_dict(planned) for planned in self.operators
            ],
            "converters": dict(self.converters),
            "convert_params": dict(self.convert_params),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        """Builds a plan from the dict form produced by `to_dict`.

        Args:
            data: Plan mapping. ``plan_id``, ``version`` and, for every
                operator, ``instance_id`` and ``operator_id`` are required.

        Returns:
            The plan. Its structure is not validated; call `validate`.
        """
        operators = [
            _planned_operator_from_dict(entry)
            for entry in data.get("operators", [])
        ]
        return cls(
            plan_id=data["plan_id"],
            version=str(data["version"]),
            purpose=data.get("purpose", "unspecified"),
            data_kind=data.get("data_kind"),
            operators=operators,
            converters=data.get("converters", {}),
            convert_params=data.get("convert_params", {}),
            profile=data.get("profile"),
            data_bindings=data.get("data_bindings", {}),
            excluded=[
                dict(entry) if isinstance(entry, dict) else entry
                for entry in (data.get("excluded") or [])
            ],
        )

    def to_yaml(self, path: str | pathlib.Path) -> None:
        """Writes the plan to a UTF-8 YAML file."""
        pathlib.Path(path).write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path) -> Self:
        """Reads a plan from a YAML file written by `to_yaml`."""
        return cls.from_dict(
            yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
        )


def _planned_operator_to_dict(planned: PlannedOperator) -> dict[str, Any]:
    """Returns the serialised form of one operator instance.

    ``affected_targets``, ``on_fail`` and ``inapplicable`` are written only
    when they differ from their defaults.
    """
    applicability = planned.applicability
    sampling = planned.sampling
    return {
        "instance_id": planned.instance_id,
        "operator_id": planned.operator_id,
        "variant": planned.variant,
        "required": planned.required,
        "params": planned.params,
        "outputs": {
            "extra_metrics": list(planned.outputs.extra_metrics),
            "extra_evidence": list(planned.outputs.extra_evidence),
        },
        "applicability": (
            {
                "purposes": list(applicability.purposes),
                "formats": list(applicability.formats),
            }
            if applicability
            else None
        ),
        "sampling": (
            {
                "strategy": sampling.strategy,
                "ratio": sampling.ratio,
                "count": sampling.count,
                "seed": sampling.seed,
            }
            if sampling
            else None
        ),
        "after": list(planned.after),
        "requires_pass": list(planned.requires_pass),
        "ports": planned.ports.to_json_dict() if planned.ports else None,
        **(
            {"affected_targets": planned.affected_targets}
            if planned.affected_targets
            else {}
        ),
        **({"on_fail": planned.on_fail} if planned.on_fail != "fail" else {}),
        **(
            {"inapplicable": planned.inapplicable}
            if planned.inapplicable
            else {}
        ),
    }


def _planned_operator_from_dict(entry: dict[str, Any]) -> PlannedOperator:
    """Builds one operator instance from its serialised form."""
    outputs = protocols.OutputSelection(
        extra_metrics=tuple(entry.get("outputs", {}).get("extra_metrics", ())),
        extra_evidence=tuple(
            entry.get("outputs", {}).get("extra_evidence", ())
        ),
    )
    applicability = entry.get("applicability")
    sampling = entry.get("sampling")
    ports = entry.get("ports")
    return PlannedOperator(
        instance_id=entry["instance_id"],
        operator_id=entry["operator_id"],
        variant=entry.get("variant"),
        required=entry.get("required", True),
        params=entry.get("params", {}),
        outputs=outputs,
        on_fail=entry.get("on_fail", "fail"),
        inapplicable=entry.get("inapplicable") or None,
        affected_targets=list(entry.get("affected_targets") or []),
        applicability=Applicability(
            purposes=tuple(applicability["purposes"]),
            formats=tuple(applicability["formats"]),
        )
        if applicability
        else None,
        sampling=SamplingSpec(
            strategy=sampling.get("strategy", "all"),
            ratio=sampling.get("ratio"),
            count=sampling.get("count"),
            seed=sampling.get("seed", 0),
        )
        if sampling
        else None,
        after=tuple(entry.get("after", ())),
        requires_pass=tuple(entry.get("requires_pass", ())),
        ports=(
            protocols.PortBinding.from_json_dict(ports)
            if ports is not None
            else None
        ),
    )


def plan_from_ops(
    ops: list[str], params: dict | None = None, purpose: str = "unspecified"
) -> InspectionPlan:
    """Builds an anonymous plan from a list of operator ids.

    Args:
        ops: Operator ids, one instance each. The instance id is the
            lower-cased operator id, which keeps it stable.
        params: Parameters per instance, keyed by instance id or by operator
            id; the instance id takes precedence.
        purpose: Purpose of the plan.

    Returns:
        A plan with id ``anonymous`` and version ``0``. It is reported in
        full, like any other plan.
    """
    params = params or {}
    operators = []
    for operator_id in ops:
        instance_id = operator_id.lower()
        if instance_id in params or operator_id not in params:
            param_key = instance_id
        else:
            param_key = operator_id
        operators.append(
            PlannedOperator(
                instance_id=instance_id,
                operator_id=operator_id,
                params=dict(params.get(param_key, {})),
            )
        )
    return InspectionPlan(
        plan_id="anonymous", version="0", purpose=purpose, operators=operators
    )


@dataclasses.dataclass
class SuiteBundle:
    """A distributable quality suite.

    Attributes:
        name: Suite name.
        version: Suite version.
        plan: Default plan, as an object, a dict or a YAML path.
        plans: Named plans, in the same forms as `plan`.
        profiles: Dataset profiles shipped with the suite, by name.
        excluded: Entries ``{operator_id, reason}`` the suite leaves out.
        catalog: Catalog of the checks the suite covers.
        description: Human-readable description.
    """

    name: str
    version: str = "0.1.0"
    plan: InspectionPlan | dict | str | pathlib.Path | None = None
    plans: dict[str, InspectionPlan | dict | str | pathlib.Path] = (
        dataclasses.field(default_factory=dict)
    )
    profiles: dict[str, Any] = dataclasses.field(default_factory=dict)
    excluded: list[dict] = dataclasses.field(default_factory=list)
    catalog: Any = None
    description: str = ""
