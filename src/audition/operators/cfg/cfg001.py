# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""CFG-001: concurrency and cache run parameters.

Asserts that the worker count of a run and the resource parameters the plan
declares are positive integers. Typical resource parameters are a reader
cache size, a build worker count, an in-flight build limit and a frame batch
size; each of them must be at least 1.
"""

from typing import Any

from audition import protocols
from audition import reporting
from audition.operators.cfg import _common

CFG_PARAM_VALUE_INVALID = "CFG_PARAM_VALUE_INVALID"


class ConcurrencyCacheParamCheck(protocols.Operator):
    """Checks that the concurrency and cache parameters of a run are valid.

    The run configuration key ``workers`` must be an integer of at least 1
    and, when ``max_workers`` is set, must not exceed it. Every value in
    ``resource_params`` must be an integer of at least 1; a value of
    ``None`` means "not set, use the default" and is skipped. Booleans are
    not accepted as integers.

    The check passes when every parameter is valid. Otherwise it reports
    execution status "error" with error kind "configuration" and the reason
    code ``CFG_PARAM_VALUE_INVALID``. It never warns or fails, because a
    configuration error is not a data defect, and it is always applicable.

    Plan parameters (see `params_spec`):
        resource_params: Other resource parameters (cache sizes, batch
            sizes, in-flight limits) as a mapping of name to value.
        max_workers: Upper bound of ``workers``; 0 means unlimited.
    """

    operator_id = "CFG-001"
    variant_id = "default"
    version = "0.2.0"
    supported_formats = _common.RUN_SCOPE_FORMATS
    scope = "run"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "resource_params": {"type": "object", "default": {}},
                "max_workers": {"type": "integer", "minimum": 0, "default": 0},
            },
            "additionalProperties": False,
        }

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Validates the worker count and the declared resource parameters.

        Args:
            ctx: Evaluation context holding the run information.

        Returns:
            A passing report, or an unmet-precondition report that lists
            every invalid parameter.

        Raises:
            status.InfrastructureError: If the context has no run
                information.
        """
        run = _common.require_run(ctx, self.operator_id)
        config = _common.run_config(run)
        max_workers = int(self.params.get("max_workers", 0) or 0)
        resource_params = self.params.get("resource_params") or {}
        workers = config.get("workers")
        checked = dict(sorted(resource_params.items()))

        findings = [
            *_worker_findings(workers, max_workers),
            *_resource_findings(checked),
        ]
        observed = {"workers": workers, "resource_params": checked}
        thresholds = {"min_value": 1, "max_workers": max_workers or None}
        if findings:
            return _common.precondition_report(
                self.operator_id,
                findings,
                observed=observed,
                thresholds=thresholds,
            )
        return _common.pass_report(
            f"concurrency and cache parameters valid (workers={workers}, "
            f"{len(checked)} resource parameters)",
            observed=observed,
            thresholds=thresholds,
        )


def _worker_findings(
    workers: Any, max_workers: int
) -> list[reporting.FailureDescription]:
    """Returns the problems of the ``workers`` value.

    Args:
        workers: Value of the run configuration key ``workers``.
        max_workers: Upper bound; 0 disables the bound.

    Returns:
        At most one finding: the value is not an integer of at least 1, or
        it exceeds the upper bound.
    """
    if not _common.is_int(workers) or workers < 1:
        return [
            _common.finding(
                CFG_PARAM_VALUE_INVALID,
                f"invalid concurrency parameter workers={workers!r} "
                "(must be an integer >= 1)",
                observed={"param": "workers", "value": workers},
                thresholds={"workers": {"operator": ">=", "value": 1}},
                suggestion="set workers to a positive integer",
            )
        ]
    if max_workers and workers > max_workers:
        return [
            _common.finding(
                CFG_PARAM_VALUE_INVALID,
                f"concurrency parameter workers={workers} exceeds the limit "
                f"{max_workers}",
                observed={"param": "workers", "value": workers},
                thresholds={
                    "workers": {"operator": "<=", "value": max_workers}
                },
                suggestion="lower workers or raise max_workers",
            )
        ]
    return []


def _resource_findings(
    resource_params: dict[str, Any],
) -> list[reporting.FailureDescription]:
    """Returns one finding per resource parameter that is set but invalid."""
    findings = []
    for name, value in resource_params.items():
        if value is None:
            continue
        if not _common.is_int(value) or value < 1:
            findings.append(
                _common.finding(
                    CFG_PARAM_VALUE_INVALID,
                    f"invalid resource parameter {name}={value!r} "
                    "(must be an integer >= 1)",
                    observed={"param": name, "value": value},
                    thresholds={name: {"operator": ">=", "value": 1}},
                    suggestion=f"set {name} to a positive integer",
                )
            )
    return findings
