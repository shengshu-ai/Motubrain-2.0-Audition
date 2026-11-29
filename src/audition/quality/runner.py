# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Orchestrates an inspection: inputs, plan, chain, episode and run reports.

The report is the return value; callers decide how to store it. An optional
event callback supports online aggregation of progress.
"""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
import copy
import dataclasses
import datetime
import hashlib
import json
import logging
import multiprocessing as mp
import pathlib
import platform
import shutil
import tempfile
import time
from typing import Any
import uuid

from audition import _version
from audition import protocols
from audition import reporting
from audition import status
from audition.formats import convert
from audition.formats import fs
from audition.formats import inputs
from audition.formats import mbdf
from audition.formats import names
from audition.formats.mbdf import view as mbdf_view
from audition.quality import autoprofile
from audition.quality import chain as chain_lib
from audition.quality import plan as plan_lib
from audition.quality import profile as profile_lib
from audition.quality import registry as registry_lib

_LOGGER = logging.getLogger(__name__)

AUTO_PROFILE = "auto"


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def execution_fingerprint(report_json: dict) -> str:
    """Hashes inputs, configuration and operator versions for resume.

    Covers the input digest, operator instances, parameters, operator
    versions, converter versions and the core version. Timestamps and
    run ids are excluded so a core or converter upgrade cannot silently
    reuse older results.
    """
    payload = {
        "inputs": report_json.get("input_manifest"),
        "instances": [
            {
                "instance_id": e.get("instance_id"),
                "operator_id": e.get("operator_id"),
                "operator_version": e.get("operator_version"),
                "resolved_params": e.get("resolved_params"),
            }
            for ep in report_json.get("episodes", [])
            for e in ep.get("operators", [])
        ],
        "plan": report_json.get("plan_resolved"),
        "converters": report_json.get("converters") or [],
        "core_version": (report_json.get("environment") or {}).get("audition"),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _pick_converter(
    fmt: str,
    converter_id: str | None,
    conv_infos: list[registry_lib.ConverterInfo],
) -> registry_lib.ConverterInfo:
    """Selects the converter for a format or an explicit id."""
    if converter_id:
        canonical_id = names.canonical_converter(converter_id)
        for ci in conv_infos:
            if ci.converter_id == canonical_id:
                if ci.source_format != fmt:
                    raise status.PlanResolutionError(
                        f"converter {converter_id} source format is "
                        f"{ci.source_format}, "
                        f"conflicts with declared {fmt} "
                        "(CONVERTER_FORMAT_MISMATCH)"
                    )
                return ci
        raise status.PlanResolutionError(
            f"converter {converter_id} is not installed "
            "(CONVERTER_NOT_INSTALLED)"
        )
    matches = [ci for ci in conv_infos if ci.source_format == fmt]
    if not matches:
        raise status.PlanResolutionError(
            f"format {fmt} has no installed converter (run `audition list` "
            "to see the installed converters)"
        )
    if len(matches) > 1:
        raise status.PlanResolutionError(
            f"format {fmt} has multiple converters "
            f"({[m.converter_id for m in matches]}); "
            f"converter must be specified explicitly"
        )
    return matches[0]


def _converter_fingerprint(
    episodes: list[inputs.EpisodeInput], converters: dict[str, str]
) -> list[dict]:
    """Records converter id and version for non-MBDF source formats.

    Each source format that appears in the episode list is resolved once.
    A missing converter is stored as None; the fingerprint only needs to
    distinguish the same input with the same converter.
    """
    out = []
    infos = None
    for fmt in sorted(
        {e.format for e in episodes if e.format and e.format != "mbdf"}
    ):
        try:
            if infos is None:
                infos = registry_lib.discover_converters()
            ci = _pick_converter(fmt, converters.get(fmt), infos)
            # Prefer the live class attribute so version bumps are visible
            # even when PluginRegistry still holds a cached ConverterInfo.
            live_version = getattr(ci.cls, "version", None) or ci.version
            out.append(
                {
                    "source_format": fmt,
                    "converter_id": ci.converter_id,
                    "converter_version": live_version,
                }
            )
        except Exception:  # noqa: BLE001 - fingerprint still usable
            out.append(
                {
                    "source_format": fmt,
                    "converter_id": None,
                    "converter_version": None,
                }
            )
    return out


def _plan_fingerprint(
    episodes: list[inputs.EpisodeInput],
    instances: list[chain_lib.ResolvedInstance],
    plan_dict: dict,
) -> str:
    """Fingerprint shared by run and resume from the planned instances.

    Covers the input manifest, every episode/run/dataset instance, the
    resolved plan, converter versions and the core version. Computed from
    the plan rather than report rows so both sides use the same algorithm.
    """
    per_instance = [
        {
            "instance_id": i.planned.instance_id,
            "operator_id": i.planned.operator_id,
            "operator_version": i.info.version if i.info else None,
            "resolved_params": i.planned.params,
        }
        for i in sorted(
            instances, key=lambda instance: instance.planned.instance_id
        )
    ]
    return execution_fingerprint(
        {
            "input_manifest": _manifest_entries(episodes),
            "episodes": [{"operators": per_instance}] * max(len(episodes), 1),
            "plan_resolved": plan_dict,
            "converters": _converter_fingerprint(
                episodes, (plan_dict or {}).get("converters") or {}
            ),
            "environment": {"audition": _version.__version__},
        }
    )


SKELETON_INSTANCE_ID = "__mbdf_skeleton__"


def _attach_mbdf_view(
    record: protocols.EpisodeRecord,
    uri: str,
    episode_id: str,
    data_bindings: dict[str, dict[str, str]] | None = None,
    native: dict | None = None,
) -> None:
    """Attaches the MBDF view and runs the skeleton check after conversion."""
    skel = mbdf.check_skeleton(uri)
    view = mbdf_view.MbdfView(
        uri, episode_id, data_bindings=data_bindings, native=native
    )
    record._skeleton = skel
    record._view = view
    record._schema_ok = (
        mbdf.negotiate_schema(view.mbdf_schema_version)[0]
        if skel["meta"] is None
        else True
    )


CONVERSION_INSTANCE_ID = "__conversion__"


def _conversion_report(
    ctx: chain_lib.ChainContext,
) -> reporting.OperatorReport | None:
    """Builds the framework conversion-failure report.

    A data defect becomes a completed fail with quarantine. Other converter
    or infrastructure failures become an execution error. Skipped conversion
    after a pre_convert circuit break is not recorded again.
    """
    conv = getattr(ctx, "conversion", None)
    report = getattr(conv, "report", None) if conv is not None else None
    if (
        report is None
        or report.execution_status == "completed"
        or ctx.circuit_broken
    ):
        return None
    err = dict(report.error or {})
    conv_id = (report.converter or {}).get("converter_id")
    observed = {"converter_id": conv_id, "error": err}
    if err.get("kind") == "evidence_insufficient":
        code = err.get("reason_code") or "EVIDENCE_INSUFFICIENT"
        summary = (
            "conversion evidence or adaptation insufficient; no MBDF "
            f"produced: {err.get('message', '')}"
        )
        return reporting.OperatorReport(
            instance_id=CONVERSION_INSTANCE_ID,
            operator_id="CONVERSION",
            execution_status="completed",
            verdict="warn",
            disposition="warn",
            reason_code=code,
            qc_stage="format",
            summary=summary,
            observed=observed,
            evidence={
                "verification_performed": False,
                "acceptance_status": "incomplete",
            },
            failures=[
                reporting.FailureDescription(
                    summary=summary,
                    detail=summary,
                    reason_code=code,
                    observed=observed,
                    suggestion=(
                        "re-convert after supplying source bindings or "
                        "required data; "
                        "do not treat this as proof the source data is corrupt"
                    ),
                )
            ],
        )
    if err.get("kind") == "data_defect":
        code = (
            err.get("reason_code")
            or err.get("type")
            or status.CONVERSION_FAILED
        )
        return reporting.OperatorReport(
            instance_id=CONVERSION_INSTANCE_ID,
            operator_id="CONVERSION",
            execution_status="completed",
            verdict="fail",
            disposition="quarantine",
            reason_code=code,
            qc_stage="format",
            summary=(
                "conversion judged a data defect; no MBDF "
                f"produced: {err.get('message', '')}"
            )[:300],
            observed=observed,
            failures=[
                reporting.FailureDescription(
                    summary="data required for conversion is defective",
                    detail=err.get("message") or "no usable data produced",
                    reason_code=code,
                    observed=observed,
                    suggestion=(
                        "inspect missing signals or data defects in the "
                        "conversion report; "
                        "fix and re-inspect"
                    ),
                )
            ],
        )
    return reporting.OperatorReport(
        instance_id=CONVERSION_INSTANCE_ID,
        operator_id="CONVERSION",
        execution_status="error",
        reason_code=status.CONVERSION_FAILED,
        qc_stage="format",
        summary=(
            f"conversion failed; no MBDF produced: {err.get('message', '')}"
        )[:300],
        observed=observed,
        error={
            "type": err.get("type") or "ConversionError",
            "kind": err.get("kind") or "infrastructure",
            "message": err.get("message") or "conversion failed",
        },
    )


def _skeleton_report(
    record: protocols.EpisodeRecord, results: list[reporting.OperatorReport]
) -> reporting.OperatorReport | None:
    """Builds the framework report for MBDF skeleton defects."""
    skel = getattr(record, "_skeleton", None)
    if not skel:
        return None
    problems = []
    if skel["meta"] is not None:
        problems.append(
            "meta.json "
            f"{'missing' if skel['meta'] == 'missing' else 'unparseable'}"
        )
    if not skel["has_assets"]:
        problems.append("no asset files present")
    if not skel["state_pt"] and any(
        r.reason_code
        in (status.DEPENDENCY_UNSATISFIED, status.MISSING_REQUIRED_ASSET)
        for r in results
    ):
        problems.append("state.pt missing")
    if not problems:
        return None
    corrupt = skel["meta"] not in (None, "missing")
    code = status.DATA_DEFECT if corrupt else status.MISSING_REQUIRED_ASSET
    message = f"MBDF skeleton check: {', '.join(problems)}"
    return reporting.OperatorReport(
        instance_id=SKELETON_INSTANCE_ID,
        operator_id="MBDF-SKELETON",
        execution_status="completed",
        verdict="fail" if corrupt else "warn",
        disposition="quarantine" if corrupt else "warn",
        reason_code=code,
        summary=message,
        observed={"skeleton": dict(skel)},
        evidence={
            "verification_performed": False,
            "acceptance_status": "incomplete",
        },
        failures=[
            reporting.FailureDescription(
                summary=message,
                detail=message,
                reason_code=code,
                observed={"skeleton": dict(skel)},
                suggestion=(
                    "restore missing files or repair corruption, then "
                    "re-inspect"
                ),
            )
        ],
    )


def _manifest_entries(episodes: list[inputs.EpisodeInput]) -> list[dict]:
    """Builds the input manifest used by run and resume fingerprints."""
    return [
        {
            "input_id": e.input_id,
            "episode_id": e.episode_id,
            "uri": e.uri,
            "format": e.format,
            "input_digest": e.input_digest,
        }
        for e in episodes
    ]


def _runner_for_worker(runner: Runner) -> Runner:
    """Preserve the resolved suite/profile without re-running initialization."""
    clone = copy.copy(runner)
    clone.on_event = None
    return clone


def _episode_worker(
    args: tuple[
        Runner,
        inputs.EpisodeInput,
        list[chain_lib.ResolvedInstance],
        convert.ConvertOrchestrator,
        dict,
        str,
        list[reporting.OperatorReport] | None,
        dict[str, bool],
    ],
) -> tuple[str, reporting.EpisodeReport | None, list[dict], list[dict]]:
    """Runs one episode in a worker process.

    Defined at module level so spawn can pickle it. The worker builds its
    own registry and views; only JSON-able reports, events and dataset-map
    partials cross the process boundary. A non-None `reused` value remaps
    dataset operators for a reused episode without re-running checks.
    """
    runner, ep, instances, orchestrator, plan_meta, run_id, reused, sampled = (
        args
    )
    events: list[dict] = []
    partials: list[dict] = []
    runner.on_event = events.append
    if reused is not None:
        runner._map_reused_episode(
            ep,
            instances,
            reused,
            orchestrator,
            plan_meta,
            run_id,
            partials.append,
            sampled=sampled,
        )
        return ep.input_id, None, events, partials
    report = runner._run_episode(
        ep,
        instances,
        chain_lib.ResultRegistry(),
        orchestrator,
        plan_meta,
        run_id,
        dataset_sink=partials.append,
        sampled=sampled,
    )
    return ep.input_id, report, events, partials


def _validate_ports(
    po: plan_lib.PlannedOperator,
    spec: dict,
    binding: protocols.PortBinding | None,
) -> None:
    """Validates port bindings against the operator ports_spec.

    Checks bound input ports for existence and multiple/single shape, then
    required ports. Output bindings must be strings; names are not checked
    against ports_spec, which only declares input semantics.
    """
    bound = binding.inputs if binding is not None else {}
    for name, v in bound.items():
        if name not in spec:
            raise status.PlanResolutionError(
                f"instance {po.instance_id}: operator "
                f"{po.operator_id} has no port {name}"
            )
        pspec = spec[name]
        if isinstance(v, list) and not pspec.multiple:
            raise status.PlanResolutionError(
                f"instance {po.instance_id}: port {name} "
                f"is not multiple and does not accept list bindings"
            )
        if not isinstance(v, list) and pspec.multiple:
            bound[name] = [v]  # Normalize a scalar to a one-element list.
    for name, pspec in spec.items():
        if name not in bound and pspec.required:
            raise status.PlanResolutionError(
                f"instance {po.instance_id}: operator {po.operator_id} "
                f"port {name} "
                f"({pspec.type}) is unbound (required)"
            )
    for name, v in (binding.outputs if binding is not None else {}).items():
        if not isinstance(v, str):
            raise status.PlanResolutionError(
                f"instance {po.instance_id}: output port {name} binding "
                "must be a string"
            )


def _require_local_source(source: str) -> None:
    """Rejects an input location that cannot be read at all.

    Raises:
        status.PlanResolutionError: If `source` is not a local path or does
            not exist. Reporting this before anything else keeps a typo in
            the path from surfacing as a plan or format problem.
    """
    try:
        path = fs.assert_local(str(source))
    except status.AuditionError as exc:
        raise status.PlanResolutionError(str(exc)) from exc
    if not path.exists():
        raise status.PlanResolutionError(f"input path does not exist: {source}")


@dataclasses.dataclass
class Runner:
    """Runs an inspection plan. `plan` or `ops` is required."""

    plan: plan_lib.InspectionPlan | None = None
    ops: list[str] | None = None
    suite: str | None = None
    profile: str | None = None  # Suite profile name or local YAML path.
    params: dict | None = None
    converters: dict[str, str] | None = None
    convert_params: dict | None = None
    output_dir: str | None = None
    cache_dir: str | None = None
    workers: int = 1
    strict: bool = True
    on_event: Callable[[dict], None] | None = None
    mode: str = "full"  # full | format | filter
    data_bindings: dict | None = None

    def __post_init__(self) -> None:
        self._temporary_cache: str | None = None
        self._profile_format: str | None = None
        self._auto_profile = self.profile == AUTO_PROFILE
        if self._auto_profile:
            # Derived from the data in run(); nothing to load here.
            self.profile = None
            if self.plan is not None or self.ops is not None:
                self._auto_profile = False
            elif self.suite is None:
                self.suite = "all"
        if self.profile is not None:
            if self.plan is not None or self.ops is not None:
                raise status.PlanResolutionError(
                    "profile only pairs with suite; mutually exclusive "
                    "with plan / ops"
                )
            if self.suite is None:
                self.suite = "all"  # Default suite for one-line inspect.
        if self.suite is not None:
            if self.plan is not None or self.ops is not None:
                raise status.PlanResolutionError(
                    "plan, ops, and suite are mutually exclusive; "
                    "specify exactly one"
                )

            self._resolve_suite_plan()
        elif self.plan is not None:
            if self.ops is not None:
                raise status.PlanResolutionError(
                    "plan and ops are mutually exclusive"
                )
            self.plan = copy.deepcopy(self.plan)
        elif self.ops:
            self.plan = plan_lib.plan_from_ops(self.ops)
        else:
            raise status.PlanResolutionError(
                "plan or ops is required (an empty scope is unsupported)"
            )
        self._apply_param_overrides()
        self._normalize_plan_format()
        self._resolved_plan.validate()
        self._validate_mode()
        if self._auto_profile:
            self._resolved_plan.profile = {
                "profile_id": AUTO_PROFILE,
                "version": autoprofile.PROFILE_VERSION,
                "scope": "episode",
                "mode": self.mode,
                "suite": self.suite,
            }

    @property
    def _resolved_plan(self) -> plan_lib.InspectionPlan:
        """Returns the plan selected during initialization."""
        if self.plan is None:
            raise status.PlanResolutionError("no resolved inspection plan")
        return self.plan

    def _resolve_suite_plan(self) -> None:
        """Loads a private suite plan and applies the selected profile."""
        suites = registry_lib.discover_suites()
        if self.suite not in suites:
            raise status.PlanResolutionError(
                f"quality suite not found: {self.suite}; "
                f"installed: {sorted(suites) or '(none)'}"
                + (
                    " (the `all` suite ships with ss-audition; "
                    "reinstall the package)"
                    if self.suite == "all"
                    else ""
                )
            )
        bundle = suites[self.suite]
        p = getattr(bundle, "plan", None)
        if p is None and getattr(bundle, "plans", None):
            p = next(iter(bundle.plans.values()))
        if isinstance(p, plan_lib.InspectionPlan):
            self.plan = copy.deepcopy(p)
        elif isinstance(p, dict):
            self.plan = plan_lib.InspectionPlan.from_dict(copy.deepcopy(p))
        elif isinstance(p, (str, pathlib.Path)):
            self.plan = plan_lib.InspectionPlan.from_yaml(p)
        else:
            raise status.PlanResolutionError(
                f"suite {self.suite} does not contain a valid plan"
            )
        if self.profile is not None:
            self._install_profile(bundle, self.profile)

    def _install_profile(self, bundle: Any, name: str) -> None:
        """Applies one suite or file profile and restores call parameters."""
        prof = profile_lib.load_profile(bundle, name, suite=self.suite or "")
        self._resolved_plan.profile = profile_lib.apply_profile(
            self._resolved_plan, prof, suite=self.suite or "", mode=self.mode
        )
        self._profile_format = self._resolved_plan.profile.get("source_format")
        # Call parameters outrank the profile.
        self._apply_param_overrides()
        self._normalize_plan_format()

    def _apply_bundled_profile(
        self, source: str, input_format: str | None
    ) -> None:
        """Selects a bundled profile when the dataset matches its layout.

        Used when the caller asked for `auto`. The suite must contain
        exactly one profile for the detected format, and every dataset or
        episode in `source` must contain the cameras that profile names.
        A declared MBDF signal list must identify that native layout. Any
        other input keeps per-episode inference. An explicit profile name
        or file is applied earlier and does not pass through here.
        """
        if not self._auto_profile or not input_format or self.suite is None:
            return
        bundle = registry_lib.discover_suites().get(self.suite)
        if bundle is None:
            return
        name = profile_lib.bundled_profile_name(bundle, input_format)
        if name is None:
            return
        prof = profile_lib.load_profile(bundle, name, suite=self.suite)
        if not profile_lib.dataset_matches_profile(source, input_format, prof):
            return
        self._install_profile(bundle, name)
        self._resolved_plan.validate()
        self._auto_profile = False

    def _apply_param_overrides(self) -> None:
        """Applies call parameters to the runner-owned plan."""
        overrides = self.params or {}
        for operator in self._resolved_plan.operators:
            values = overrides.get(
                operator.instance_id, overrides.get(operator.operator_id, {})
            )
            operator.params.update(copy.deepcopy(values))
        self._resolved_plan.converters.update(self.converters or {})
        for source_format, values in (self.convert_params or {}).items():
            self._resolved_plan.convert_params.setdefault(
                source_format, {}
            ).update(copy.deepcopy(values))
        self._resolved_plan.data_bindings.update(
            copy.deepcopy(self.data_bindings or {})
        )

    def _normalize_plan_format(self) -> None:
        """Normalizes format references in the runner-owned plan."""
        plan = self._resolved_plan
        plan.converters = {
            fmt: names.canonical_converter(converter)
            for fmt, converter in names.canonical_format_keys(
                plan.converters
            ).items()
        }
        plan.convert_params = names.canonical_format_keys(plan.convert_params)
        plan.data_bindings = names.canonical_format_keys(plan.data_bindings)
        if plan.profile:
            profile_lib.normalize_native_profile(plan.profile)
        for operator in plan.operators:
            operator.variant = names.canonical_format(operator.variant)
            if operator.applicability is not None:
                operator.applicability.formats = tuple(
                    names.canonical_format(fmt)
                    for fmt in operator.applicability.formats
                )

    def _validate_mode(self) -> None:
        """Checks mode-dependent plan constraints."""
        if self.mode not in ("full", "format", "filter"):
            raise status.PlanResolutionError(
                f"unknown mode: {self.mode} (full | format | filter)"
            )
        if self.mode == "filter" and self._resolved_plan.converters:
            raise status.PlanResolutionError(
                "filter mode reads inputs directly and does not accept "
                "converter config"
            )

    # ---------- resolve ----------
    @staticmethod
    def _pick_by_format(
        candidates: list[registry_lib.OperatorInfo], input_format: str | None
    ) -> list[registry_lib.OperatorInfo]:
        """Picks a variant by input format when none is named.

        Prefers a source-format match, then a generic match, then an MBDF
        post-convert variant. Otherwise takes one deterministically; the
        chain records not-applicable instead of failing at plan time.
        """
        if input_format is None:
            return []
        exact = [c for c in candidates if input_format in c.supported_formats]
        if exact:
            return exact
        generic = [c for c in candidates if "*" in c.supported_formats]
        if generic:
            return generic
        on_mbdf = [c for c in candidates if "mbdf" in c.supported_formats]
        if on_mbdf:
            return on_mbdf
        return sorted(candidates, key=lambda c: c.variant_id)[:1]

    def _resolve_instances(
        self,
        operator_infos: list[registry_lib.OperatorInfo],
        *,
        input_format: str | None = None,
    ) -> list[chain_lib.ResolvedInstance]:
        out: list[chain_lib.ResolvedInstance] = []
        by_op: dict[str, list[registry_lib.OperatorInfo]] = {}
        for info in operator_infos:
            by_op.setdefault(info.operator_id, []).append(info)
        for po in self._resolved_plan.operators:
            candidates = by_op.get(po.operator_id, [])
            by_fmt = (
                self._pick_by_format(candidates, input_format)
                if not po.variant and len(candidates) > 1
                else []
            )
            if po.variant:
                match = [c for c in candidates if c.variant_id == po.variant]
            elif len(candidates) == 1 or len(by_fmt) == 1:
                match = candidates if len(candidates) == 1 else by_fmt
            elif len(candidates) > 1:
                if self.strict:
                    raise status.PlanResolutionError(
                        f"{po.operator_id} has {len(candidates)} variants "
                        f"({[c.variant_id for c in candidates]}), "
                        f"variant must be specified explicitly"
                    )
                match = []
            else:
                match = []
            if not match:
                if self.strict:
                    raise status.PlanResolutionError(
                        f"operator {po.operator_id} is not installed or "
                        "variant does not match "
                        f"(use audition.discover() to inventory)"
                    )
                out.append(
                    chain_lib.ResolvedInstance(
                        planned=po, info=None, operator=None
                    )
                )
                continue
            info = match[0]
            out.append(self._bind_instance(po, info))
        return out

    @staticmethod
    def _bind_instance(
        po: plan_lib.PlannedOperator, info: registry_lib.OperatorInfo
    ) -> chain_lib.ResolvedInstance:
        """Validates one plan entry and constructs its selected operator."""
        errors = protocols.validate_params_against_spec(
            po.params, info.cls.params_spec()
        )
        if errors:
            raise status.PlanResolutionError(
                f"{po.instance_id} invalid parameters: {'; '.join(errors)}"
            )
        _validate_ports(po, info.cls.ports_spec(), po.ports)
        return chain_lib.ResolvedInstance(
            planned=po, info=info, operator=info.cls(po.params, po.ports)
        )

    # ---------- enumerate ----------
    def _validate_convert_params(
        self, conv_infos: list[registry_lib.ConverterInfo]
    ) -> None:
        """Validates convert_params against each converter params_spec.

        Unknown keys and out-of-enum values fail at plan time. A missing
        converter is reported when it is selected, not here.
        """
        for fmt, params in self._resolved_plan.convert_params.items():
            cid = self._resolved_plan.converters.get(fmt)
            for ci in conv_infos:
                if (
                    (ci.converter_id == cid)
                    if cid
                    else (ci.source_format == fmt)
                ):
                    errs = protocols.validate_params_against_spec(
                        params or {}, ci.cls.params_spec()
                    )
                    if errs:
                        raise status.PlanResolutionError(
                            f"convert_params[{fmt}] parameters are invalid "
                            f"({ci.converter_id}): {'; '.join(errs)}"
                        )

    def _enumerate(
        self,
        source: str,
        fmt: str | None,
        converter_id: str | None,
        conv_infos: list[registry_lib.ConverterInfo],
    ) -> tuple[list[inputs.EpisodeInput], list[dict]]:
        errors: list[dict] = []
        if fmt is None:
            fmt = inputs.detect_format(source, conv_infos)
        if fmt == "mbdf":
            episodes = mbdf.enumerate_mbdf_root(
                source,
                on_error=lambda exc: errors.append(
                    {"error": f"enumeration failed: {exc}"}
                ),
            )
        else:
            ci = self._pick_converter(fmt, converter_id, conv_infos)
            resolved = ci.cls.resolve_params(
                self._resolved_plan.convert_params.get(fmt, {})
            )
            episodes = inputs.enumerate_with_converter(source, ci, resolved)
        for ep in episodes:
            if ep.format is None:
                ep.format = fmt
        return episodes, errors

    def _pick_converter(
        self,
        fmt: str,
        converter_id: str | None,
        conv_infos: list[registry_lib.ConverterInfo],
    ) -> registry_lib.ConverterInfo:
        return _pick_converter(fmt, converter_id, conv_infos)

    def _episode_converter(
        self,
        ep: inputs.EpisodeInput,
        converters: list[registry_lib.ConverterInfo],
    ) -> tuple[registry_lib.ConverterInfo, dict]:
        """Resolves the converter and parameters for an enumerated episode."""
        fmt = ep.format
        if fmt is None:
            raise status.PlanResolutionError(
                f"missing input format for {ep.input_id}"
            )
        plan = self._resolved_plan
        info = self._pick_converter(fmt, plan.converters.get(fmt), converters)
        return info, info.cls.resolve_params(plan.convert_params.get(fmt, {}))

    # ---------- run ----------
    def run(
        self,
        source: str,
        *,
        format: str | None = None,  # noqa: A002
        converter: str | None = None,
        resume_from: reporting.RunReport | None = None,
    ) -> reporting.RunReport:
        """Inspects `source` and returns the run report.

        Args:
            source: Path of the data to inspect.
            format: Input format; detected from the data when omitted.
            converter: Converter id; chosen by format when omitted.
            resume_from: Report of an earlier run whose episode results are
                reused when the inputs and configuration are unchanged.

        Returns:
            The report of the run.

        Raises:
            status.PlanResolutionError: If the plan, format or converter
                cannot be resolved.
        """
        try:
            return self._run(
                source,
                format=format,
                converter=converter,
                resume_from=resume_from,
            )
        finally:
            self._remove_run_cache()

    def _run(
        self,
        source: str,
        *,
        format: str | None = None,  # noqa: A002
        converter: str | None = None,
        resume_from: reporting.RunReport | None = None,
    ) -> reporting.RunReport:
        run_id = f"qc-{uuid.uuid4().hex[:12]}"
        t0 = time.monotonic()
        started_at = _now()
        self._emit(
            {
                "type": "run_started",
                "run_id": run_id,
                "source": source,
                "mode": self.mode,
                "workers": self.workers,
            }
        )
        format = names.canonical_format(format)  # noqa: A001
        if converter is not None:
            converter = names.canonical_converter(converter)
        if self.mode == "format" and format == "mbdf":
            raise status.PlanResolutionError(
                "format mode only accepts source-format inputs (use "
                "mode=filter for MBDF)"
            )
        if self.mode == "format" and not (self.output_dir or self.cache_dir):
            raise status.PlanResolutionError(
                "format mode requires output_dir (or cache_dir): "
                "conversion outputs must land in an explicit location "
                "for a later standalone mode=filter run"
            )
        if format is None and self.mode != "filter":
            format = self._profile_format  # noqa: A001
        _require_local_source(source)
        op_infos = registry_lib.discover_operators()
        conv_infos = registry_lib.discover_converters()
        # Resolve the input format before variant disambiguation. An input
        # that nothing recognises is reported as such here; resolving the
        # variants without a format would blame the plan instead.
        input_format = format
        if input_format is None:
            try:
                input_format = inputs.detect_format(source, conv_infos)
            except status.AuditionError as exc:
                raise status.PlanResolutionError(str(exc)) from exc
        if self.mode == "format" and input_format == "mbdf":
            raise status.PlanResolutionError(
                "format mode only accepts source-format inputs; input is "
                "already MBDF, use mode=filter"
            )
        # A bundled profile can declare the converter and its parameters.
        self._apply_bundled_profile(source, input_format)
        # Converter: explicit > profile/plan > unique format match;
        # enumerate, source view and conversion share that choice.
        if input_format not in (None, "mbdf"):
            if converter is not None:
                self._resolved_plan.converters = {
                    **self._resolved_plan.converters,
                    input_format: converter,
                }
            else:
                converter = self._resolved_plan.converters.get(input_format)
        instances = self._resolve_instances(op_infos, input_format=input_format)
        self._validate_convert_params(conv_infos)
        # Enumerate inputs; partial failures continue the run.
        try:
            episodes, enum_errors = self._enumerate(
                source, format, converter, conv_infos
            )
        except status.PlanResolutionError:
            raise
        except status.AuditionError as exc:
            raise status.PlanResolutionError(str(exc)) from exc
        if self.mode == "filter" and not episodes and not enum_errors:
            raise status.PlanResolutionError(
                "filter found no inspectable dataset; check input paths "
                "and declared format"
            )
        actual = sorted({ep.format or "" for ep in episodes})
        if self.mode == "format" and "mbdf" in actual:
            raise status.PlanResolutionError(
                "format mode only accepts source-format inputs; input "
                "includes MBDF, use mode=filter"
            )
        manifest_errors = list(enum_errors)
        # Episode failures mark report_complete without stopping others.
        for ep in list(episodes):
            try:
                ep.input_digest = inputs.compute_input_digest(
                    ep.uri, extra_paths=self._declared_inputs(ep)
                )
            except status.AuditionError as exc:
                manifest_errors.append(
                    {"input_id": ep.input_id, "error": str(exc)}
                )
                episodes.remove(ep)
        report_complete = not manifest_errors
        orchestrator = convert.ConvertOrchestrator(
            cache_dir=self.cache_dir or self._run_cache_dir(episodes),
            output_dir=self.output_dir,
        )
        # ---------- resume when the fingerprint matches ----------
        reuse: dict[str, reporting.EpisodeReport] = {}
        if resume_from is not None:
            reuse = self._resolve_resume(resume_from, episodes, instances)
        registry = chain_lib.ResultRegistry()
        plan_meta = {
            "plan_id": self._resolved_plan.plan_id,
            "version": self._resolved_plan.version,
            "purpose": self._resolved_plan.purpose,
            "mode": self.mode,
            "data_kind": self._resolved_plan.data_kind,
        }
        # Run-scope preflight stage: filter for MBDF/filter mode, else format.
        self._run_qc_stage = (
            "filter"
            if self.mode == "filter"
            or (
                episodes and all((ep.format or "") == "mbdf" for ep in episodes)
            )
            else "format"
        )

        # ---------- run-scope preflight chain ----------
        run_info = protocols.RunInfo(
            run_id=run_id,
            config={
                "mode": self.mode,
                "workers": self.workers,
                "strict": self.strict,
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "conversion_cache_dir": (
                    str(orchestrator.cache_dir)
                    if self._run_qc_stage == "format" and orchestrator.cache_dir
                    else None
                ),
                "converters": self._resolved_plan.converters,
                "convert_params": self._resolved_plan.convert_params,
            },
            environment={
                "python": platform.python_version(),
                "platform": platform.platform(),
                "audition": _version.__version__,
            },
            inputs=list(episodes),
            input_manifest=_manifest_entries(episodes),
            dataset_id=str(source),
        )
        run_chain_ctx = chain_lib.ChainContext(
            plan_meta=plan_meta,
            subject_id=run_id,
            run=run_info,
            all_input_ids=[e.input_id for e in episodes],
        )
        run_stamper = self._make_run_stamper(run_id)
        run_chain = chain_lib.ChainBuilder().build_run_chain(
            instances, registry, run_stamper, run_chain_ctx
        )
        run_chain.handle(run_chain_ctx)

        # format mode defers dataset checks to a later filter run.
        ds_instances = (
            []
            if self.mode == "format"
            else chain_lib.dataset_instances(instances)
        )
        accumulator = chain_lib.DatasetAccumulator(ds_instances)
        sink = accumulator.reduce if ds_instances else None
        by_id: dict[str, reporting.EpisodeReport] = {}
        for ep in episodes:  # Reused episodes: re-stamp only, do not re-run.
            if resume_from is None or ep.input_id not in reuse:
                continue
            prior = reuse[ep.input_id]
            ops = []
            for r in prior.operators:
                reused = dataclasses.replace(
                    r, run_id=run_id, reused_from_run_id=resume_from.run_id
                )
                ops.append(reused)
                registry.record(
                    "episode", ep.input_id, reused.instance_id, reused
                )
            by_id[ep.input_id] = dataclasses.replace(prior, operators=ops)
            self._emit(
                {
                    "type": "episode_completed",
                    "run_id": run_id,
                    "input_id": ep.input_id,
                    "reused": True,
                }
            )
        todo = [ep for ep in episodes if ep.input_id not in reuse]
        # Dataset map/reduce always reruns, including reused episodes.
        remap = (
            [ep for ep in episodes if ep.input_id in reuse]
            if ds_instances
            else []
        )
        if (todo or remap) and self.workers > 1:
            runner_wp = _runner_for_worker(
                self
            )  # Drop the unpickleable callback.
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context("spawn")
            )
            try:
                futures = [
                    pool.submit(
                        _episode_worker,
                        (
                            runner_wp,
                            ep,
                            instances,
                            orchestrator,
                            plan_meta,
                            run_id,
                            None,
                            self._sampled_for(ep, episodes, instances),
                        ),
                    )
                    for ep in todo
                ]
                futures += [
                    pool.submit(
                        _episode_worker,
                        (
                            runner_wp,
                            ep,
                            instances,
                            orchestrator,
                            plan_meta,
                            run_id,
                            by_id[ep.input_id].operators,
                            self._sampled_for(ep, episodes, instances),
                        ),
                    )
                    for ep in remap
                ]
                for fut in concurrent.futures.as_completed(futures):
                    input_id, ep_report, child_events, partials = fut.result()
                    for ev in (
                        child_events
                    ):  # Replay child events in completion order.
                        self._emit(ev)
                    for (
                        p
                    ) in partials:  # Incremental reduce on the parent process.
                        accumulator.reduce(p)
                    if (
                        ep_report is None
                    ):  # Remap path returns only map partials.
                        continue
                    for r in ep_report.operators:
                        registry.record("episode", input_id, r.instance_id, r)
                    by_id[input_id] = ep_report
                    self._emit(
                        {
                            "type": "episode_completed",
                            "run_id": run_id,
                            "input_id": input_id,
                            "overall_status": ep_report.summary.get(
                                "overall_status"
                            ),
                        }
                    )
            finally:
                # Active workers must finish before the cache is removed.
                pool.shutdown(wait=True, cancel_futures=True)
        else:
            for ep in remap:
                self._map_reused_episode(
                    ep,
                    instances,
                    by_id[ep.input_id].operators,
                    orchestrator,
                    plan_meta,
                    run_id,
                    sink,
                    sampled=self._sampled_for(ep, episodes, instances),
                )
            for ep in todo:
                ep_report = self._run_episode(
                    ep,
                    instances,
                    registry,
                    orchestrator,
                    plan_meta,
                    run_id,
                    dataset_sink=sink,
                    sampled=self._sampled_for(ep, episodes, instances),
                )
                by_id[ep.input_id] = ep_report
                self._emit(
                    {
                        "type": "episode_completed",
                        "run_id": run_id,
                        "input_id": ep.input_id,
                        "overall_status": ep_report.summary.get(
                            "overall_status"
                        ),
                    }
                )
        episode_reports = [by_id[e.input_id] for e in episodes]
        # ---------- dataset finalize once per instance ----------
        dataset_id = str(source)
        if ds_instances:
            ds_ctx = chain_lib.ChainContext(
                plan_meta=plan_meta,
                subject_id=dataset_id,
                run=run_info,
                all_input_ids=[e.input_id for e in episodes],
            )
            chain_lib.ChainBuilder().build_dataset_chain(
                instances,
                accumulator,
                registry,
                self._make_dataset_stamper(run_id, dataset_id),
            ).handle(ds_ctx)
        if self.mode == "format":
            self._defer_dataset_checks(instances, registry, run_id, dataset_id)
        # Reconcile: every planned instance must have a result.
        self._reconcile(
            episodes, instances, registry, run_id, dataset_id=dataset_id
        )
        # Sync reconciled rows into episode reports for consistent run counts.
        for er in episode_reports:
            results = registry.episode_results(er.input_id)
            if len(results) > len(er.operators):
                er.operators = results
                er.summary = {
                    "overall_status": reporting.compute_overall_status(results),
                    "counts": reporting.build_counts(results),
                    "by_target": reporting.target_summaries(results),
                }
        # Preflight results (run scope).
        run_instances = [
            i
            for i in instances
            if (i.info.scope if i.info else "episode") == "run"
        ]
        preflight_results = []
        for inst in run_instances:
            result = registry.get("run", run_id, inst.planned.instance_id)
            if result is not None:
                preflight_results.append(result)
        for r in registry.scope_results("run"):
            if r not in preflight_results:
                preflight_results.append(r)

        dataset_results = registry.scope_results("dataset")

        # Aggregate counts and overall status across all scopes.
        all_results = (
            preflight_results
            + registry.scope_results("episode")
            + dataset_results
        )
        overall = reporting.compute_overall_status(
            all_results, range_complete=report_complete
        )
        counts = reporting.build_counts(all_results)
        rr = reporting.RunReport(
            run_id=run_id,
            dataset_id=str(source),
            started_at=started_at,
            finished_at=_now(),
            run_status="completed",
            report_complete=report_complete,
            input_manifest=_manifest_entries(episodes),
            run_errors=manifest_errors,
            environment={
                "python": platform.python_version(),
                "platform": platform.platform(),
                "audition": _version.__version__,
            },
            plan_resolved=self._resolved_plan.to_dict(),
            chain_resolved={
                "instances": [
                    {
                        "instance_id": i.planned.instance_id,
                        "operator_id": i.planned.operator_id,
                        "scope": i.info.scope if i.info else None,
                        "resolved": i.info is not None,
                    }
                    for i in instances
                ]
            },
            config={
                "mode": self.mode,
                "workers": self.workers,
                "strict": self.strict,
                "converters": self._resolved_plan.converters,
                "convert_params": self._resolved_plan.convert_params,
            },
            preflight=preflight_results,
            episodes=episode_reports,
            dataset_checks=dataset_results,
            summary={
                "overall_status": overall,
                "counts": counts,
                "by_target": reporting.target_summaries(all_results),
                "by_stage": reporting.counts_by_stage(all_results),
                "report_complete": report_complete,
                # Warning index (does not change the verdict).
                "warnings": [
                    {
                        "scope": r.scope,
                        "subject_id": r.subject_id,
                        "instance_id": r.instance_id,
                        "operator_id": r.operator_id,
                        "code": w.get("code"),
                        "message": w.get("message"),
                    }
                    for r in all_results
                    for w in (r.warnings or [])
                ],
            },
        )
        rr.execution_fingerprint = _plan_fingerprint(
            episodes, instances, rr.plan_resolved
        )
        self._emit(
            {
                "type": "run_finished",
                "run_id": run_id,
                "overall_status": overall,
                "elapsed_ms": (time.monotonic() - t0) * 1000,
            }
        )
        return rr

    # ---------- resume ----------
    def _run_cache_dir(self, episodes: list[inputs.EpisodeInput]) -> str | None:
        """Returns a temporary conversion cache for runs without one.

        A run that converts source episodes needs a place for the products.
        When the caller gave no cache directory, a temporary one is created
        and removed when the run ends, so that nothing is written next to
        the source data and a conversion is reused within the run.
        """
        needs_conversion = self.mode != "filter" and any(
            (ep.format or "") != "mbdf" for ep in episodes
        )
        if not needs_conversion or self.output_dir:
            return None
        self._temporary_cache = tempfile.mkdtemp(prefix="audition-cache-")
        return self._temporary_cache

    def _remove_run_cache(self) -> None:
        """Removes the temporary conversion cache of the run, if any."""
        directory = getattr(self, "_temporary_cache", None)
        if directory:
            shutil.rmtree(directory, ignore_errors=True)
        self._temporary_cache = None

    def derive_profile(
        self,
        source: str,
        *,
        format: str | None = None,  # noqa: A002
        converter: str | None = None,
    ) -> dict:
        """Derives the automatic profile of `source` without running checks.

        Args:
            source: Path of the data.
            format: Input format; detected from the data when omitted.
            converter: Converter id; chosen by format when omitted.

        Returns:
            The profile dict that `profile="auto"` would apply.

        Raises:
            status.PlanResolutionError: If the format or converter cannot be
                resolved, an episode cannot be read, or episode bindings
                differ.
        """
        _require_local_source(source)
        conv_infos = registry_lib.discover_converters()
        self._validate_convert_params(conv_infos)
        try:
            episodes, errors = self._enumerate(
                source, names.canonical_format(format), converter, conv_infos
            )
            if errors:
                raise status.PlanResolutionError(errors[0]["error"])
        except status.PlanResolutionError:
            raise
        except status.AuditionError as exc:
            raise status.PlanResolutionError(str(exc)) from exc
        for ep in episodes:
            if (
                ep.format is not None
                and ep.format != "mbdf"
                and converter is not None
            ):
                self._resolved_plan.converters = {
                    **self._resolved_plan.converters,
                    ep.format: converter,
                }
        try:
            orchestrator = convert.ConvertOrchestrator(
                cache_dir=self.cache_dir or self._run_cache_dir(episodes),
                output_dir=self.output_dir,
            )
            profile = self._derive_profile(episodes, orchestrator, conv_infos)
        finally:
            self._remove_run_cache()
        if profile is None:
            raise status.PlanResolutionError(
                "cannot derive profile from data: no readable episode"
            )
        return profile

    def _derive_profile(
        self,
        episodes: list[inputs.EpisodeInput],
        orchestrator: convert.ConvertOrchestrator,
        conv_infos: list[registry_lib.ConverterInfo],
    ) -> dict | None:
        """Returns the common exportable profile, or None for empty input."""
        operator_ids = [po.operator_id for po in self._resolved_plan.operators]
        common = None
        for ep in episodes:
            uri: str | None = ep.uri
            if ep.format != "mbdf":
                ci, resolved = self._episode_converter(ep, conv_infos)
                uri = orchestrator.ensure(ep, ci, resolved).mbdf_uri
            try:
                if uri is None:
                    raise ValueError("no converted episode")
                inventory = autoprofile.inspect_episode(
                    mbdf_view.MbdfView(uri, ep.episode_id)
                )
                profile = autoprofile.build_profile(inventory, operator_ids)
            except Exception as exc:  # surface the episode at the API boundary
                raise status.PlanResolutionError(
                    f"cannot derive profile for {ep.input_id}: {exc}"
                ) from exc
            if common is not None and profile != common:
                raise status.PlanResolutionError(
                    "episodes require different profiles; inspect with "
                    "profile=auto or export a profile for one episode"
                )
            common = profile
        return common

    def _bind_episode_instances(
        self,
        view: protocols.EpisodeView | None,
        instances: list[chain_lib.ResolvedInstance],
    ) -> list[chain_lib.ResolvedInstance]:
        """Resolves automatic bindings against this episode's converted view."""
        if not isinstance(view, mbdf_view.MbdfView) or not instances:
            return instances
        inventory = autoprofile.inspect_episode(view)
        profile = autoprofile.build_profile(
            inventory, [inst.planned.operator_id for inst in instances]
        )
        plan = copy.deepcopy(self._resolved_plan)
        profile_lib.apply_profile(
            plan, profile, suite=self.suite or "", mode=self.mode
        )
        by_id = {po.instance_id: po for po in plan.operators}
        bound = []
        overrides = self.params or {}
        for inst in instances:
            po = by_id[inst.planned.instance_id]
            if inst.info is None:
                bound.append(inst)
                continue
            po.params.update(
                overrides.get(po.instance_id, overrides.get(po.operator_id, {}))
            )
            bound.append(
                inst
                if po == inst.planned
                else self._bind_instance(po, inst.info)
            )
        return bound

    def _resolve_resume(
        self,
        resume_from: reporting.RunReport,
        episodes: list[inputs.EpisodeInput],
        instances: list[chain_lib.ResolvedInstance],
    ) -> dict[str, reporting.EpisodeReport]:
        """Reuses completed episodes when the resume fingerprint matches.

        Uses the same algorithm as the first run (`_plan_fingerprint`).
        Dataset-scope results are never reused; map/reduce always reruns.
        A missing or mismatched fingerprint is rejected explicitly.
        """
        prior_fp = getattr(resume_from, "execution_fingerprint", None)
        if not prior_fp or not resume_from.input_manifest:
            raise status.PlanResolutionError(
                "resume_from report is incomplete or missing "
                "execution_fingerprint; refusing resume (re-run fully)"
            )
        current_fp = _plan_fingerprint(
            episodes, instances, self._resolved_plan.to_dict()
        )
        if current_fp != prior_fp:
            raise status.PlanResolutionError(
                "resume_from fingerprint mismatch: inputs or config "
                "changed; refusing resume (re-run fully)"
            )
        wanted = {e.input_id for e in episodes}
        reuse: dict[str, reporting.EpisodeReport] = {}
        for ep_report in resume_from.episodes:
            if not isinstance(ep_report, reporting.EpisodeReport):
                raise status.PlanResolutionError(
                    "resume_from report structure is corrupt (invalid "
                    "episodes); refusing resume"
                )
            ok = (
                ep_report.summary.get("overall_status") in ("pass", "warn")
                and bool(ep_report.operators)
                and all(
                    reporting.verification_status(r) == "complete"
                    for r in ep_report.operators
                )
            )
            if ok and ep_report.input_id in wanted:
                reuse[ep_report.input_id] = ep_report
        return reuse

    # ---------- episode ----------
    def _run_episode(
        self,
        ep: inputs.EpisodeInput,
        instances: list[chain_lib.ResolvedInstance],
        registry: chain_lib.ResultRegistry,
        orchestrator: convert.ConvertOrchestrator,
        plan_meta: dict,
        run_id: str,
        *,
        dataset_sink: Callable[[dict], None] | None = None,
        sampled: dict[str, bool] | None = None,
    ) -> reporting.EpisodeReport:
        record, ctx, conversion_handler = self._episode_setup(
            ep, orchestrator, plan_meta, sampled=sampled
        )
        stamper = self._make_stamper(run_id, ep)

        def record_skeleton(_ctx: chain_lib.ChainContext) -> None:
            # Record conversion/skeleton reports before aggregate.
            conv_report = _conversion_report(_ctx)
            if conv_report is not None:
                registry.record(
                    "episode",
                    ep.input_id,
                    conv_report.instance_id,
                    stamper(conv_report, ctx),
                )
            skel_report = _skeleton_report(
                record, registry.episode_results(ep.input_id)
            )
            if skel_report is not None:
                registry.record(
                    "episode",
                    ep.input_id,
                    skel_report.instance_id,
                    stamper(skel_report, ctx),
                )

        def bind_episode(
            instances: list[chain_lib.ResolvedInstance],
        ) -> list[chain_lib.ResolvedInstance]:
            try:
                return self._bind_episode_instances(
                    getattr(record, "_view", None), instances
                )
            except Exception as exc:  # noqa: BLE001 - retain episode diagnostics
                report = reporting.OperatorReport(
                    instance_id="__auto_profile__",
                    operator_id="AUTO-PROFILE",
                    execution_status="error",
                    summary=f"Could not bind episode profile: {exc}",
                    reason_code=status.AUTO_PROFILE_FAILED,
                    error={
                        "type": type(exc).__name__,
                        "kind": "configuration"
                        if isinstance(exc, status.PlanResolutionError)
                        else "infrastructure",
                        "message": str(exc),
                    },
                )
                registry.record(
                    "episode",
                    ep.input_id,
                    report.instance_id,
                    stamper(report, ctx),
                )
                return instances

        chain = chain_lib.ChainBuilder().build_episode_chain(
            instances,
            conversion_handler,
            registry,
            stamper,
            ctx,
            before_aggregate=record_skeleton,
            bind_after_conversion=bind_episode if self._auto_profile else None,
            dataset_sink=dataset_sink,
        )
        chain.handle(ctx)
        results = registry.episode_results(ep.input_id)
        ep_summary = {
            "overall_status": reporting.compute_overall_status(results),
            "counts": reporting.build_counts(results),
            "by_stage": reporting.counts_by_stage(results),
            "by_target": reporting.target_summaries(results),
        }
        conv_report = (
            ctx.conversion.report if ctx.conversion is not None else None
        )
        mbdf_uri = (
            ctx.conversion.mbdf_uri
            if ctx.conversion is not None and ep.format != "mbdf"
            else None
        )
        return reporting.EpisodeReport(
            input_id=ep.input_id,
            episode_id=ep.episode_id,
            uri=ep.uri,
            input_format=ep.format or "",
            input_digest=ep.input_digest,
            conversion=conv_report,
            operators=sorted(results, key=lambda r: r.instance_id or ""),
            summary=ep_summary,
            mbdf_uri=mbdf_uri,
        )

    def _map_reused_episode(
        self,
        ep: inputs.EpisodeInput,
        instances: list[chain_lib.ResolvedInstance],
        reused_reports: list[reporting.OperatorReport],
        orchestrator: convert.ConvertOrchestrator,
        plan_meta: dict,
        run_id: str,
        dataset_sink: Callable[[dict], None] | None,
        sampled: dict[str, bool] | None = None,
    ) -> None:
        """Remaps dataset operators for a reused episode.

        Reattaches views and conversion products (cache hits) without
        re-running episode operators; prior reports come from the reuse.
        """
        if dataset_sink is None:
            return
        _record, ctx, conversion_handler = self._episode_setup(
            ep, orchestrator, plan_meta, sampled=sampled
        )
        local = chain_lib.ResultRegistry()
        for r in reused_reports:
            local.record("episode", ep.input_id, r.instance_id, r)
        chain = chain_lib.ChainBuilder().build_episode_chain(
            chain_lib.dataset_instances(instances),
            conversion_handler,
            local,
            self._make_stamper(run_id, ep),
            ctx,
            dataset_sink=dataset_sink,
        )
        chain.handle(ctx)

    def _episode_setup(
        self,
        ep: inputs.EpisodeInput,
        orchestrator: convert.ConvertOrchestrator,
        plan_meta: dict,
        sampled: dict[str, bool] | None = None,
    ) -> tuple[
        protocols.EpisodeRecord,
        chain_lib.ChainContext,
        chain_lib.ConversionHandler,
    ]:
        """Builds the episode record, chain context and conversion handler."""
        record = protocols.EpisodeRecord(
            input_id=ep.input_id,
            episode_id=ep.episode_id,
            uri=ep.uri,
            format=ep.format or "",
            input_digest=ep.input_digest,
        )
        ctx = chain_lib.ChainContext(
            plan_meta=plan_meta,
            episode=record,
            subject_id=ep.input_id,
            sampled=dict(sampled or {}),
        )
        resolved_conv = None
        if ep.format == "mbdf":
            _attach_mbdf_view(
                record,
                ep.uri,
                ep.episode_id,
                self._resolved_plan.data_bindings.get("mbdf"),
                (self._resolved_plan.profile or {}).get("native_mbdf"),
            )
        else:
            # Non-MBDF: pre-resolve the converter and optional source view.
            # On failure the conversion handler falls back to the original
            # provider path on the chain, which reports the error itself.
            try:
                conv, resolved = self._episode_converter(
                    ep, registry_lib.discover_converters()
                )
            except Exception:  # noqa: BLE001 - reported by the chain provider
                _LOGGER.debug(
                    "converter pre-resolution failed for %s; deferring to "
                    "the conversion handler",
                    ep.input_id,
                    exc_info=True,
                )
            else:
                resolved_conv = self._open_source_view(
                    ep, record, conv, resolved
                )
        conversion_handler = self._make_conversion_handler(
            ep, orchestrator, resolved_conv=resolved_conv
        )
        return record, ctx, conversion_handler

    def _open_source_view(
        self,
        ep: inputs.EpisodeInput,
        record: protocols.EpisodeRecord,
        conv: registry_lib.ConverterInfo,
        resolved: dict,
    ) -> tuple[registry_lib.ConverterInfo, dict] | None:
        """Attaches the converter's source view to ``record``.

        Returns:
            The pre-resolved ``(converter, params)`` pair, or None when
            ``open_view`` raised an unexpected error. The error is logged and
            the conversion handler falls back to the provider path.
        """
        try:
            record._source_view = conv.cls().open_view(ep, resolved)
        except NotImplementedError:
            record._source_view = None
            return (conv, resolved)
        except Exception:  # noqa: BLE001 - logged, then fall back
            _LOGGER.warning(
                "converter %s failed in open_view for %s; continuing "
                "without a source view",
                conv.converter_id,
                record.input_id,
                exc_info=True,
            )
            return None
        if record._source_view is not None:
            record._source_view.data_bindings = copy.deepcopy(
                self._resolved_plan.data_bindings.get(record.format, {})
            )
        if self.mode == "filter":
            record._view = record._source_view
        return (conv, resolved)

    def _defer_dataset_checks(
        self,
        instances: list[chain_lib.ResolvedInstance],
        registry: chain_lib.ResultRegistry,
        run_id: str,
        dataset_id: str,
    ) -> None:
        """Records deferred dataset checks in format mode for reconciliation."""
        stamper = self._make_dataset_stamper(run_id, dataset_id)
        ctx = chain_lib.ChainContext(
            plan_meta={"mode": self.mode}, subject_id=dataset_id
        )
        for inst in chain_lib.dataset_instances(instances):
            po = inst.planned
            rep = reporting.OperatorReport(
                execution_status="not_applicable",
                reason_code=status.FILTER_STAGE_DEFERRED,
                summary=(
                    f"format mode does not run filter-stage dataset checks "
                    f"{po.instance_id}, "
                    "deferred to a separate run on conversion output "
                    "(mode=filter)"
                ),
                evidence={"qc_stage": "filter", "mode": "format"},
            )
            chain_lib._stamp_identity(rep, inst)
            registry.record(
                "dataset", dataset_id, po.instance_id, stamper(rep, ctx)
            )

    def _sampled_for(
        self,
        ep: inputs.EpisodeInput,
        episodes: list[inputs.EpisodeInput],
        instances: list[chain_lib.ResolvedInstance],
    ) -> dict[str, bool]:
        """Returns which sampling instances selected this episode.

        Sampling is computed over the full input list so count/ratio
        strategies stay meaningful across episodes.
        """
        universe = [e.input_id for e in episodes]
        if not universe:
            return {}
        return {
            i.planned.instance_id: ep.input_id in sampling.select(universe)
            for i in instances
            if (sampling := i.planned.sampling) is not None
            and sampling.strategy != "all"
            and (i.info.scope if i.info else "episode") == "episode"
        }

    def _declared_inputs(self, ep: inputs.EpisodeInput) -> list[str]:
        """Lists external input assets declared by the episode converter."""
        if ep.format == "mbdf":
            return []
        ci = None
        try:
            ci, resolved = self._episode_converter(
                ep, registry_lib.discover_converters()
            )
            return list(ci.cls().input_assets(ep, resolved) or [])
        except Exception:  # noqa: BLE001  # The conversion reports the error.
            _LOGGER.warning(
                "converter %s failed to declare its input assets for "
                "episode %s; the input digest omits them",
                ci.converter_id if ci else ep.format,
                ep.episode_id,
                exc_info=True,
            )
            return []

    def _make_conversion_handler(
        self,
        ep: inputs.EpisodeInput,
        orchestrator: convert.ConvertOrchestrator,
        resolved_conv: tuple[registry_lib.ConverterInfo, dict] | None = None,
    ) -> chain_lib.ConversionHandler:
        """Builds the conversion handler for one episode.

        `resolved_conv` is the optional pre-resolved converter and params.
        None means MBDF input or a failed pre-resolve; the provider then
        falls back to selecting the converter on the chain.
        """
        state: dict[str, Any] = {}

        def provider(ctx: chain_lib.ChainContext) -> None:
            if "done" in state:
                return
            state["done"] = True
            if ep.format == "mbdf" or self.mode == "filter":
                self._emit(
                    {
                        "type": "conversion_completed",
                        "run_id": None,
                        "input_id": ep.input_id,
                        "status": "not_applicable",
                    }
                )
                return
            if resolved_conv is not None:
                ci, resolved = resolved_conv  # Use the pre-resolved converter.
            else:
                # Fall back to plan.converters on the chain.
                conv_infos = registry_lib.discover_converters()
                ci, resolved = self._episode_converter(ep, conv_infos)
            outcome = orchestrator.ensure(ep, ci, resolved)
            ctx.conversion = outcome
            ctx.conversion_params = dict(resolved)
            self._emit(
                {
                    "type": "conversion_completed",
                    "run_id": None,
                    "input_id": ep.input_id,
                    "status": outcome.report.execution_status,
                    "cache_hit": outcome.cache_hit,
                }
            )
            if (
                outcome.report.execution_status == "completed"
                and ctx.episode is not None
            ):
                if outcome.mbdf_uri is None:
                    raise status.InfrastructureError(
                        "conversion completed without an MBDF output URI"
                    )
                _attach_mbdf_view(
                    ctx.episode,
                    outcome.mbdf_uri,
                    ep.episode_id,
                    self._resolved_plan.data_bindings.get("mbdf"),
                )

        return chain_lib.ConversionHandler(provider)

    def _make_stamper(
        self, run_id: str, ep: inputs.EpisodeInput
    ) -> chain_lib.Stamper:
        def stamp(
            report: reporting.OperatorReport, ctx: chain_lib.ChainContext
        ) -> reporting.OperatorReport:
            report.run_id = run_id
            report.episode_id = ep.episode_id
            report.input_digest = ep.input_digest
            report.subject_id = ep.input_id
            report.plan_id = self._resolved_plan.plan_id
            report.plan_version = self._resolved_plan.version
            report.purpose = self._resolved_plan.purpose
            report.checked_at = _now()
            report.recorded_at = _now()
            self._emit(
                {
                    "type": "operator_completed",
                    "run_id": run_id,
                    "input_id": ep.input_id,
                    "instance_id": report.instance_id,
                    "execution_status": report.execution_status,
                    "verdict": report.verdict,
                }
            )
            return report

        return stamp

    def _make_run_stamper(self, run_id: str) -> chain_lib.Stamper:
        def stamp(
            report: reporting.OperatorReport, ctx: chain_lib.ChainContext
        ) -> reporting.OperatorReport:
            report.run_id = run_id
            report.subject_id = run_id
            report.scope = "run"
            report.qc_stage = getattr(self, "_run_qc_stage", None)
            report.plan_id = self._resolved_plan.plan_id
            report.plan_version = self._resolved_plan.version
            report.purpose = self._resolved_plan.purpose
            report.checked_at = _now()
            report.recorded_at = _now()
            self._emit(
                {
                    "type": "operator_completed",
                    "run_id": run_id,
                    "input_id": None,
                    "instance_id": report.instance_id,
                    "execution_status": report.execution_status,
                    "verdict": report.verdict,
                }
            )
            return report

        return stamp

    def _make_dataset_stamper(
        self, run_id: str, dataset_id: str
    ) -> chain_lib.Stamper:
        def stamp(
            report: reporting.OperatorReport, ctx: chain_lib.ChainContext
        ) -> reporting.OperatorReport:
            report.run_id = run_id
            report.subject_id = dataset_id
            report.scope = "dataset"
            report.qc_stage = "filter"
            report.plan_id = self._resolved_plan.plan_id
            report.plan_version = self._resolved_plan.version
            report.purpose = self._resolved_plan.purpose
            report.checked_at = _now()
            report.recorded_at = _now()
            self._emit(
                {
                    "type": "operator_completed",
                    "run_id": run_id,
                    "input_id": None,
                    "dataset_id": dataset_id,
                    "instance_id": report.instance_id,
                    "execution_status": report.execution_status,
                    "verdict": report.verdict,
                }
            )
            return report

        return stamp

    def _reconcile(
        self,
        episodes: list[inputs.EpisodeInput],
        instances: list[chain_lib.ResolvedInstance],
        registry: chain_lib.ResultRegistry,
        run_id: str,
        *,
        dataset_id: str = "",
    ) -> None:
        """Fills missing planned results with MISSING_OPERATOR_RESULT.

        Expects one result per run instance, one per episode instance per
        input, and one per dataset instance.
        """
        ep_instances = [
            i
            for i in instances
            if (i.info.scope if i.info else "episode") == "episode"
        ]
        run_instances = [
            i
            for i in instances
            if (i.info.scope if i.info else "episode") == "run"
        ]
        for ep in episodes:
            for inst in ep_instances:
                existing = registry.get(
                    "episode", ep.input_id, inst.planned.instance_id
                )
                if existing is None:
                    registry.record(
                        "episode",
                        ep.input_id,
                        inst.planned.instance_id,
                        reporting.OperatorReport(
                            run_id=run_id,
                            instance_id=inst.planned.instance_id,
                            operator_id=inst.planned.operator_id,
                            subject_id=ep.input_id,
                            episode_id=ep.episode_id,
                            execution_status="error",
                            reason_code=status.MISSING_OPERATOR_RESULT,
                            summary=(
                                f"{inst.planned.instance_id} produced no "
                                "result; "
                                "framework fallback recorded"
                            ),
                            error={
                                "type": "FrameworkError",
                                "kind": "infrastructure",
                                "message": "missing operator result",
                            },
                        ),
                    )
        for inst in run_instances:
            existing = registry.get("run", run_id, inst.planned.instance_id)
            if existing is None:
                registry.record(
                    "run",
                    run_id,
                    inst.planned.instance_id,
                    reporting.OperatorReport(
                        run_id=run_id,
                        instance_id=inst.planned.instance_id,
                        operator_id=inst.planned.operator_id,
                        subject_id=run_id,
                        scope="run",
                        execution_status="error",
                        reason_code=status.MISSING_OPERATOR_RESULT,
                        summary=(
                            f"{inst.planned.instance_id} produced no result; "
                            "framework fallback recorded"
                        ),
                        error={
                            "type": "FrameworkError",
                            "kind": "infrastructure",
                            "message": "missing operator result",
                        },
                    ),
                )
        for inst in chain_lib.dataset_instances(instances):
            if (
                registry.get("dataset", dataset_id, inst.planned.instance_id)
                is None
            ):
                registry.record(
                    "dataset",
                    dataset_id,
                    inst.planned.instance_id,
                    reporting.OperatorReport(
                        run_id=run_id,
                        instance_id=inst.planned.instance_id,
                        operator_id=inst.planned.operator_id,
                        operator_version=inst.info.version
                        if inst.info
                        else None,
                        required=inst.planned.required,
                        subject_id=dataset_id,
                        scope="dataset",
                        execution_status="error",
                        reason_code=status.MISSING_OPERATOR_RESULT,
                        summary=(
                            f"{inst.planned.instance_id} "
                            f"produced no dataset-level result; "
                            "framework fallback recorded"
                        ),
                        error={
                            "type": "FrameworkError",
                            "kind": "infrastructure",
                            "message": "missing operator result",
                        },
                    ),
                )

    def _emit(self, event: dict) -> None:
        if self.on_event is not None:
            self.on_event(event)
