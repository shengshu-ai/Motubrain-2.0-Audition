# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Public entry points: inspect data, list plugins, derive a profile.

`inspect` is the one-call interface. Given only a path it detects the input
format, runs the `all` suite and binds the checks to the data through an
automatically derived profile:

    import audition

    report = audition.inspect("/data/my_dataset")
    print(report.summary["overall_status"])

Everything else is optional refinement: a different suite, a hand-written
profile, a list of operator ids, or a full inspection plan.
"""

from collections.abc import Callable
from typing import Any

from audition import reporting
from audition import status
from audition.formats import names
from audition.quality import plan as plan_lib
from audition.quality import registry
from audition.quality import runner as runner_lib

AUTO_PROFILE = runner_lib.AUTO_PROFILE
DEFAULT_SUITE = "all"


def discover() -> dict[str, Any]:
    """Returns an inventory of the installed operators, converters, suites."""
    return registry.discover()


def _default_ops_params(ops: list[str]) -> dict[str, dict[str, Any]]:
    """Returns the default suite parameters for the requested operators.

    `ops` runs one instance per operator. The default suite carries the
    parameter defaults that make an operator such as CAM-001 usable
    without repeating them on the command line.
    """
    bundle = registry.discover_suites().get(DEFAULT_SUITE)
    plan = getattr(bundle, "plan", None)
    if not isinstance(plan, plan_lib.InspectionPlan):
        return {}
    requested = {operator_id.upper(): operator_id for operator_id in ops}
    defaults: dict[str, dict[str, Any]] = {}
    for instance in plan.operators:
        key = requested.get(instance.operator_id.upper())
        if key is not None:
            defaults.setdefault(key, {}).update(instance.params)
    return defaults


def inspect(
    source: str,
    *,
    suite: str | None = None,
    profile: str | None = AUTO_PROFILE,
    plan: plan_lib.InspectionPlan | None = None,
    ops: list[str] | None = None,
    mode: str = "full",
    format: str | None = None,  # noqa: A002 - public keyword of the API.
    converter: str | None = None,
    params: dict[str, dict[str, Any]] | None = None,
    convert_params: dict[str, dict[str, Any]] | None = None,
    output_dir: str | None = None,
    cache_dir: str | None = None,
    workers: int = 1,
    strict: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    resume_from: reporting.RunReport | None = None,
    data_bindings: dict[str, Any] | None = None,
) -> reporting.RunReport:
    """Inspects a dataset and returns the run report.

    The scope of the inspection is given by exactly one of `suite`, `ops`
    and `plan`. With none of them the `all` suite is used.

    Args:
        source: Path of a dataset, an episode or a directory of episodes.
        suite: Name of an installed suite, such as `all` or `base`.
        profile: Dataset profile applied to the suite. `auto` applies the
            suite's only profile for the detected format when the dataset
            contains every camera that profile names. A declared MBDF signal
            list must identify that native layout: any native signal name,
            including a recorded `action`, is enough. A LeRobot column such
            as `observation.state` keeps inference. When no bundled profile
            matches, bindings come from the data. A suite profile name or
            the path of a YAML file uses that profile. None and `"none"`
            apply none. A profile can change parameters, declare checks
            inapplicable and set sampling; it cannot remove checks from a
            suite.
        plan: A complete inspection plan.
        ops: Operator ids to run with the default suite parameters for those
            operators.
        mode: `full` converts source data and runs every check, `format`
            stops after conversion and the source checks, and `filter`
            checks the input as it is.
        format: Input format; detected from the data when omitted.
        converter: Converter id; chosen by format when omitted.
        params: Parameter overrides keyed by instance id or operator id.
            They take priority over the profile.
        convert_params: Converter parameters keyed by input format.
        output_dir: Directory that receives the converted episodes.
        cache_dir: Conversion cache reused across runs. Without it a
            temporary cache is used and removed when the run ends.
        workers: Number of worker processes for episode checks.
        strict: Whether an operator that is not installed is an error
            instead of a per-instance result.
        on_event: Callback that receives progress events.
        resume_from: Report of an earlier run whose results are reused
            when inputs and configuration are unchanged.
        data_bindings: Bindings of logical data objects to native source
            fields, keyed by format, for checks that read source data
            without conversion.

    Returns:
        The report of the run.

    Raises:
        status.PlanResolutionError: If the arguments conflict or the plan,
            format or converter cannot be resolved.
    """
    format = names.canonical_format(format)  # noqa: A001
    if profile == "none":
        profile = None
    explicit_profile = profile not in (None, AUTO_PROFILE)
    if plan is not None and (suite is not None or explicit_profile):
        raise status.PlanResolutionError(
            "plan is mutually exclusive with suite/profile"
        )
    if suite is not None and ops is not None:
        raise status.PlanResolutionError("suite is mutually exclusive with ops")
    if explicit_profile and ops is not None:
        raise status.PlanResolutionError(
            "profile is mutually exclusive with ops: profile only "
            "adjusts a suite inventory"
        )
    if mode == "format" and format == "mbdf":
        raise status.PlanResolutionError(
            "format mode only accepts source-format inputs (use "
            "mode=filter for MBDF)"
        )
    if mode == "filter" and converter is not None:
        raise status.PlanResolutionError(
            "filter mode does not accept converter parameters"
        )
    if plan is not None or ops is not None:
        profile = None
    elif suite is None:
        suite = DEFAULT_SUITE
    if ops is not None and plan is None:
        defaults = _default_ops_params(ops)
        if defaults:
            merged = {key: dict(value) for key, value in defaults.items()}
            for key, value in (params or {}).items():
                merged.setdefault(key, {}).update(value)
            params = merged
    runner = runner_lib.Runner(
        plan=plan,
        ops=ops,
        suite=suite,
        profile=profile,
        params=params,
        convert_params=convert_params,
        output_dir=output_dir,
        cache_dir=cache_dir,
        workers=workers,
        strict=strict,
        on_event=on_event,
        mode=mode,
        data_bindings=data_bindings,
    )
    return runner.run(
        source, format=format, converter=converter, resume_from=resume_from
    )


def suggest_profile(
    source: str,
    *,
    suite: str = DEFAULT_SUITE,
    format: str | None = None,  # noqa: A002 - public keyword of the API.
    converter: str | None = None,
    convert_params: dict[str, dict[str, Any]] | None = None,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Derives the automatic profile of a dataset without running checks.

    Export requires every episode to yield the same automatic profile.
    It can be written to a YAML file, edited and passed back through the
    `profile` argument.

    Args:
        source: Path of a dataset, an episode or a directory of episodes.
        suite: Suite whose checks the profile binds.
        format: Input format; detected from the data when omitted.
        converter: Converter id; chosen by format when omitted.
        convert_params: Converter parameters keyed by input format.
        cache_dir: Conversion cache for reusing converted episodes.

    Returns:
        A profile dict with `params` and `inapplicable` sections.

    Raises:
        status.PlanResolutionError: If inputs cannot be read, the format or
            converter cannot be resolved, or episode profiles differ.
    """
    runner = runner_lib.Runner(
        suite=suite,
        profile=AUTO_PROFILE,
        convert_params=convert_params,
        cache_dir=cache_dir,
    )
    return runner.derive_profile(source, format=format, converter=converter)
