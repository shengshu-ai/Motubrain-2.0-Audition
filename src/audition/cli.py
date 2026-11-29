# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Command-line interface.

    audition inspect PATH            run the checks and print a summary
    audition profile PATH            print the automatically derived profile
    audition list                    list installed operators and converters

`audition inspect` needs nothing but a path: the input format is detected,
the `all` suite is run and the checks are bound to the data automatically.
The full report can be written as JSON with `--report`.
"""

import argparse
import collections
from collections.abc import Iterable, Sequence
import json
import pathlib
import sys
from typing import Any

import yaml

from audition import reporting
from audition import status
from audition.quality import api

_EXIT_OK = 0
_EXIT_QUALITY = 1
_EXIT_USAGE = 2
_MAX_LISTED_FINDINGS = 20
_MAX_LISTED_REASONS = 12
_SUMMARY_WIDTH = 100
# An error message carries the remedy, such as an install command.
_ERROR_WIDTH = 240
_STATE_ORDER = {"configuration_error": 0, "error": 0, "skipped": 2}
_VERDICT_COLUMNS = (
    "pass",
    "warn",
    "fail",
    "measured",
    "n/a",
    "skipped",
    "error",
)


class _UsageError(Exception):
    """An argument names a file that cannot be read or written."""


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser of the `audition` command."""
    parser = argparse.ArgumentParser(
        prog="audition",
        description=(
            "Data quality checks for LeRobot v2/v3, MCAP and MBDF data."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser(
        "inspect", help="run quality checks on a dataset"
    )
    _add_source_arguments(inspect)
    inspect.add_argument(
        "--profile",
        default=api.AUTO_PROFILE,
        help=(
            "'auto' (default; a bundled profile when the dataset has its "
            "cameras and a declared MBDF signal list looks native), a suite "
            "profile name, a YAML file, or 'none'"
        ),
    )
    inspect.add_argument(
        "--ops",
        nargs="+",
        metavar="ID",
        help=(
            "run only these operator ids instead of a suite, using the "
            "default suite parameters for them"
        ),
    )
    inspect.add_argument(
        "--mode",
        choices=("full", "format", "filter"),
        default="full",
        help="full: convert and check; format: source checks and "
        "conversion only; filter: check the input as it is",
    )
    inspect.add_argument(
        "--output-dir", help="directory that receives converted episodes"
    )
    inspect.add_argument(
        "--workers", type=int, default=1, help="worker processes"
    )
    inspect.add_argument(
        "--report", metavar="FILE", help="write the full report as JSON"
    )
    inspect.add_argument(
        "--quiet", action="store_true", help="print only the overall status"
    )

    profile = commands.add_parser(
        "profile", help="print the profile derived from a dataset"
    )
    _add_source_arguments(profile)
    profile.add_argument(
        "--output", "-o", metavar="FILE", help="write the profile as YAML"
    )

    listing = commands.add_parser(
        "list", help="list installed operators, converters and suites"
    )
    listing.add_argument(
        "--json", action="store_true", help="print the inventory as JSON"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line and returns the process exit status.

    Args:
        argv: Arguments without the program name; `sys.argv` when omitted.

    Returns:
        0 when the command succeeded and, for `inspect`, the data passed or
        only raised warnings; 1 when the inspection found failures or is
        incomplete; 2 when the arguments or the input could not be used.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inspect":
            return _run_inspect(args)
        if args.command == "profile":
            return _run_profile(args)
        return _run_list(args)
    except (status.PlanResolutionError, _UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_USAGE


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the arguments that describe the input data."""
    parser.add_argument(
        "source", help="dataset root, episode or directory of episodes"
    )
    parser.add_argument(
        "--suite", default=None, help="suite to run (default: all)"
    )
    parser.add_argument(
        "--format",
        dest="input_format",
        help="input format (lerobot, mcap, mbdf); detected when omitted",
    )
    parser.add_argument(
        "--convert-params",
        metavar="FILE",
        help="YAML or JSON file with converter parameters keyed by format",
    )
    parser.add_argument(
        "--cache-dir", help="conversion cache reused across runs"
    )


def _load_mapping(path: str | None) -> dict[str, Any] | None:
    """Loads a YAML or JSON mapping from a file."""
    if not path:
        return None
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise _UsageError(f"cannot read {path}: {exc}") from exc
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise _UsageError(f"{path} is not valid YAML/JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise status.PlanResolutionError(
            f"{path} must be a mapping (YAML/JSON object)"
        )
    return document


def _require_writable_target(path: str | None, option: str) -> None:
    """Rejects an output file whose directory does not exist.

    The check runs before the inspection, so that a mistyped path does not
    cost the results of a run that may take minutes.
    """
    if not path:
        return
    target = pathlib.Path(path)
    if target.is_dir():
        raise _UsageError(f"{option} {path} is a directory, not a file")
    if not target.parent.is_dir():
        raise _UsageError(
            f"{option} {path}: directory {target.parent} does not exist"
        )


def _run_inspect(args: argparse.Namespace) -> int:
    profile = None if args.profile == "none" else args.profile
    _require_writable_target(args.report, "--report")
    report = api.inspect(
        args.source,
        suite=args.suite,
        profile=profile,
        ops=args.ops,
        mode=args.mode,
        format=args.input_format,
        convert_params=_load_mapping(args.convert_params),
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    if args.report:
        try:
            with open(args.report, "w", encoding="utf-8") as file:
                report.write_json(file)
        except OSError as exc:
            # The run is done; show its summary before reporting the error.
            print(format_summary(report))
            raise _UsageError(f"cannot write {args.report}: {exc}") from exc
    overall = report.summary.get("overall_status")
    if args.quiet:
        print(overall)
    else:
        print(format_summary(report))
        if args.report:
            print(f"\nfull report: {args.report}")
    return _EXIT_OK if overall in ("pass", "warn") else _EXIT_QUALITY


def _run_profile(args: argparse.Namespace) -> int:
    _require_writable_target(args.output, "--output")
    profile = api.suggest_profile(
        args.source,
        suite=args.suite or api.DEFAULT_SUITE,
        format=args.input_format,
        convert_params=_load_mapping(args.convert_params),
        cache_dir=args.cache_dir,
    )
    text = yaml.safe_dump(profile, allow_unicode=True, sort_keys=False)
    if args.output:
        pathlib.Path(args.output).write_text(text, encoding="utf-8")
        print(f"profile written to {args.output}")
    else:
        print(text, end="")
    return _EXIT_OK


def _run_list(args: argparse.Namespace) -> int:
    inventory = api.discover()
    if args.json:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        return _EXIT_OK
    print(f"operators ({len(inventory['operators'])}):")
    for operator in sorted(
        inventory["operators"],
        key=lambda item: (item["operator_id"], item["variant_id"]),
    ):
        formats = ",".join(operator["supported_formats"])
        print(
            f"  {operator['operator_id']:<28} {operator['variant_id']:<8}"
            f" {operator['stage']:<13} {formats}"
        )
    print(f"converters ({len(inventory['converters'])}):")
    for converter in inventory["converters"]:
        print(
            f"  {converter['converter_id']:<28}"
            f" {converter['source_format']} -> {converter['target_format']}"
        )
    print(f"suites ({len(inventory['suites'])}):")
    for name, suite in sorted(inventory["suites"].items()):
        print(f"  {name:<28} {suite['description']}")
    return _EXIT_OK


def _column(report: reporting.OperatorReport) -> str:
    """Maps a report to its column in the summary table."""
    if report.execution_status == "completed":
        if report.result_kind == "measurement":
            return "measured"
        return report.verdict or "error"
    if report.execution_status == "not_applicable":
        return "n/a"
    return report.execution_status


def format_summary(report: reporting.RunReport) -> str:
    """Formats a run report as a human-readable summary.

    Args:
        report: Report returned by `audition.inspect`.

    Returns:
        A text with the overall status, one row per operator with the
        number of episodes per outcome, and the first failures and
        warnings.
    """
    results = [
        *report.preflight,
        *(r for episode in report.episodes for r in episode.operators),
        *report.dataset_checks,
    ]
    table: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for result in results:
        table[result.operator_id or result.instance_id or "?"][
            _column(result)
        ] += 1
    lines = [
        f"overall status : {report.summary.get('overall_status')}",
        f"episodes       : {len(report.episodes)}",
        f"checks planned : {report.summary.get('counts', {}).get('planned')}",
        "",
        f"{'operator':<30}"
        + "".join(f"{name:>9}" for name in _VERDICT_COLUMNS),
    ]
    for operator_id in sorted(table):
        counts = table[operator_id]
        lines.append(
            f"{operator_id:<30}"
            + "".join(
                f"{counts.get(name) or '-':>9}" for name in _VERDICT_COLUMNS
            )
        )
    findings = _grouped(
        result
        for result in results
        if _column(result) in ("fail", "warn", "error")
    )
    order = ("fail", "error", "warn")
    findings.sort(key=lambda group: order.index(_column(group[0])))
    if findings:
        lines.append("")
        lines.append("findings (failures first):")
    for group in findings[:_MAX_LISTED_FINDINGS]:
        result = group[0]
        lines.append(
            f"  [{_column(result):<5}] {result.operator_id} "
            f"{_subjects(group)}: {_text(result)}"
        )
    if len(findings) > _MAX_LISTED_FINDINGS:
        lines.append(
            f"  ... {len(findings) - _MAX_LISTED_FINDINGS} more; "
            "use --report for the full list"
        )
    if report.summary.get("overall_status") == "incomplete":
        lines.extend(_incomplete_explanation(report, results))
    return "\n".join(lines)


def _text(result: reporting.OperatorReport, width: int = 0) -> str:
    """Returns the one-line description of a result."""
    text = (result.summary or result.reason_code or "").replace("\n", " ")
    return text[: width or _SUMMARY_WIDTH]


def _grouped(
    results: Iterable[reporting.OperatorReport],
) -> list[list[reporting.OperatorReport]]:
    """Groups results that say the same thing about different subjects.

    A dataset-wide gap, such as an undeclared unit, repeats for every
    episode. Listing it once keeps the other findings visible.
    """
    groups: dict[tuple[str, str, str], list[reporting.OperatorReport]] = {}
    for result in results:
        key = (_column(result), result.operator_id or "", _text(result))
        groups.setdefault(key, []).append(result)
    return list(groups.values())


def _subjects(group: list[reporting.OperatorReport]) -> str:
    """Names the subject of a group, or counts them when there are several."""
    if len(group) == 1:
        return group[0].subject_id or ""
    return f"{len(group)} results, first {group[0].subject_id or '?'}"


def _incomplete_explanation(
    report: reporting.RunReport, results: list[reporting.OperatorReport]
) -> list[str]:
    """Explains why a run without failures is still not a pass.

    `incomplete` means the data was neither accepted nor rejected: some
    required check ran into an error, was skipped, or lacked the evidence
    to judge. The explanation lists those checks and says how to supply
    what they miss.
    """
    open_results = [
        result
        for result in results
        if result.required
        and result.selection == "selected"
        and result.execution_status != "not_applicable"
        and reporting.verification_status(result) != "complete"
    ]
    lines = ["", "why incomplete:"]
    if not report.report_complete:
        lines.append(
            "  some inputs could not be enumerated or read; see run_errors "
            "and input_manifest in the report"
        )
    if open_results:
        lines.append(
            f"  {len(open_results)} required result(s) are not fully "
            "verified, so the data is neither accepted nor rejected:"
        )
    states: dict[tuple[str, str], list[reporting.OperatorReport]] = {}
    for result in open_results:
        key = (
            result.operator_id or result.instance_id or "?",
            reporting.verification_status(result),
        )
        states.setdefault(key, []).append(result)
    # Causes before consequences: an error explains the skips that follow.
    ranked = sorted(
        states.items(),
        key=lambda item: (_STATE_ORDER.get(item[0][1], 1), item[0]),
    )
    for (operator_id, state), group in ranked[:_MAX_LISTED_REASONS]:
        width = _ERROR_WIDTH if "error" in state else _SUMMARY_WIDTH
        lines.append(
            f"    {operator_id:<28} {len(group):>4} {state:<12} "
            f"{_text(group[0], width)}"
        )
    if len(states) > _MAX_LISTED_REASONS:
        lines.append(
            f"    ... {len(states) - _MAX_LISTED_REASONS} more; use --report "
            "for the full list"
        )
    if len(lines) == 2:
        lines.append(
            "  a measurement was not consumed by a verified check; see the "
            "report for details"
        )
    if any(
        reporting.verification_status(result) in ("unverified", "partial")
        for result in open_results
    ):
        lines.extend(
            [
                "  Unverified/partial results have missing or insufficient "
                "evidence. See each check's details.",
                "  For missing declarations, export a profile with "
                "`audition profile SOURCE -o profile.yaml`,",
                "  add the parameters, then rerun with "
                "`--profile profile.yaml`.",
            ]
        )
    return lines


if __name__ == "__main__":
    sys.exit(main())
