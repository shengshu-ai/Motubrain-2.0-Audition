# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Shared helpers for the instruction structure and interval checks.

Covers reading ``instructions.json``, normalising its structure, strict
integer handling of the frame fields and deduction of the frame intervals.

Each operator decides exactly one property. When an operator meets a problem
that belongs to an earlier check (structure, integer types, deducibility), it
reports a warning and leaves the verdict on that problem to the operator that
owns it, so one defect is never failed twice.

Instruction levels: besides ``sub_instructions``, an MBDF
``instructions.json`` may carry further segment annotations at coarse, medium
or fine granularity. One operator instance applies the same check to every
level named in ``instruction_keys`` and merges the results into one report
(fail > warn > pass, failure summaries prefixed with the level name). The
default ``["sub_instructions"]`` yields the plain single-level result. A
non-default level that is absent from the file produces a warning for that
level.
"""

import json
import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status

INSTRUCTIONS_FILE = "instructions.json"
DEFAULT_KEY = "sub_instructions"
FRAME_FIELDS = ("start_frame", "end_frame", "frame_count")

FIELD_MISSING = "FMT_INSTRUCTION_FIELD_MISSING"
FRAME_NON_INT = "FMT_INSTRUCTION_FRAME_NON_INT"
INTERVAL_INVERTED = "FMT_INSTRUCTION_INTERVAL_INVERTED"
COVERAGE_GAP = "FMT_INSTRUCTION_COVERAGE_GAP"
FINAL_FRAME_MISMATCH = "FMT_INSTRUCTION_FINAL_FRAME_MISMATCH"

_SEVERITY = {"pass": 0, "warn": 1, "fail": 2}
# Marks "file not read yet". None cannot be used because it is a valid payload.
_UNLOADED = object()

_DescribedError = status.DataDefectError | status.EvidenceInsufficientError
_LevelOutcome = tuple[
    str, reporting.OperatorReport | None, _DescribedError | None
]


class UnparsablePayload:
    """Marks an ``instructions.json`` that is not valid JSON.

    Keeps a corrupt file distinguishable from a legitimate ``null`` payload.

    Attributes:
        error: Message of the parse error.
    """

    def __init__(self, error: str) -> None:
        self.error = error


class InstructionOperatorBase(protocols.Operator):
    """Base class of the instruction checks.

    Provides the shared declarations and parameters, reads
    ``instructions.json`` and merges per-level results. A subclass implements
    `_evaluate_one`, which decides a single instruction level. `evaluate`
    calls it once per entry of ``instruction_keys`` and exposes the level
    being decided as `current_key`, which the loading helpers (`load_raw`,
    `load_items`, `load_int_items`, `resolve`) read.

    Plan parameters (see `params_spec`):
        interval: ``closed`` when ``end_frame`` is the last frame of a
            segment, ``half_open`` when it is one past the last frame.
            Half-open ends are converted to closed ends before intervals are
            compared.
        subject_field: Segment field naming the acting subject. Read by
            FMT-030 only.
        expected_end_frame: Frame on which the last segment must end. Read by
            FMT-031 only.
        instructions_file: File name relative to the episode root.
        instruction_keys: Instruction levels to check.
        allow_implicit_single_segment: Whether one segment without any frame
            field covers the whole episode. Present when `uses_implicit`.
        enforce_full_video_coverage: Whether the segments must span the whole
            video. Present when `uses_enforce`.
        reference_camera: Camera whose video supplies the total frame count;
            empty to use ``frame_count`` of ``meta.json``. Present when
            `uses_total_frames`.

    Attributes:
        uses_implicit: Whether the subclass accepts
            ``allow_implicit_single_segment``.
        uses_enforce: Whether the subclass accepts
            ``enforce_full_video_coverage``.
        uses_total_frames: Whether the subclass accepts ``reference_camera``.
    """

    variant_id = "mbdf"
    version = "0.3.0"
    supported_formats = ("mbdf",)
    scope = "episode"
    stage = "post_convert"
    uses_implicit = False
    uses_enforce = False
    uses_total_frames = False

    # State of one `evaluate` call, which sets it and resets it on exit.
    _current_key: str = DEFAULT_KEY
    _payload_cache: Any = _UNLOADED
    _total_frames_cache: tuple[int, str] | None = None

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        properties: dict[str, dict[str, Any]] = {
            "interval": {
                "type": "string",
                "enum": ["closed", "half_open"],
                "default": "closed",
            },
            "subject_field": {"type": "string", "default": ""},
            "expected_end_frame": {
                "type": ["integer", "null"],
                "minimum": 0,
                "default": None,
            },
            "instructions_file": {
                "type": "string",
                "default": INSTRUCTIONS_FILE,
            },
            "instruction_keys": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "default": [DEFAULT_KEY],
            },
        }
        if cls.uses_implicit:
            properties["allow_implicit_single_segment"] = {
                "type": "boolean",
                "default": True,
            }
        if cls.uses_enforce:
            properties["enforce_full_video_coverage"] = {
                "type": "boolean",
                "default": True,
            }
        if cls.uses_total_frames:
            properties["reference_camera"] = {"type": "string", "default": ""}
        return {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares the instruction file and the optional reference video."""
        camera = self.params.get("reference_camera") or ""
        levels = ", ".join(self._instruction_keys())
        return protocols.AssetRequirements(
            json_files=(self._file_name(),),
            videos=(camera,) if camera else (),
            note=f"instructions.json instruction segments ({levels})",
        )

    @property
    def current_key(self) -> str:
        """The instruction level being decided.

        `evaluate` sets it for each level in turn. It is the default level
        when a loading helper is called outside `evaluate`.
        """
        return self._current_key

    def _file_name(self) -> str:
        """Returns the configured instruction file name."""
        return self.params.get("instructions_file") or INSTRUCTIONS_FILE

    def _instruction_keys(self) -> list[str]:
        """Returns the configured levels, deduplicated in request order.

        An empty or absent ``instruction_keys`` means the default level.
        """
        keys = list(
            dict.fromkeys(self.params.get("instruction_keys") or [DEFAULT_KEY])
        )
        return keys or [DEFAULT_KEY]

    def _interval(self) -> str:
        """Returns the configured interval convention of ``end_frame``."""
        return self.params.get("interval", "closed")

    def _allows_implicit(self) -> bool:
        """Returns whether one boundless segment may cover the episode."""
        return bool(self.params.get("allow_implicit_single_segment", True))

    def _enforces_coverage(self) -> bool:
        """Returns whether full video coverage is enforced."""
        return bool(self.params.get("enforce_full_video_coverage", True))

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Runs the check on every configured instruction level.

        With one level, the result of `_evaluate_one` is returned and its
        exceptions propagate unchanged. With several levels, the file is read
        once up front, so that a missing view or file still surfaces as one
        warning for the whole operator, and the per-level results are merged
        by `aggregate_key_results`.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The report of the single level, or the merged report of all
            levels.

        Raises:
            status.DataDefectError: If the single configured level has the
                defect this operator owns.
            status.EvidenceInsufficientError: If the file cannot be read, or
                the single configured level cannot be decided.
        """
        keys = self._instruction_keys()
        self._payload_cache = _UNLOADED
        self._total_frames_cache = None
        try:
            if len(keys) == 1:
                self._current_key = keys[0]
                return self._evaluate_one(ctx)
            return self._evaluate_levels(ctx, keys)
        finally:
            self._current_key = DEFAULT_KEY
            self._payload_cache = _UNLOADED
            self._total_frames_cache = None

    def _evaluate_levels(
        self, ctx: protocols.EvaluationContext, keys: list[str]
    ) -> reporting.OperatorReport:
        """Decides every level in `keys` and merges the outcomes."""
        self._load_file(ctx)
        outcomes: list[_LevelOutcome] = []
        for key in keys:
            self._current_key = key
            try:
                outcomes.append((key, self._evaluate_one(ctx), None))
            except (
                status.DataDefectError,
                status.EvidenceInsufficientError,
            ) as exc:
                outcomes.append((key, None, exc))
        return aggregate_key_results(outcomes)

    def _evaluate_one(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Decides the level named by `current_key`.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The report for that level.

        Raises:
            NotImplementedError: Always; subclasses override this method.
        """
        raise NotImplementedError

    def load_raw(self, ctx: protocols.EvaluationContext) -> Any:
        """Returns the raw payload of the current instruction level.

        For the default level the whole file payload is returned, because
        that level accepts several top-level shapes (see `normalize_items`).
        For any other level the result is ``{key: payload[key]}``.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The payload, or an `UnparsablePayload` when the file is not valid
            JSON. The caller decides whether that is a failure or a warning.

        Raises:
            status.EvidenceInsufficientError: If the view or the file is
                missing, or the file lacks the requested non-default level.
        """
        raw = self._load_file(ctx)
        key = self.current_key
        if key == DEFAULT_KEY or isinstance(raw, UnparsablePayload):
            return raw
        if not isinstance(raw, dict) or key not in raw:
            raise status.EvidenceInsufficientError(
                f"missing instruction level {key}",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={
                    "instruction_key": key,
                    "available_keys": sorted(raw)
                    if isinstance(raw, dict)
                    else [],
                },
                suggestion=(
                    "check the instruction_keys config, or add annotations "
                    "for this level"
                ),
            )
        return {key: raw[key]}

    def _load_file(self, ctx: protocols.EvaluationContext) -> Any:
        """Returns the whole file payload, read once per `evaluate` call."""
        if self._payload_cache is not _UNLOADED:
            return self._payload_cache
        raw = self._read_file(ctx)
        self._payload_cache = raw
        return raw

    def _read_file(self, ctx: protocols.EvaluationContext) -> Any:
        """Reads and parses the instruction file.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The parsed payload, or an `UnparsablePayload` for invalid JSON.

        Raises:
            status.EvidenceInsufficientError: If there is no view or the file
                is missing.
        """
        view = ctx.view
        if view is None:
            raise status.EvidenceInsufficientError(
                "no MBDF view; cannot read instructions.json",
                reason_code=status.EVIDENCE_INSUFFICIENT,
            )
        name = self._file_name()
        root = getattr(view, "_root", None)
        if root is not None:
            return _read_json_file(root / name, name)
        try:
            return view.load_json(name)
        except status.AuditionError as exc:
            raise status.EvidenceInsufficientError(
                f"missing instruction file {name}: {exc}",
                reason_code=status.MISSING_REQUIRED_ASSET,
                observed={"missing_file": name},
            ) from exc
        except ValueError as exc:
            return UnparsablePayload(str(exc))

    def load_items(
        self, ctx: protocols.EvaluationContext
    ) -> list[dict[str, Any]]:
        """Returns the structurally valid segments of the current level.

        This is the entry point of the checks that run after FMT-025. Any
        structural problem becomes a warning here, because FMT-025 owns the
        verdict on structure.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            One dict per segment, as produced by `normalize_items`.

        Raises:
            status.EvidenceInsufficientError: If the file cannot be read or
                parsed, or its structure is invalid.
        """
        raw = self.load_raw(ctx)
        if isinstance(raw, UnparsablePayload):
            raise status.EvidenceInsufficientError(
                f"instructions.json cannot be parsed: {raw.error}",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={"parse_error": raw.error},
                suggestion="see FMT-025",
            )
        items, problems = normalize_items(raw, self.current_key)
        if problems:
            raise status.EvidenceInsufficientError(
                "instructions.json structure invalid; this check cannot "
                "be evaluated",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={"problems": problems},
                suggestion="see FMT-025",
            )
        return items

    def load_int_items(
        self, ctx: protocols.EvaluationContext
    ) -> list[dict[str, Any]]:
        """Returns the segments with integer frame fields and closed ends.

        Frame fields that are absent or ``None`` are dropped from the
        returned segments. With ``interval="half_open"`` every explicit
        ``end_frame`` is decremented by one, so that the callers only deal
        with closed intervals.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            A copy of each segment with validated frame fields.

        Raises:
            status.EvidenceInsufficientError: If the segments cannot be
                loaded, or a frame field is not a strict integer. FMT-027
                owns the verdict on integer types.
        """
        items = self.load_items(ctx)
        converted, bad_fields = cast_items(items)
        if bad_fields:
            raise status.EvidenceInsufficientError(
                "instruction frame fields not integer-convertible; this "
                "check cannot be evaluated",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={"bad_fields": bad_fields},
                suggestion="see FMT-027",
            )
        if self._interval() == "half_open":
            for item in converted:
                if item.get("end_frame") is not None:
                    item["end_frame"] -= 1
        return converted

    def total_frames(self, ctx: protocols.EvaluationContext) -> tuple[int, str]:
        """Returns the total frame count of the episode and its source.

        The count is the frame count of the ``reference_camera`` video when
        that parameter is set, and ``frame_count`` of ``meta.json``
        otherwise. It is read once per `evaluate` call.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The frame count and a label naming where it was read from.

        Raises:
            status.EvidenceInsufficientError: If the source cannot be read or
                the count is not a positive integer.
            status.DependencyMissingError: If the video backend is missing.
        """
        if self._total_frames_cache is not None:
            return self._total_frames_cache
        camera = self.params.get("reference_camera") or ""
        view = ctx.view
        if camera:
            count = _video_frame_count(view, camera)
            source = f"video:{camera}"
        else:
            count = _meta_frame_count(view)
            source = "meta.frame_count"
        count = safe_int(count)
        if count is None or count <= 0:
            raise status.EvidenceInsufficientError(
                f"total frame count unknown or invalid ({source}); frame "
                "alignment cannot be evaluated",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={"total_frames_source": source},
                suggestion="write frame_count to meta.json, or configure "
                "reference_camera",
            )
        self._total_frames_cache = (count, source)
        return count, source

    def resolve(
        self, ctx: protocols.EvaluationContext
    ) -> tuple[list[list[int]], dict[str, Any]]:
        """Deduces the closed interval of every segment of the current level.

        Args:
            ctx: Evaluation context holding the episode view.

        Returns:
            The ``[start, end]`` pairs and the deduction details described in
            `resolve_items`.

        Raises:
            status.EvidenceInsufficientError: If the segments cannot be
                loaded or their boundaries cannot be deduced.
        """
        return self.resolve_items(ctx, self.load_int_items(ctx))

    def resolve_items(
        self, ctx: protocols.EvaluationContext, items: list[dict[str, Any]]
    ) -> tuple[list[list[int]], dict[str, Any]]:
        """Deduces the closed interval of each of the given segments.

        Args:
            ctx: Evaluation context, used when the total frame count is
                needed.
            items: Segments from `load_int_items`.

        Returns:
            The ``[start, end]`` pairs, and a dict with the total frame count
            and its source (both ``None`` when not needed), whether the
            segments form an implicit single segment, and the configured
            interval convention.

        Raises:
            status.EvidenceInsufficientError: If no segment has a frame field
                and the implicit single segment does not apply, which FMT-026
                reports, or if the total frame count is needed but unknown.
        """
        implicit = is_implicit_single(items)
        deducible = has_any_boundary(items) or (
            implicit and self._allows_implicit()
        )
        if not deducible:
            raise status.EvidenceInsufficientError(
                "instruction boundaries not derivable; this check cannot "
                "be evaluated",
                reason_code=status.EVIDENCE_INSUFFICIENT,
                observed={"n_segments": len(items)},
                suggestion="see FMT-026",
            )
        total, source = (None, None)
        if needs_total_frames(items):
            total, source = self.total_frames(ctx)
        return deduce_ranges(items, total), {
            "total_frames": total,
            "total_frames_source": source,
            "implicit_single_segment": implicit,
            "input_interval": self._interval(),
        }

    @staticmethod
    def passed(
        summary: str, observed: dict[str, Any] | None = None, **kwargs: Any
    ) -> reporting.OperatorReport:
        """Builds a completed report with a passing verdict.

        Args:
            summary: Report summary.
            observed: Measured values to record.
            **kwargs: Further fields forwarded to `OperatorReport.make`.

        Returns:
            The passing report.
        """
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary=summary,
            observed=observed,
            **kwargs,
        )


def aggregate_key_results(
    outcomes: list[_LevelOutcome],
) -> reporting.OperatorReport:
    """Merges per-level outcomes into one report.

    The merged verdict is the most severe one (fail > warn > pass). The
    reason code and summary of the report come from the first level that has
    that verdict. Failure summaries are prefixed with ``[level]``.

    Args:
        outcomes: One ``(level, report, exception)`` triple per level, where
            exactly one of the report and the exception is set.

    Returns:
        The merged report. ``observed["per_key"]`` holds the verdict, reason
        code and summary of each level, ``details["per_key"]`` the observed
        values and details.
    """
    per_key: dict[str, dict[str, Any]] = {}
    per_key_detail: dict[str, dict[str, Any]] = {}
    failures: list[reporting.FailureDescription] = []
    # Entries are (severity, level, reason code, summary).
    ranked: list[tuple[int, str, str | None, str]] = []
    for key, report, exc in outcomes:
        if exc is not None:
            is_defect = isinstance(exc, status.DataDefectError)
            verdict = "fail" if is_defect else "warn"
            reason, summary = exc.reason_code, exc.message
            failures.append(_failure_from_error(key, exc))
            per_key_detail[key] = {"observed": exc.observed}
        else:
            verdict = report.verdict
            reason, summary = report.reason_code, report.summary
            failures.extend(
                _prefixed_failure(key, failure) for failure in report.failures
            )
            per_key_detail[key] = {
                "observed": report.observed,
                "details": report.details,
            }
        per_key[key] = {
            "verdict": verdict,
            "reason_code": reason,
            "summary": summary,
        }
        ranked.append((_SEVERITY[verdict], key, reason, summary))
    keys = [key for key, _, _ in outcomes]
    worst = max(entry[0] for entry in ranked)
    verdict = {0: "pass", 1: "warn", 2: "fail"}[worst]
    observed = {"instruction_keys": keys, "per_key": per_key}
    details = {"per_key": per_key_detail}
    if verdict == "pass":
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            summary=(
                f"all {len(keys)} instruction levels passed ({', '.join(keys)})"
            ),
            observed=observed,
            details=details,
        )
    _, key, reason, summary = next(
        entry for entry in ranked if entry[0] == worst
    )
    not_passed = [
        level for level, entry in per_key.items() if entry["verdict"] != "pass"
    ]
    more = (
        f"; {len(not_passed)}/{len(keys)} levels did not pass"
        if len(not_passed) > 1
        else ""
    )
    return reporting.OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="rework" if verdict == "fail" else "warn",
        reason_code=reason,
        summary=f"instruction level {key}: {summary}{more}",
        failures=failures,
        observed=observed,
        details=details,
    )


def _failure_from_error(
    key: str, exc: _DescribedError
) -> reporting.FailureDescription:
    """Converts the exception raised for one level into a failure entry."""
    return reporting.FailureDescription(
        summary=f"[{key}] {exc.message}",
        detail=f"instruction level {key}: {exc.message}",
        reason_code=exc.reason_code,
        observed={"instruction_key": key, **(exc.observed or {})},
        thresholds=exc.thresholds,
        evidence=exc.evidence,
        impact=exc.impact,
        suggestion=exc.suggestion,
    )


def _prefixed_failure(
    key: str, failure: reporting.FailureDescription
) -> reporting.FailureDescription:
    """Returns a copy of `failure` labelled with its instruction level."""
    return reporting.FailureDescription(
        **{
            **failure.to_json_dict(),
            "summary": f"[{key}] {failure.summary}",
            "detail": f"instruction level {key}: {failure.detail}",
        }
    )


def _read_json_file(path: pathlib.Path, name: str) -> Any:
    """Reads and parses a JSON file of an episode directory.

    Args:
        path: Location of the file.
        name: File name to report when the file is missing.

    Returns:
        The parsed payload, or an `UnparsablePayload` when the content is not
        valid UTF-8 JSON.

    Raises:
        status.EvidenceInsufficientError: If the file does not exist. The
            reason code is ``MISSING_REQUIRED_ASSET``.
    """
    if not path.is_file():
        raise status.EvidenceInsufficientError(
            f"missing instruction file {name}",
            reason_code=status.MISSING_REQUIRED_ASSET,
            observed={"missing_file": name},
            suggestion="the converter must write instructions.json; absence is "
            "adjudicated by FLT-001",
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return UnparsablePayload(str(exc))


def _video_frame_count(view: protocols.EpisodeView, camera: str) -> Any:
    """Returns the frame count that the view reports for a camera video.

    Raises:
        status.EvidenceInsufficientError: If the video cannot be read.
        status.DependencyMissingError: If the video backend is missing.
    """
    try:
        return view.video_info(camera)["n_frames"]
    except status.DependencyMissingError:
        raise
    except (status.AuditionError, KeyError, OSError) as exc:
        raise status.EvidenceInsufficientError(
            f"reference camera {camera} video unreadable; total frame "
            f"count unknown: {exc}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
            observed={"reference_camera": camera},
        ) from exc


def _meta_frame_count(view: protocols.EpisodeView) -> Any:
    """Returns ``frame_count`` of ``meta.json``, or ``None`` when absent.

    Raises:
        status.EvidenceInsufficientError: If ``meta.json`` cannot be read.
    """
    try:
        return view.meta.get("frame_count")
    except (status.AuditionError, ValueError) as exc:
        raise status.EvidenceInsufficientError(
            f"meta.json unreadable; total frame count unknown: {exc}",
            reason_code=status.EVIDENCE_INSUFFICIENT,
        ) from exc


def normalize_items(
    raw: Any,
    key: str = DEFAULT_KEY,
    *,
    missing_fields: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalises an instruction payload into a list of segment dicts.

    Accepted shapes are a string, a list of strings and dicts, a dict with an
    ``instruction`` key, and a dict holding the list under
    ``sub_instructions`` or its alias ``sub_instruction``. The following are
    deliberately reported as problems instead of being coerced to text:
    ``null``, a top level that is not a string, list or dict, an entry that
    is neither a string nor a dict, an empty list, and a dict entry without
    ``instruction``.

    For a non-default `key` the payload has the shape ``{key: [...]}``; no
    alias applies and the problems are labelled with the level name.

    Args:
        raw: Payload as returned by `InstructionOperatorBase.load_raw`.
        key: Instruction level being normalised.
        missing_fields: Optional output list. The path of every absent field
            (the level itself, or the ``instruction`` of an entry) is
            appended, which lets the caller tell absence from malformed
            content.

    Returns:
        The segments and the problems. The segments hold a copy of each dict
        entry and ``{"instruction": text}`` for each string entry. The
        problems are empty for a valid payload.
    """
    entries, problems = _segment_entries(raw, key, missing_fields)
    if problems:
        return [], problems
    if not entries:
        return [], [f"{key} is an empty list"]
    items: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if isinstance(entry, str):
            items.append({"instruction": entry})
        elif isinstance(entry, dict):
            if entry.get("instruction") is None:
                if missing_fields is not None:
                    missing_fields.append(f"{key}[{index}].instruction")
                problems.append(f"{key}[{index}] lacks an instruction text key")
            items.append(dict(entry))
        else:
            problems.append(
                f"{key}[{index}] has an invalid type: {type(entry).__name__}"
            )
    return items, problems


def _segment_entries(
    raw: Any, key: str, missing_fields: list[str] | None
) -> tuple[list[Any], list[str]]:
    """Extracts the unvalidated list of segment entries from a payload.

    Args:
        raw: Payload of one instruction level.
        key: Instruction level being normalised.
        missing_fields: Optional output list; `key` is appended when the
            payload is a dict that holds neither the level nor a single
            instruction.

    Returns:
        The entries and an empty problem list, or no entries and the problem
        that prevents extraction.
    """
    if isinstance(raw, list):
        return raw, []
    if isinstance(raw, str):
        return [raw], []
    if not isinstance(raw, dict):
        return [], [f"invalid top-level payload type: {type(raw).__name__}"]
    aliases = (
        ("sub_instructions", "sub_instruction")
        if key == DEFAULT_KEY
        else (key,)
    )
    found = next((alias for alias in aliases if alias in raw), None)
    if found is not None:
        entries = raw[found]
        if not isinstance(entries, list):
            return [], [f"{found} must be a list, got {type(entries).__name__}"]
        return entries, []
    if "instruction" in raw:
        return [raw], []
    if missing_fields is not None:
        missing_fields.append(key)
    return [], [f"top-level object has neither {key} nor an instruction key"]


def safe_int(value: Any) -> int | None:
    """Returns `value` if it is a strict integer, else ``None``.

    Strings, floats and booleans are never coerced.
    """
    return value if type(value) is int else None


def cast_items(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validates the frame fields of every segment as strict integers.

    A frame field that is absent or ``None`` counts as not given and is
    removed from the copy.

    Args:
        items: Segments from `normalize_items`.

    Returns:
        A copy of each segment, and one ``{"index", "field", "value"}`` entry
        for every frame field that is not a strict integer.
    """
    converted: list[dict[str, Any]] = []
    bad_fields: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        segment = dict(item)
        for field in FRAME_FIELDS:
            value = item.get(field)
            if value is None:
                segment.pop(field, None)
                continue
            number = safe_int(value)
            if number is None:
                bad_fields.append(
                    {"index": index, "field": field, "value": _jsonable(value)}
                )
            else:
                segment[field] = number
        converted.append(segment)
    return converted, bad_fields


def _jsonable(value: Any) -> Any:
    """Returns `value` if it serialises to JSON, else its ``repr``."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def has_any_boundary(items: list[dict[str, Any]]) -> bool:
    """Returns whether at least one segment carries a frame field."""
    return any(
        item.get(field) is not None for item in items for field in FRAME_FIELDS
    )


def is_implicit_single(items: list[dict[str, Any]]) -> bool:
    """Returns whether there is exactly one segment without frame fields."""
    return len(items) == 1 and not has_any_boundary(items)


def needs_total_frames(items: list[dict[str, Any]]) -> bool:
    """Returns whether interval deduction needs the total frame count.

    That is the case when no segment has a frame field (the implicit single
    segment), and when a segment has neither an end nor a frame count and no
    later segment has an explicit start.
    """
    if not has_any_boundary(items):
        return True
    starts = [item.get("start_frame") for item in items]
    for index, item in enumerate(items):
        if (
            item.get("end_frame") is None
            and item.get("frame_count") is None
            and all(start is None for start in starts[index + 1 :])
        ):
            return True
    return False


def deduce_ranges(
    items: list[dict[str, Any]], total: int | None
) -> list[list[int]]:
    """Deduces the closed ``[start, end]`` interval of every segment.

    Nothing is validated; the frame fields must already be integers. A
    missing start is ``end - frame_count + 1`` when both are given, otherwise
    the frame after the end of the previous segment (frame 0 for the first
    segment). A missing end is ``start + frame_count - 1`` when the count is
    given, otherwise the frame before the next explicit start, otherwise the
    last frame of the episode.

    Args:
        items: Segments from `cast_items`.
        total: Total frame count. Required when `needs_total_frames` holds.

    Returns:
        One ``[start, end]`` pair per segment.
    """
    if not has_any_boundary(items):
        # Callers only get here with the implicit single segment.
        return [[0, total - 1]] * len(items)
    starts = [item.get("start_frame") for item in items]
    ranges: list[list[int]] = []
    previous_end = -1
    for index, item in enumerate(items):
        start = starts[index]
        end = item.get("end_frame")
        count = item.get("frame_count")
        if start is None:
            start = (
                end - count + 1
                if end is not None and count is not None
                else previous_end + 1
            )
        if end is None:
            if count is not None:
                end = start + count - 1
            else:
                next_start = next(
                    (
                        later
                        for later in starts[index + 1 :]
                        if later is not None
                    ),
                    None,
                )
                end = next_start - 1 if next_start is not None else total - 1
        ranges.append([start, end])
        previous_end = end
    return ranges


def fail(
    message: str,
    code: str,
    observed: dict[str, Any],
    *,
    n_affected: int,
    n_total: int,
    suggestion: str = "",
) -> status.DataDefectError:
    """Builds the `DataDefectError` of an instruction defect.

    The impact records the number and ratio of affected segments, for which
    the mapping between instruction segments and video frames cannot be
    trusted.

    Args:
        message: Failure summary.
        code: Reason code of the defect.
        observed: Measured values that show the defect.
        n_affected: Number of affected segments.
        n_total: Number of segments checked.
        suggestion: Hint on how to repair the data.

    Returns:
        The exception, for the caller to raise.
    """
    ratio = round(n_affected / n_total, 6) if n_total else 1.0
    return status.DataDefectError(
        message,
        reason_code=code,
        observed=observed,
        impact={
            "affected_segments": n_affected,
            "n_segments": n_total,
            "ratio": ratio,
        },
        suggestion=suggestion,
    )
