# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Core protocols: operators, converters, episode views and contexts.

Defines the base classes that plug-ins subclass (`Operator`,
`DatasetOperator`, `Converter` and `EpisodeView`), the declarations, payloads
and contexts exchanged between the framework and the plug-ins, and the
validators for operator classes and operator parameters.

The module does not import torch. Class-level metadata is declared as class
variables so that the registry can read it without instantiating a class.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Mapping
import dataclasses
import math
import pathlib
from typing import TYPE_CHECKING, Any, ClassVar

from audition import dataview
from audition import reporting
from audition import status

if TYPE_CHECKING:
    # `audition.formats.inputs` imports this module, so importing it at run
    # time would create an import cycle.
    from audition.formats import inputs as inputs_lib

VALID_SCOPES = ("episode", "run", "dataset")
VALID_STAGES = ("pre_convert", "post_convert", "aggregate")

# Evidence modalities of a source view. A pre-conversion operator declares
# the modalities it needs, and the source view provides those that are both
# declared and actually present. When a declared modality is absent, the
# framework reports the check as not applicable; it is not a data defect.
MODALITY_CAMERA_CALIBRATION = "CAMERA_CALIBRATION"
MODALITY_VIDEO = "VIDEO"
MODALITY_KEYPOINTS = "KEYPOINTS"
MODALITY_CAMERA_QUATERNIONS = "CAMERA_QUATERNIONS"
MODALITY_IMU = "IMU"
SOURCE_MODALITIES = (
    MODALITY_CAMERA_CALIBRATION,
    MODALITY_VIDEO,
    MODALITY_KEYPOINTS,
    MODALITY_CAMERA_QUATERNIONS,
    MODALITY_IMU,
)


@dataclasses.dataclass
class OutputSelection:
    """Selection of the optional outputs of one operator instance.

    The selection controls additional diagnostics only. The fixed fields of
    a result can never be removed.

    Attributes:
        extra_metrics: Names of the additional metrics to report.
        extra_evidence: Names of the additional evidence items to attach.
    """

    extra_metrics: tuple[str, ...] = ()
    extra_evidence: tuple[str, ...] = ()


@dataclasses.dataclass
class AssetRequirements:
    """Declaration of the assets one operator instance reads.

    The declaration is derived from the validated parameters of the
    instance, so the inputs of an operator are specified per instance.

    Attributes:
        signals: Signal keys in the state container.
        cameras: Camera keys in the camera container.
        videos: Video paths relative to the episode root.
        json_files: JSON files relative to the episode root.
        pt_files: Tensor container files relative to the episode root.
        timelines: Identifiers of the timelines.
        validity: Names of the validity masks.
        mappings: Identifiers of the timeline mappings.
        artifacts: Other files produced by the conversion.
        topics: Message topics of a source format that stores messages.
        columns: Table columns of a source format that stores tables.
        modalities: Evidence modalities of the source view; members of
            `SOURCE_MODALITIES`. When one is absent the check is reported as
            not applicable.
        source_view: Whether the operator reads the view of the source
            format instead of the converted episode.
        view_required: Whether the operator needs a view of the converted
            episode.
        conversion_report: Whether the operator needs the conversion report
            of the current run.
        note: Free-form remark about the requirements.
        objects: Logical data objects the instance reads, declared by
            reference in addition to the name-based fields above. Their
            access states can be inspected with
            `dataview.DataView.describe_requirements`, which returns access
            states and applies no verdict policy.
    """

    signals: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    videos: tuple[str, ...] = ()
    json_files: tuple[str, ...] = ()
    pt_files: tuple[str, ...] = ()
    timelines: tuple[str, ...] = ()
    validity: tuple[str, ...] = ()
    mappings: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    source_view: bool = False
    view_required: bool = True
    conversion_report: bool = False
    note: str = ""
    objects: tuple[dataview.DataRef, ...] = ()


@dataclasses.dataclass
class SignalSpec:
    """Declared semantics of one signal.

    Attributes:
        unit: Physical unit, or None when it is not declared.
        frame: Coordinate frame, or None when it is not declared.
        role: Role of the signal: ``state``, ``control`` or
            ``derived_action``; None when it is not declared.
        source: Where the signal comes from, or None when it is not
            declared.
    """

    unit: str | None = None
    frame: str | None = None
    role: str | None = None
    source: str | None = None


@dataclasses.dataclass
class CameraPayload:
    """Calibration of one camera.

    Attributes:
        intrinsic: Intrinsic matrix; a tensor of shape [3, 3].
        extrinsic: Extrinsic matrices over time; a tensor of shape
            [T, 4, 4], or None when there are none.
        calibration: Additional calibration declared by the converter, such
            as the distortion model and its coefficients; None when nothing
            is declared.
    """

    intrinsic: Any
    extrinsic: Any | None = None
    calibration: dict[str, Any] | None = None


@dataclasses.dataclass
class TimelinePayload:
    """Timestamps of one timeline.

    Attributes:
        timeline_id: Identifier of the timeline.
        clock_id: Identifier of the clock the timestamps were taken from.
        unit: Unit of the timestamps.
        timestamp_ns: Timestamp of every sample, in nanoseconds.
        source_index: Index of every sample in the source data.
        is_sensor_timestamp: Whether the timestamps were taken by the sensor
            itself instead of being assigned on receipt or synthesised.
    """

    timeline_id: str
    clock_id: str
    unit: str
    timestamp_ns: list[int]
    source_index: list[int]
    is_sensor_timestamp: bool


@dataclasses.dataclass
class ValidityPayload:
    """Validity mask of one signal.

    Attributes:
        signal: Key of the signal the mask belongs to.
        rle: Valid samples as ``[start, end]`` intervals with both ends
            included.
        note: Free-form remark about the mask.
    """

    signal: str
    rle: list[list[int]]
    note: str = ""


@dataclasses.dataclass
class TimelineMapping:
    """Index mapping from a source timeline to a target timeline.

    Attributes:
        mapping_id: Identifier of the mapping.
        source_axis: Name of the source timeline.
        target_axis: Name of the target timeline.
        intervals: Matched index ranges, each of the form
            ``{"source": [start, end], "target": [start, end]}``.
        max_time_error_ns: Largest time error over all target samples, in
            nanoseconds, or None when it is unknown.
        coverage_gaps: Closed ``[start, end]`` intervals on the target axis
            that have no acceptable source sample.
    """

    mapping_id: str
    source_axis: str
    target_axis: str
    intervals: list[dict[str, Any]]
    max_time_error_ns: int | None = None
    coverage_gaps: list[list[int]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class RunInfo:
    """Description of the current run, shared with operators.

    Attributes:
        run_id: Identifier of the run.
        config: Configuration of the run.
        environment: Description of the software environment.
        inputs: The enumerated inputs of the run.
        input_manifest: One manifest entry per input.
        dataset_id: Identifier of the inspected dataset.
    """

    run_id: str
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    environment: dict[str, Any] = dataclasses.field(default_factory=dict)
    inputs: list[Any] = dataclasses.field(default_factory=list)
    input_manifest: list[dict[str, Any]] = dataclasses.field(
        default_factory=list
    )
    dataset_id: str = ""


@dataclasses.dataclass
class EpisodeRecord:
    """Identity of the episode an operator is evaluating.

    `input_id` identifies the input that results belong to, while
    `episode_id` is the business identifier under inspection. The two must
    not be confused.

    Attributes:
        input_id: Identifier of the input that results are attributed to.
        episode_id: Business identifier of the episode, which is itself
            subject to checks.
        uri: Location of the input.
        format: Format of the input.
        input_digest: Digest of the input.
        operator_summaries: Summaries of the operator results of the
            episode.
    """

    input_id: str
    episode_id: str
    uri: str
    format: str
    input_digest: str
    operator_summaries: list[dict[str, Any]] = dataclasses.field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        # Live views are runtime state and must stay out of serialized records.
        self._view: EpisodeView | None = None
        self._source_view: EpisodeView | None = None
        self._skeleton: dict | None = None
        self._schema_ok = True
        self._post_convert_operators: tuple[Operator, ...] = ()


@dataclasses.dataclass
class PrepareContext:
    """Context passed to `Operator.prepare`.

    Attributes:
        instance_id: Identifier of the plan instance being prepared.
        worker_id: Index of the worker the instance runs in.
        run: Description of the current run, or None.
    """

    instance_id: str
    worker_id: int = 0
    run: RunInfo | None = None


@dataclasses.dataclass
class EvaluationContext:
    """Read-only context passed to an operator for one evaluation.

    The context exposes only the declared assets and the reports of earlier
    instances.

    Attributes:
        params: Validated parameters of the instance.
        view: View of the episode to check, or None when there is none.
        source_view: View of the episode in its source format, or None when
            it is not available.
        conversion: Report of the conversion of this episode, or None.
        conversion_params: Resolved parameters of the conversion.
        outputs: Selection of the optional outputs.
        prior_reports: Reports of earlier instances, keyed by instance
            identifier.
        episode: Identity of the episode, or None outside the episode
            scope.
        run: Description of the current run, or None.
    """

    params: dict[str, Any]
    view: EpisodeView | None = None
    source_view: EpisodeView | None = None
    conversion: reporting.ConversionReport | None = None
    conversion_params: Mapping[str, object] = dataclasses.field(
        default_factory=dict
    )
    outputs: OutputSelection = dataclasses.field(
        default_factory=OutputSelection
    )
    prior_reports: Mapping[str, reporting.OperatorReport] = dataclasses.field(
        default_factory=dict
    )
    episode: EpisodeRecord | None = None
    run: RunInfo | None = None


class EpisodeView(dataview.DataView, abc.ABC):
    """Base class of the data views of one episode.

    A view loads data lazily and caches it for as long as the episode is
    being processed.

    Attributes:
        format: Format of the data the view reads.
        uri: Location of the episode.
        episode_id: Business identifier of the episode.
        data_bindings: Per-kind mappings from logical names to storage targets.
    """

    format: str
    uri: str
    episode_id: str
    data_bindings: dict[str, dict[str, str]]


@dataclasses.dataclass(frozen=True)
class PortSpec:
    """Specification of one named input port that an operator declares.

    Output ports are only recorded with a result; their meaning is not
    declared.

    Attributes:
        type: Kind of asset the port accepts: ``signal``, ``camera``,
            ``video``, ``pt`` or ``json``.
        multiple: Whether the port accepts a list of bound names.
        required: Whether the port must be bound.
        description: Human-readable description of the port.
    """

    type: str
    multiple: bool = False
    required: bool = True
    description: str = ""


@dataclasses.dataclass(frozen=True)
class PortBinding:
    """Binding of the ports of one instance, written by the plan author.

    Attributes:
        inputs: Maps each input port to the bound name, or to a list of
            names for a port that accepts several.
        outputs: Maps each output port to its single bound name.
    """

    inputs: dict[str, str | list[str]] = dataclasses.field(default_factory=dict)
    outputs: dict[str, str] = dataclasses.field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Returns the binding as a JSON dictionary."""
        return {"inputs": dict(self.inputs), "outputs": dict(self.outputs)}

    @classmethod
    def from_json_dict(cls, d: dict[str, Any] | None) -> PortBinding:
        """Rebuilds a binding from its JSON dictionary.

        Args:
            d: Dictionary produced by `to_json_dict`. None or an empty
                dictionary gives an empty binding.

        Returns:
            The rebuilt binding.
        """
        if not d:
            return cls()
        return cls(
            inputs=dict(d.get("inputs") or {}),
            outputs=dict(d.get("outputs") or {}),
        )


class Operator(abc.ABC):
    """Base class of quality-check operators.

    Subclasses are registered through the ``audition.operators`` entry-point
    group. The class-level attributes let the registry read the metadata of
    an operator without instantiating it. The constructor receives the
    validated parameters and the port binding and must stay cheap; expensive
    initialisation belongs in `prepare`.

    Attributes:
        operator_id: Identifier of the check, for example ``FLT-001``.
        variant_id: Identifier of this implementation among the variants
            that share the operator identifier.
        version: Version of the implementation.
        supported_formats: Input formats the variant can check.
        scope: What one evaluation covers; one of `VALID_SCOPES`.
        stage: When the operator runs; one of `VALID_STAGES`.
            ``pre_convert`` operators read the source format,
            ``post_convert`` operators read the converted episode and
            ``aggregate`` operators summarise earlier results.
        aggregates: Whether the operator summarises the reports of earlier
            instances, as the operators of the ``aggregate`` stage do.
        data_kinds: Kinds of data the operator applies to; a subset of
            `status.DATA_KINDS`. Empty means no restriction. When the
            dataset profile declares a kind that is not listed, the check is
            reported as not applicable.
        params: Validated parameters of the instance.
        ports: Port binding of the instance.
    """

    operator_id: ClassVar[str]
    variant_id: ClassVar[str]
    version: ClassVar[str]
    supported_formats: ClassVar[tuple[str, ...]]
    scope: ClassVar[str] = "episode"
    stage: ClassVar[str] = "post_convert"
    aggregates: ClassVar[bool] = False
    data_kinds: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters.

        The supported subset of JSON Schema is described by
        `validate_params_against_spec`. The default is an empty schema.
        """
        return {}

    @classmethod
    def outputs_spec(cls) -> dict[str, Any]:
        """Returns the declaration of the optional outputs.

        The default declares none.
        """
        return {}

    @classmethod
    def ports_spec(cls) -> dict[str, PortSpec]:
        """Returns the named input ports the operator declares.

        The default declares none, which suits operators that are configured
        through parameters only.
        """
        return {}

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        ports: PortBinding | None = None,
    ) -> None:
        self.params: dict[str, Any] = dict(params or {})
        self.ports: PortBinding = ports or PortBinding()

    # Optional hook. It is concrete and empty on purpose, so that subclasses
    # only override it when they need it.
    def prepare(self, ctx: PrepareContext) -> None:  # noqa: B027
        """Performs expensive initialisation before the first evaluation.

        The default does nothing.

        Args:
            ctx: Context that identifies the instance, the worker and the
                run.
        """

    def requirements(self) -> AssetRequirements:
        """Declares the assets this instance reads.

        The default declares none.
        """
        return AssetRequirements()

    @abc.abstractmethod
    def evaluate(self, ctx: EvaluationContext) -> reporting.OperatorReport:
        """Checks one subject and reports the result.

        Args:
            ctx: Evaluation context holding the parameters, the views and
                the reports of earlier instances.

        Returns:
            The report, built with `reporting.OperatorReport.make`.

        Raises:
            status.DataDefectError: If a required asset is missing, corrupt
                or cannot be decoded.
            status.EvidenceInsufficientError: If the evidence supports
                neither a pass nor a fail.
        """

    # Optional hook. It is concrete and empty on purpose, so that subclasses
    # only override it when they need it.
    def close(self) -> None:  # noqa: B027
        """Releases the resources acquired by `prepare`.

        The default does nothing.
        """


class DatasetOperator(Operator):
    """Base class of operators that check a dataset as a whole.

    `map_episode` runs once per episode, in parallel with the episode
    checks. `reduce` folds each partial result into the state of the
    operator as it arrives. `finalize` runs once, after every partial
    result has been reduced.
    """

    scope: ClassVar[str] = "dataset"

    @abc.abstractmethod
    def map_episode(self, ctx: EvaluationContext) -> dict[str, Any]:
        """Extracts the partial result of one episode.

        Args:
            ctx: Evaluation context of the episode.

        Returns:
            The partial result that is later passed to `reduce`.
        """

    @abc.abstractmethod
    def reduce(self, partial: dict[str, Any]) -> None:
        """Folds the partial result of one episode into the operator state.

        Args:
            partial: Value returned by `map_episode`.
        """

    @abc.abstractmethod
    def finalize(self) -> reporting.OperatorReport:
        """Returns the dataset-level report from the reduced state."""

    def evaluate(self, ctx: EvaluationContext) -> reporting.OperatorReport:
        """Rejects direct evaluation.

        Args:
            ctx: Unused.

        Raises:
            RuntimeError: Always. The framework drives a dataset operator
                through `map_episode`, `reduce` and `finalize`.
        """
        raise RuntimeError(
            "Dataset operators do not implement evaluate; the framework "
            "calls map/reduce/finalize"
        )


class Converter(abc.ABC):
    """Base class of converters from a source format to MBDF.

    Subclasses are registered through the ``audition.converters`` entry-point
    group.

    Attributes:
        converter_id: Identifier of the converter.
        source_format: Format the converter reads.
        target_format: Format the converter writes.
        version: Version of the implementation.
        emits_mbdf_schema: Version of the MBDF schema the converter writes.
        source_view_api: Name and version of the source view interface the
            converter provides, for example ``lerobot-view@1``.
    """

    converter_id: ClassVar[str]
    source_format: ClassVar[str]
    target_format: ClassVar[str] = "mbdf"
    version: ClassVar[str]
    emits_mbdf_schema: ClassVar[str]
    source_view_api: ClassVar[str]

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted conversion parameters.

        The default is an empty schema.
        """
        return {}

    @classmethod
    def resolve_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Expands presets and returns the complete configuration.

        No data is converted. The result must satisfy `params_spec`.

        Args:
            params: Conversion parameters as written by the user.

        Returns:
            The complete parameters. The default returns a copy of the
            input.
        """
        return dict(params)

    def matches(self, uri: str) -> bool:
        """Returns whether the converter recognises the data at a location.

        The default recognises nothing.

        Args:
            uri: Location of the input.
        """
        return False

    def iter_episodes(
        self, root: str, params: dict[str, Any]
    ) -> Iterator[inputs_lib.EpisodeInput]:
        """Enumerates the episodes under a dataset root.

        Args:
            root: Location of the dataset.
            params: Resolved conversion parameters.

        Returns:
            An iterator over the episode inputs.

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """
        raise NotImplementedError

    def open_view(
        self, episode: inputs_lib.EpisodeInput, params: dict[str, Any]
    ) -> EpisodeView:
        """Opens a view of one episode in its source format.

        Args:
            episode: Episode input to open.
            params: Resolved conversion parameters.

        Returns:
            The source view.

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """
        raise NotImplementedError

    def convert(
        self,
        episode: inputs_lib.EpisodeInput,
        output_dir: pathlib.Path,
        params: dict[str, Any],
    ) -> reporting.ConversionReport:
        """Converts one episode to MBDF.

        Args:
            episode: Episode input to convert.
            output_dir: Directory to write the MBDF episode to.
            params: Resolved conversion parameters.

        Returns:
            The report of the conversion.

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """
        raise NotImplementedError

    def input_assets(
        self, episode: inputs_lib.EpisodeInput, params: dict[str, Any]
    ) -> list[str]:
        """Lists the additional input assets the conversion reads.

        These are the files outside the episode directory that the
        conversion of this episode actually reads, such as metadata, videos
        or a URDF. The framework folds their paths and content digests into
        the input digest, which invalidates the conversion cache and decides
        whether a resumed run may reuse a result. When the list is
        incomplete, a change to an undeclared file still hits the stale
        cache.

        Args:
            episode: Episode input to convert.
            params: Resolved conversion parameters.

        Returns:
            Paths that are absolute or relative to the episode directory.
            Assets that do not exist may be left out. The default is no
            additional input.
        """
        return []


def validate_operator_class(cls: type) -> list[str]:
    """Checks the class-level metadata of an operator class.

    The registry and the contract tests share this check. The class is not
    instantiated.

    Args:
        cls: Operator class to check.

    Returns:
        One message per violated rule; empty when the class is valid.
    """
    errors: list[str] = []
    name = getattr(cls, "__name__", repr(cls))
    for attr in ("operator_id", "variant_id", "version", "supported_formats"):
        if not getattr(cls, attr, None):
            errors.append(f"{name}: missing class attribute {attr}")
    if getattr(cls, "scope", None) not in VALID_SCOPES:
        errors.append(f"{name}: invalid scope: {getattr(cls, 'scope', None)}")
    if getattr(cls, "stage", None) not in VALID_STAGES:
        errors.append(f"{name}: invalid stage: {getattr(cls, 'stage', None)}")
    bad_kinds = [
        kind
        for kind in getattr(cls, "data_kinds", ())
        if kind not in status.DATA_KINDS
    ]
    if bad_kinds or isinstance(getattr(cls, "data_kinds", ()), str):
        errors.append(
            f"{name}: invalid data_kinds: {getattr(cls, 'data_kinds', None)} "
            f"(must be a tuple subset of {status.DATA_KINDS})"
        )
    is_dataset_operator = isinstance(cls, type) and issubclass(
        cls, DatasetOperator
    )
    if getattr(cls, "scope", None) == "dataset" and not is_dataset_operator:
        errors.append(
            f"{name}: scope=dataset must subclass "
            "DatasetOperator(map/reduce/finalize)"
        )
    if is_dataset_operator and getattr(cls, "scope", None) != "dataset":
        errors.append(
            f"{name}: DatasetOperator subclasses must set scope to dataset"
        )
    return errors


# Python types accepted for each JSON Schema type name.
_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": (list, tuple),
    "null": type(None),
}


def _type_matches(value: Any, kind: str) -> bool:
    """Returns whether a value has the given JSON Schema type.

    A bool is neither a ``number`` nor an ``integer``.
    """
    if kind in ("number", "integer") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPE_MAP[kind])


def validate_params_against_spec(
    params: dict[str, Any], spec: dict[str, Any]
) -> list[str]:
    """Validates parameters against a subset of JSON Schema.

    The supported keywords are ``properties``, ``required`` and
    ``additionalProperties`` for objects, and ``type`` (a name or a list),
    ``enum``, ``minimum``, ``maximum``, ``exclusiveMinimum``, ``minItems``,
    ``maxItems``, ``minProperties`` and ``items`` for their values.
    Declared object properties and array items are checked recursively.

    Args:
        params: Parameters of one instance.
        spec: Schema returned by `params_spec`.

    Returns:
        One message per violation; empty when the parameters are valid.
    """
    if not isinstance(params, dict):
        return [f"params must be an object, got {type(params).__name__}"]
    errors: list[str] = []
    properties = spec.get("properties", {})
    for key in spec.get("required", []):
        if key not in params:
            errors.append(f"missing required parameter: {key}")
    for key, value in params.items():
        if key not in properties:
            if spec.get("additionalProperties") is False:
                errors.append(f"unknown parameter: {key}")
            continue
        errors.extend(_param_errors(key, value, properties[key]))
    return errors


def _param_errors(key: str, value: Any, schema: dict[str, Any]) -> list[str]:
    """Returns the violations of one parameter against its schema."""
    expected = schema.get("type")
    # `type` may be a list, which expresses a union or a nullable type such
    # as ["array", "null"]. A value passes when it matches any member.
    kinds = [
        kind
        for kind in (expected if isinstance(expected, list) else [expected])
        if kind in _TYPE_MAP
    ]
    errors: list[str] = []
    if kinds:
        if kinds == ["number"] and isinstance(value, bool):
            errors.append(f"parameter {key}: bool is not a number")
        elif not any(_type_matches(value, kind) for kind in kinds):
            errors.append(
                f"parameter {key}: expected {expected}, got "
                f"{type(value).__name__}"
            )
    if "enum" in schema and value not in schema["enum"]:
        errors.append(
            f"parameter {key}: {value!r} not in enum {schema['enum']}"
        )
    errors.extend(_bound_errors(key, value, schema))
    errors.extend(_size_errors(key, value, schema))
    if isinstance(value, (list, tuple)) and isinstance(
        schema.get("items"), dict
    ):
        for index, item in enumerate(value):
            errors.extend(
                _param_errors(f"{key}[{index}]", item, schema["items"])
            )
    if isinstance(value, dict) and "properties" in schema:
        errors.extend(
            f"{key}: {error}"
            for error in validate_params_against_spec(value, schema)
        )
    return errors


def _bound_errors(key: str, value: Any, schema: dict[str, Any]) -> list[str]:
    """Returns the violated numeric bounds; a bool is not a number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return []
    if isinstance(value, float) and not math.isfinite(value):
        return [f"parameter {key} must be finite"]
    errors: list[str] = []
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(
            f"parameter {key}: {value} below minimum {schema['minimum']}"
        )
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(
            f"parameter {key}: {value} above maximum {schema['maximum']}"
        )
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        errors.append(
            f"parameter {key}: {value} must be > {schema['exclusiveMinimum']}"
        )
    return errors


def _size_errors(key: str, value: Any, schema: dict[str, Any]) -> list[str]:
    """Returns the violated minimum sizes of an array or an object."""
    errors: list[str] = []
    if (
        "minItems" in schema
        and isinstance(value, (list, tuple))
        and len(value) < schema["minItems"]
    ):
        errors.append(
            f"parameter {key}: item count {len(value)} "
            f"is below minItems {schema['minItems']}"
        )
    if (
        "maxItems" in schema
        and isinstance(value, (list, tuple))
        and len(value) > schema["maxItems"]
    ):
        errors.append(
            f"parameter {key}: item count {len(value)} "
            f"exceeds maxItems {schema['maxItems']}"
        )
    if (
        "minProperties" in schema
        and isinstance(value, dict)
        and len(value) < schema["minProperties"]
    ):
        errors.append(
            f"parameter {key}: property count {len(value)} "
            f"is below minProperties {schema['minProperties']}"
        )
    return errors
