# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Plugin registry: discovery of operators, converters and suites.

Operators, converters and suites are plugins advertised through Python entry
points (`audition.operators`, `audition.converters`, `audition.suites`). The
built-in ones are declared in this package's own metadata; third-party
packages add more by declaring entry points of their own.

`PluginRegistry` is a process-wide singleton. Loading a plugin imports its
module, so the registry loads each entry point once and serves later lookups
from memory. The registry only answers what is installed; which operators
run is decided by the inspection plan.
"""

from collections.abc import Iterable
import dataclasses
from importlib import metadata
import threading
from typing import Any, ClassVar, Self

from audition import protocols
from audition import status
from audition.formats import names as format_names
from audition.quality import plan as plan_lib

OPERATORS_GROUP = "audition.operators"
CONVERTERS_GROUP = "audition.converters"
SUITES_GROUP = "audition.suites"

_CONVERTER_ATTRIBUTES = (
    "converter_id",
    "source_format",
    "version",
    "source_view_api",
)


def entry_points(group: str | None = None) -> Any:
    """Returns the installed entry points, optionally of one group.

    The registry reads entry points only through this function, so tests can
    substitute it to simulate installed plugins.
    """
    if group:
        return metadata.entry_points(group=group)
    return metadata.entry_points()


@dataclasses.dataclass(frozen=True)
class OperatorInfo:
    """Class-level metadata of an installed operator.

    Attributes:
        entry_name: Name of the entry point.
        package: Distribution that provides the operator.
        cls_path: Entry point target, `module:Class`.
        operator_id: Check identifier such as `FMT-010`.
        variant_id: Implementation variant of the check.
        version: Operator version.
        supported_formats: Input formats the variant accepts.
        scope: `episode`, `run` or `dataset`.
        stage: `pre_convert`, `post_convert` or `aggregate`.
        aggregates: Whether the operator consumes other operators' reports.
        cls: The operator class.
        data_kinds: Data kinds the operator applies to; empty means all.
    """

    entry_name: str
    package: str
    cls_path: str
    operator_id: str
    variant_id: str
    version: str
    supported_formats: tuple[str, ...]
    scope: str
    stage: str
    aggregates: bool
    cls: type[protocols.Operator]
    data_kinds: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ConverterInfo:
    """Class-level metadata of an installed converter.

    Attributes:
        entry_name: Name of the entry point.
        package: Distribution that provides the converter.
        cls_path: Entry point target, `module:Class`.
        converter_id: Converter identifier.
        source_format: Format the converter reads.
        target_format: Format the converter writes.
        version: Converter version.
        emits_mbdf_schema: MBDF schema version of the output.
        source_view_api: Version tag of the source view interface.
        cls: The converter class.
    """

    entry_name: str
    package: str
    cls_path: str
    converter_id: str
    source_format: str
    target_format: str
    version: str
    emits_mbdf_schema: str
    source_view_api: str
    cls: type[protocols.Converter]


class PluginRegistry:
    """Process-wide registry of installed plugins (singleton).

    Constructing the class always returns the same instance. Operator and
    converter metadata is cached per set of entry points: when the installed
    entry points change, for example after a plugin is installed in a
    running process or substituted in a test, the affected group is loaded
    again.

    Suites are not cached, because a suite bundle carries a mutable plan
    that each run customizes.
    """

    _cache: dict[str, tuple[tuple[tuple[str, str], ...], list[Any]]]
    _lock: threading.Lock
    _instance: ClassVar[Self | None] = None
    _instance_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Gives each subclass an independent registry instance."""
        super().__init_subclass__(**kwargs)
        cls._instance = None

    def __new__(cls) -> Self:
        """Returns the single registry instance, creating it on first use."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._cache = {}
                    instance._lock = threading.Lock()
                    cls._instance = instance
        return cls._instance

    @classmethod
    def instance(cls) -> Self:
        """Returns the single registry instance."""
        return cls()

    def refresh(self) -> None:
        """Forgets every cached plugin so the next lookup reloads it."""
        with self._lock:
            self._cache.clear()

    def operators(self) -> list[OperatorInfo]:
        """Returns the metadata of every installed operator.

        Raises:
            status.RegistryError: If an entry point cannot be loaded, is not
                an operator, has invalid metadata, or duplicates an entry
                name or an `(operator_id, variant_id)` pair.
        """
        return list(self._cached(OPERATORS_GROUP, _load_operators))

    def converters(self) -> list[ConverterInfo]:
        """Returns the metadata of every installed converter.

        Raises:
            status.RegistryError: If an entry point cannot be loaded, is not
                a converter, lacks metadata, or duplicates an entry name or
                a converter id.
        """
        return list(self._cached(CONVERTERS_GROUP, _load_converters))

    def suites(self) -> dict[str, plan_lib.SuiteBundle]:
        """Loads and returns every installed suite, keyed by suite name.

        Raises:
            status.RegistryError: If a suite fails to load or two suites
                share a name.
        """
        return _load_suites(entry_points(group=SUITES_GROUP))

    def operator_variants(self, operator_id: str) -> list[OperatorInfo]:
        """Returns the installed variants of one check."""
        return find_operator_variants(self.operators(), operator_id)

    def inventory(self) -> dict[str, Any]:
        """Returns a JSON-serializable inventory of the installed plugins."""
        return {
            "operators": [
                {
                    "entry_name": info.entry_name,
                    "package": info.package,
                    "operator_id": info.operator_id,
                    "variant_id": info.variant_id,
                    "version": info.version,
                    "supported_formats": list(info.supported_formats),
                    "scope": info.scope,
                    "stage": info.stage,
                    "aggregates": info.aggregates,
                }
                for info in self.operators()
            ],
            "converters": [
                {
                    "entry_name": info.entry_name,
                    "package": info.package,
                    "converter_id": info.converter_id,
                    "source_format": info.source_format,
                    "target_format": info.target_format,
                    "version": info.version,
                    "emits_mbdf_schema": info.emits_mbdf_schema,
                    "source_view_api": info.source_view_api,
                }
                for info in self.converters()
            ],
            "suites": {
                name: {
                    "name": getattr(bundle, "name", name),
                    "version": getattr(bundle, "version", "0.1.0"),
                    "description": getattr(bundle, "description", ""),
                }
                for name, bundle in self.suites().items()
            },
        }

    def _cached(self, group: str, loader: Any) -> list[Any]:
        """Returns the loaded plugins of a group, reloading when it changed."""
        points = list(entry_points(group=group))
        fingerprint = tuple((point.name, point.value) for point in points)
        with self._lock:
            cached = self._cache.get(group)
            if cached is not None and cached[0] == fingerprint:
                return cached[1]
        loaded = loader(points)
        with self._lock:
            self._cache[group] = (fingerprint, loaded)
        return loaded


def discover_operators() -> list[OperatorInfo]:
    """Returns the metadata of every installed operator."""
    return PluginRegistry.instance().operators()


def discover_converters() -> list[ConverterInfo]:
    """Returns the metadata of every installed converter."""
    return PluginRegistry.instance().converters()


def discover_suites() -> dict[str, plan_lib.SuiteBundle]:
    """Loads and returns every installed suite, keyed by suite name."""
    return PluginRegistry.instance().suites()


def discover() -> dict[str, Any]:
    """Returns a JSON-serializable inventory of the installed plugins."""
    return PluginRegistry.instance().inventory()


def find_operator_variants(
    infos: list[OperatorInfo], operator_id: str
) -> list[OperatorInfo]:
    """Filters operator metadata down to the variants of one check."""
    return [info for info in infos if info.operator_id == operator_id]


def _load(point: Any) -> Any:
    try:
        return point.load()
    except Exception as exc:
        raise status.RegistryError(
            f"entry point load failed {point.name} -> {point.value}: {exc}"
        ) from exc


def _package(point: Any) -> str:
    """Returns the distribution name that declares an entry point."""
    distribution = getattr(point, "dist", None)
    return getattr(distribution, "name", None) or point.value.split(":")[0]


def _check_unique_name(point: Any, seen: set[str], group: str) -> None:
    if point.name in seen:
        raise status.RegistryError(
            f"duplicate entry point name: {point.name} ({group})"
        )
    seen.add(point.name)


def _load_operators(points: Iterable[Any]) -> list[OperatorInfo]:
    """Loads and validates the operator classes behind entry points."""
    infos: list[OperatorInfo] = []
    names: set[str] = set()
    keys: dict[tuple[str, str], str] = {}
    for point in points:
        _check_unique_name(point, names, OPERATORS_GROUP)
        cls = _load(point)
        if not (isinstance(cls, type) and issubclass(cls, protocols.Operator)):
            raise status.RegistryError(
                f"{point.name}: export is not an Operator subclass"
            )
        errors = protocols.validate_operator_class(cls)
        if errors:
            raise status.RegistryError(
                f"{point.name}: {cls.__name__} invalid class metadata: "
                f"{'; '.join(errors)}"
            )
        variant_id = format_names.canonical_format(cls.variant_id)
        key = (cls.operator_id, variant_id)
        if key in keys:
            raise status.RegistryError(
                f"duplicate operator key {key}: {keys[key]} and "
                f"{point.name} conflict"
            )
        keys[key] = point.name
        infos.append(
            OperatorInfo(
                entry_name=point.name,
                package=_package(point),
                cls_path=point.value,
                operator_id=cls.operator_id,
                variant_id=variant_id,
                version=cls.version,
                supported_formats=tuple(
                    format_names.canonical_format(fmt)
                    for fmt in cls.supported_formats
                ),
                scope=cls.scope,
                stage=cls.stage,
                aggregates=cls.aggregates,
                cls=cls,
                data_kinds=tuple(getattr(cls, "data_kinds", ())),
            )
        )
    return infos


def _load_converters(points: Iterable[Any]) -> list[ConverterInfo]:
    """Loads and validates the converter classes behind entry points."""
    infos: list[ConverterInfo] = []
    names: set[str] = set()
    ids: dict[str, str] = {}
    for point in points:
        _check_unique_name(point, names, CONVERTERS_GROUP)
        cls = _load(point)
        if not (isinstance(cls, type) and issubclass(cls, protocols.Converter)):
            raise status.RegistryError(
                f"{point.name}: export is not a Converter subclass"
            )
        for attribute in _CONVERTER_ATTRIBUTES:
            if not getattr(cls, attribute, None):
                raise status.RegistryError(
                    f"{point.name}: Converter missing class attribute "
                    f"{attribute}"
                )
        schema_version = getattr(cls, "emits_mbdf_schema", None)
        if not schema_version:
            raise status.RegistryError(
                f"{point.name}: Converter missing class attribute "
                "emits_mbdf_schema"
            )
        converter_id = format_names.canonical_converter(cls.converter_id)
        if converter_id in ids:
            raise status.RegistryError(
                f"duplicate converter_id: {cls.converter_id} "
                f"({ids[converter_id]} and {point.name})"
            )
        ids[converter_id] = point.name
        infos.append(
            ConverterInfo(
                entry_name=point.name,
                package=_package(point),
                cls_path=point.value,
                converter_id=converter_id,
                source_format=format_names.canonical_format(cls.source_format),
                target_format=format_names.canonical_format(cls.target_format),
                version=cls.version,
                emits_mbdf_schema=schema_version,
                source_view_api=cls.source_view_api,
                cls=cls,
            )
        )
    return infos


def _load_suites(points: Iterable[Any]) -> dict[str, plan_lib.SuiteBundle]:
    """Loads suite bundles; a suite may be a bundle, a dict or a factory."""
    suites: dict[str, plan_lib.SuiteBundle] = {}
    sources: dict[str, str] = {}
    for point in points:
        try:
            loader = point.load()
            bundle = loader() if callable(loader) else loader
        except ModuleNotFoundError as exc:
            # Skip orphan entry points left by a previous multi-package
            # install (e.g. audition_suite_all). Fail hard when the
            # current audition package itself is broken.
            missing = getattr(exc, "name", "") or ""
            if missing == "audition" or missing.startswith("audition."):
                raise status.RegistryError(
                    f"failed to load suite {point.name}: {exc}"
                ) from exc
            continue
        except Exception as exc:
            raise status.RegistryError(
                f"failed to load suite {point.name}: {exc}"
            ) from exc
        if isinstance(bundle, dict):
            bundle = plan_lib.SuiteBundle(
                name=bundle.get("name", point.name),
                version=bundle.get("version", "0.1.0"),
                plan=bundle.get("plan"),
                plans=bundle.get("plans", {}),
                profiles=bundle.get("profiles", {}),
                excluded=bundle.get("excluded", []),
                catalog=bundle.get("catalog"),
                description=bundle.get("description", ""),
            )
        name = getattr(bundle, "name", None) or point.name
        if name in suites:
            # Identical targets can appear when the distribution is
            # renamed (audition -> ss-audition) and both wheels remain.
            if sources[name] == point.value:
                continue
            raise status.RegistryError(
                f"duplicate suite name: {name} ({point.name})"
            )
        sources[name] = point.value
        suites[name] = bundle
    return suites
