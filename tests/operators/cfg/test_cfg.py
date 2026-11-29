# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Unit tests for the bundled CFG run-scope preflight checks.

The tests build the evaluation context directly and do not go through the
runner.
"""

import pathlib
import types
from typing import Any

import pytest

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.cfg import cfg001
from audition.operators.cfg import cfg002
from audition.operators.cfg import cfg003
from audition.quality import registry
from audition.tools import testing

_BASE_CONFIG = {
    "mode": "full",
    "workers": 1,
    "strict": True,
    "converters": {},
    "convert_params": {},
}

_OPERATOR_CLASSES = (
    cfg001.ConcurrencyCacheParamCheck,
    cfg002.ConfigReferenceTypeCheck,
    cfg003.SourceLocationFormatCheck,
)


def _run(
    config: dict[str, Any] | None = None,
    manifest: list[Any] | None = None,
    dataset_id: str = "/data",
) -> protocols.RunInfo:
    merged_config = dict(_BASE_CONFIG)
    merged_config.update(config or {})
    return protocols.RunInfo(
        run_id="qc-test",
        config=merged_config,
        environment={"python": "3.11", "platform": "x", "audition": "0"},
        input_manifest=list(manifest or []),
        dataset_id=dataset_id,
    )


def _eval(
    operator_class: type[protocols.Operator],
    params: dict[str, Any] | None = None,
    run: protocols.RunInfo | None = None,
    **run_kwargs: Any,
) -> reporting.OperatorReport:
    params = dict(params or {})
    operator = operator_class(params)
    ctx = protocols.EvaluationContext(
        params=params,
        view=None,
        run=run if run is not None else _run(**run_kwargs),
    )
    report = operator.evaluate(ctx)
    assert report.validate() == [], report.validate()
    return report


def _codes(report: reporting.OperatorReport) -> set[str]:
    return {failure.reason_code for failure in report.failures}


class TestMetadata:
    @pytest.mark.parametrize(
        "operator_class, operator_id",
        [
            (cfg001.ConcurrencyCacheParamCheck, "CFG-001"),
            (cfg002.ConfigReferenceTypeCheck, "CFG-002"),
            (cfg003.SourceLocationFormatCheck, "CFG-003"),
        ],
    )
    def test_class_contract(
        self, operator_class: type[protocols.Operator], operator_id: str
    ) -> None:
        assert operator_class.operator_id == operator_id
        assert operator_class.scope == "run"
        assert "mbdf" in operator_class.supported_formats
        assert operator_class.supported_formats == ("mbdf", "mcap", "lerobot")
        testing.assert_valid_operator(operator_class)

    @pytest.mark.parametrize("operator_class", _OPERATOR_CLASSES)
    def test_missing_run_info_is_structured_error(
        self, operator_class: type[protocols.Operator]
    ) -> None:
        operator = operator_class({})
        with pytest.raises(status.InfrastructureError):
            operator.evaluate(
                protocols.EvaluationContext(params={}, view=None, run=None)
            )


class TestCfg001:
    def test_pass(self) -> None:
        report = _eval(
            cfg001.ConcurrencyCacheParamCheck,
            {
                "resource_params": {
                    "reader_cache_size": 2,
                    "build_max_in_flight": None,
                }
            },
            config={"workers": 4},
        )
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        assert report.observed["workers"] == 4

    @pytest.mark.parametrize("workers", [0, -1, "2", True, None])
    def test_invalid_workers(self, workers: Any) -> None:
        report = _eval(
            cfg001.ConcurrencyCacheParamCheck, config={"workers": workers}
        )
        assert report.execution_status == "error"
        assert report.verdict is None
        assert report.reason_code == "CFG_PARAM_VALUE_INVALID"
        assert report.error["kind"] == "configuration"

    def test_cache_size_below_one(self) -> None:
        report = _eval(
            cfg001.ConcurrencyCacheParamCheck,
            {"resource_params": {"reader_cache_size": 0}},
        )
        assert report.reason_code == "CFG_PARAM_VALUE_INVALID"
        assert report.failures[0].observed["param"] == "reader_cache_size"

    def test_max_workers_upper_bound(self) -> None:
        report = _eval(
            cfg001.ConcurrencyCacheParamCheck,
            {"max_workers": 2},
            config={"workers": 8},
        )
        assert report.reason_code == "CFG_PARAM_VALUE_INVALID"

    def test_missing_workers_key(self) -> None:
        run = _run()
        run.config.pop("workers")
        report = _eval(cfg001.ConcurrencyCacheParamCheck, run=run)
        assert report.reason_code == "CFG_PARAM_VALUE_INVALID"


class TestCfg002:
    def test_pass_default_config(self) -> None:
        report = _eval(cfg002.ConfigReferenceTypeCheck)
        assert report.verdict == "pass"
        assert report.details["coverage"]["object_references"] == "not_declared"
        assert (
            report.details["coverage"]["converter_configuration"]
            == "not_declared"
        )

    def test_object_ref_resolves_and_type_matches(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            {
                "object_refs": [
                    {
                        "ref": "audition.protocols:RunInfo",
                        "expected_type": "builtins:type",
                    },
                    {
                        "ref": "audition.protocols.VALID_SCOPES",
                        "expected_type": "builtins:tuple",
                    },
                ]
            },
        )
        assert report.verdict == "pass"

    def test_unresolvable_ref(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            {"object_refs": [{"ref": "no_such_module_xyz:thing"}]},
        )
        assert report.execution_status == "error"
        assert report.reason_code == "CFG_REFERENCE_INVALID"

    def test_type_mismatch(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            {
                "object_refs": [
                    {
                        "ref": "audition.protocols:VALID_SCOPES",
                        "expected_type": "builtins:dict",
                    }
                ]
            },
        )
        assert report.reason_code == "CFG_OBJECT_TYPE_MISMATCH"

    def test_malformed_object_ref_entry(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            {"object_refs": [{"expected_type": "x"}]},
        )
        assert report.reason_code == "CFG_REFERENCE_INVALID"

    def test_converter_not_installed(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            config={"converters": {"mcap": "no-such-converter"}},
        )
        assert report.reason_code == "CFG_REFERENCE_INVALID"
        assert (
            report.failures[0].observed["converter_id"] == "no-such-converter"
        )

    def test_converters_wrong_type(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck, config={"converters": ["mcap"]}
        )
        assert report.reason_code == "CFG_OBJECT_TYPE_MISMATCH"

    def test_convert_params_unknown_format(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            config={"convert_params": {"no_such_fmt": {"a": 1}}},
        )
        assert report.reason_code == "CFG_REFERENCE_INVALID"

    def test_convert_params_entry_not_object(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            config={"convert_params": {"mbdf": 3}},
        )
        assert "CFG_OBJECT_TYPE_MISMATCH" in _codes(report)

    def test_invalid_mode_and_strict(self) -> None:
        report = _eval(
            cfg002.ConfigReferenceTypeCheck,
            config={"mode": "fast", "strict": "yes"},
        )
        assert _codes(report) == {
            "CFG_PARAM_VALUE_INVALID",
            "CFG_OBJECT_TYPE_MISMATCH",
        }


class TestCfg003:
    def _manifest(
        self,
        tmp_path: pathlib.Path,
        source_format: str = "mbdf",
        count: int = 2,
    ) -> list[dict[str, str]]:
        manifest = []
        for index in range(count):
            episode_dir = tmp_path / f"ep_{index}"
            episode_dir.mkdir()
            manifest.append(
                {
                    "input_id": episode_dir.name,
                    "episode_id": episode_dir.name,
                    "uri": str(episode_dir),
                    "format": source_format,
                    "input_digest": "x",
                }
            )
        return manifest

    def test_pass(self, tmp_path: pathlib.Path) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            manifest=self._manifest(tmp_path),
        )
        assert report.verdict == "pass"
        assert report.observed["formats"] == {"mbdf": 2}

    def test_empty_manifest(self) -> None:
        report = _eval(cfg003.SourceLocationFormatCheck, manifest=[])
        assert report.reason_code == "CFG_INPUT_LOCATION_INVALID"

    def test_uri_missing(self, tmp_path: pathlib.Path) -> None:
        manifest = self._manifest(tmp_path)
        manifest[1]["uri"] = str(tmp_path / "gone")
        report = _eval(cfg003.SourceLocationFormatCheck, manifest=manifest)
        assert report.reason_code == "CFG_INPUT_LOCATION_INVALID"
        assert report.failures[0].observed["input_ids"] == ["ep_1"]

    def test_remote_uri_not_checked_locally(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifest = self._manifest(tmp_path)
        manifest[0]["uri"] = "s3://bucket/ep_0"
        report = _eval(cfg003.SourceLocationFormatCheck, manifest=manifest)
        assert report.verdict == "pass"

    def test_unsupported_format(self, tmp_path: pathlib.Path) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            manifest=self._manifest(tmp_path, "weird_fmt"),
        )
        assert report.reason_code == "CFG_FORMAT_UNSUPPORTED"

    def test_empty_format(self, tmp_path: pathlib.Path) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            manifest=self._manifest(tmp_path, ""),
        )
        assert report.reason_code == "CFG_FORMAT_UNSUPPORTED"

    def test_allowed_formats_whitelist(self, tmp_path: pathlib.Path) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            {"allowed_formats": ["mcap"]},
            manifest=self._manifest(tmp_path),
        )
        assert report.reason_code == "CFG_FORMAT_UNSUPPORTED"

    @pytest.mark.parametrize("source_format", ["mcap", "lerobot"])
    def test_filter_mode_accepts_native_reader(
        self, tmp_path: pathlib.Path, source_format: str
    ) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            config={"mode": "filter"},
            manifest=self._manifest(tmp_path, source_format),
        )
        assert report.verdict == "pass"

    def test_filter_mode_rejects_unknown_reader(
        self, tmp_path: pathlib.Path
    ) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            config={"mode": "filter"},
            manifest=self._manifest(tmp_path, "weird_fmt"),
        )
        assert report.reason_code == "CFG_FORMAT_UNSUPPORTED"

    def test_converter_without_native_view_is_not_a_filter_reader(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            registry,
            "discover_converters",
            lambda: [
                types.SimpleNamespace(
                    source_format="convert_only", cls=protocols.Converter
                )
            ],
        )
        report = _eval(
            cfg003.SourceLocationFormatCheck,
            config={"mode": "filter"},
            manifest=self._manifest(tmp_path, "convert_only"),
        )
        assert (
            report.execution_status == "error"
            and report.reason_code == "CFG_FORMAT_UNSUPPORTED"
        )

    def test_malformed_manifest_entry(self) -> None:
        report = _eval(
            cfg003.SourceLocationFormatCheck, manifest=["not-a-dict"]
        )
        assert report.reason_code == "CFG_INPUT_LOCATION_INVALID"
