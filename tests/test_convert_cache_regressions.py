# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Regression tests for the convert cache and conversion failures.

A cache hit restores conversion audit evidence, a failed conversion counts
in the overall summary, a corrupt meta.json does not abort enumeration, and
filter mode validates the detected format.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audition.formats.convert import ConvertOrchestrator
from audition.formats.inputs import EpisodeInput
from audition.formats.mbdf import enumerate_mbdf_root
from audition.formats.mbdf.view import MbdfView
from audition.quality.runner import Runner
from audition.reporting import ConversionReport
from audition.tools.testing import FakeFmtConverter
from audition.tools.testing import install_fake_entry_points
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import make_mbdf_root
from audition.tools.testing import write_test_video


class MappingConverter(FakeFmtConverter):
    """Conversion report with audit evidence (frame counts, findings)."""

    def convert(self, episode, output_dir, params):
        rep = super().convert(episode, output_dir, params)
        rep.mapping = {"timelines": {"video_cam_high": 5}}
        rep.validation_findings = [{"code": "DEMO_FINDING", "detail": "x"}]
        return rep


class FailingConverter(FakeFmtConverter):
    KIND = "infrastructure"

    def convert(self, episode, output_dir, params):
        return ConversionReport(
            episode_id=episode.episode_id,
            converter={
                "converter_id": self.converter_id,
                "target_format": "mbdf",
                "selected_by": "explicit",
            },
            params=dict(params),
            execution_status="error",
            error={
                "type": "Boom",
                "kind": self.KIND,
                "message": "converter crashed",
                **(
                    {"reason_code": "TIMESTAMP_ALIGNMENT_FAILED"}
                    if self.KIND == "data_defect"
                    else {}
                ),
            },
        )


class DefectConverter(FailingConverter):
    KIND = "data_defect"


class _Info:
    def __init__(self, cls):
        self.cls, self.converter_id, self.version = (
            cls,
            cls.converter_id,
            cls.version,
        )


def _src(tmp_path, name="a"):
    d = tmp_path / "src" / name
    d.mkdir(parents=True)
    (d / "data.fake").write_text(f"payload-{name}", encoding="utf-8")
    return d


# ---- 1. A cache hit restores the complete conversion report.
def test_cache_hit_restores_conversion_audit_evidence(tmp_path):
    src = _src(tmp_path)
    ep = EpisodeInput(
        input_id="a", episode_id="a", uri=str(src), format="fakefmt"
    )
    orch = ConvertOrchestrator(cache_dir=tmp_path / "cache")
    first = orch.ensure(ep, _Info(MappingConverter), {})
    second = orch.ensure(ep, _Info(MappingConverter), {})
    assert second.cache_hit and orch._convert_calls == 1
    assert (
        second.report.mapping
        == first.report.mapping
        == {"timelines": {"video_cam_high": 5}}
    )
    assert second.report.validation_findings == first.report.validation_findings
    assert second.report.converter["selected_by"] == "cache"
    assert any("convert cache" in w for w in second.report.warnings)


# ---- 2. A failed conversion counts in the overall summary (format mode
# defers all post-conversion checks).
@pytest.mark.parametrize(
    "cls,status,verdict",
    [
        ("FailingConverter", "incomplete", None),
        ("DefectConverter", "fail", "fail"),
    ],
)
def test_conversion_failure_counts_in_overall(
    tmp_path, monkeypatch, cls, status, verdict
):
    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        converters={
            "fakefmt-to-mbdf": ("tests.test_convert_cache_regressions", cls)
        },
    )
    _src(tmp_path)
    rep = Runner(
        ops=["FLT-001"], mode="format", cache_dir=str(tmp_path / "c")
    ).run(str(tmp_path / "src"), format="fakefmt")
    assert rep.summary["overall_status"] == status
    (conv,) = [
        r
        for r in rep.episodes[0].operators
        if r.instance_id == "__conversion__"
    ]
    assert conv.qc_stage == "format" and conv.verdict == verdict
    assert rep.episodes[0].mbdf_uri is None


# ---- 3. A corrupt meta.json aborts neither enumeration nor the batch.
@pytest.mark.parametrize("payload", [b"[]", b"\xff\xfe not utf-8"])
def test_corrupt_meta_does_not_abort_batch(tmp_path, monkeypatch, payload):
    root = make_mbdf_root(tmp_path / "data", n_episodes=2)
    bad = min(p for p in root.iterdir() if p.is_dir())
    (bad / "meta.json").write_bytes(payload)
    eps = enumerate_mbdf_root(str(root))
    assert len(eps) == 2 and bad.name in {e.episode_id for e in eps}
    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
    )
    rep = Runner(ops=["FLT-001"]).run(str(root))
    by = {e.episode_id: e for e in rep.episodes}
    assert len(by) == 2
    assert by[bad.name].summary["overall_status"] == "fail"  # skeleton defect
    good = next(e for k, e in by.items() if k != bad.name)
    assert good.summary["overall_status"] == "pass"


# ---- 4. Without format, filter mode validates the detected format.
def test_filter_mode_does_not_convert_source_format(tmp_path, monkeypatch):
    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        converters={
            "fakefmt-to-mbdf": ("audition.tools.testing", "FakeFmtConverter")
        },
    )
    _src(tmp_path)
    (tmp_path / "src" / "data.fake").write_text(
        "root", encoding="utf-8"
    )  # the root is claimed by a converter
    report = Runner(ops=["FLT-001"], mode="filter").run(str(tmp_path / "src"))
    assert report.episodes and all(
        ep.conversion is None for ep in report.episodes
    )
    assert all(
        r.execution_status == "skipped"
        for ep in report.episodes
        for r in ep.operators
    )
    assert not list(
        Path(tmp_path / "src").rglob("meta.json")
    )  # no conversion ran


# ---- 5. Camera names map to videos exactly, not by substring.
def test_video_lookup_is_exact_not_substring(tmp_path):
    ep = make_mbdf_episode(tmp_path / "ep", n_frames=4)
    black = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    bright = np.full((4, 32, 32, 3), 200, dtype=np.uint8)
    write_test_video(ep / "head_left.mp4", bright, fps=30)
    write_test_video(ep / "left.mp4", black, fps=30)
    view = MbdfView(str(ep), "ep")
    assert view._video_path("left").name == "left.mp4"
    assert view._video_path("head_left").name == "head_left.mp4"
    assert int(next(iter(view.open_video("left", max_frames=1))).max()) == 0
    (ep / "left.mp4").unlink()
    # No fallback to head_left.mp4.
    with pytest.raises(Exception, match="camera left not found"):
        view._video_path("left")


def test_video_lookup_prefers_declared_then_raw_video(tmp_path):
    ep = make_mbdf_episode(tmp_path / "ep", n_frames=4)
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    for rel in (
        "resized_video/cam.mp4",
        "raw_video/cam.mp4",
        "cam.mp4",
        "alt/cam.mp4",
    ):
        (ep / rel).parent.mkdir(parents=True, exist_ok=True)
        write_test_video(ep / rel, frames, fps=30)
    assert (
        MbdfView(str(ep), "ep")._video_path("cam") == ep / "raw_video/cam.mp4"
    )
    meta = json.loads((ep / "meta.json").read_text())
    meta.setdefault("quality_context", {}).setdefault("cameras", {})["cam"] = {
        "video_path": "alt/cam.mp4"
    }
    (ep / "meta.json").write_text(json.dumps(meta))
    assert MbdfView(str(ep), "ep")._video_path("cam") == ep / "alt/cam.mp4"


# ---- 6. An orchestrator exception is recorded as an execution error and
# the run is incomplete (the chain no longer swallows it as a pass).
def test_orchestrator_exception_not_swallowed(tmp_path, monkeypatch):
    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        converters={
            "fakefmt-to-mbdf": ("audition.tools.testing", "FakeFmtConverter")
        },
    )
    _src(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("orchestrator crashed")

    monkeypatch.setattr(ConvertOrchestrator, "ensure", boom)
    rep = Runner(
        ops=["FLT-001"], mode="format", cache_dir=str(tmp_path / "c")
    ).run(str(tmp_path / "src"), format="fakefmt")
    assert rep.summary["overall_status"] == "incomplete"
    (conv,) = [
        r
        for r in rep.episodes[0].operators
        if r.instance_id == "__conversion__"
    ]
    assert (
        conv.execution_status == "error"
        and "orchestrator crashed" in conv.summary
    )


@pytest.mark.parametrize(
    "manifest", ["[]", "{not json", '{"complete": true, "files": []}']
)
def test_corrupt_or_legacy_manifest_reconverts(tmp_path, manifest):
    """A non-object, corrupt or legacy MANIFEST forces reconversion.

    Legacy means without a complete conversion report. The conversion audit
    evidence is kept.
    """
    src = _src(tmp_path)
    ep = EpisodeInput(
        input_id="a", episode_id="a", uri=str(src), format="fakefmt"
    )
    orch = ConvertOrchestrator(cache_dir=tmp_path / "cache")
    first = orch.ensure(ep, _Info(MappingConverter), {})
    (Path(first.mbdf_uri) / "MANIFEST.json").write_text(
        manifest, encoding="utf-8"
    )
    again = orch.ensure(ep, _Info(MappingConverter), {})
    assert again.cache_hit is False and orch._convert_calls == 2
    assert again.report.mapping == {"timelines": {"video_cam_high": 5}}


class _BrokenAssetsConverter(FakeFmtConverter):
    """Converter whose input asset declaration has a bug."""

    def input_assets(self, episode, params):
        raise TypeError("input_assets bug")


def _broken_assets_info():
    from audition.quality.registry import ConverterInfo

    return ConverterInfo(
        entry_name="broken-assets",
        package="p",
        cls_path="p:C",
        converter_id="broken-assets",
        source_format="fakefmt",
        target_format="mbdf",
        version="0.1.0",
        emits_mbdf_schema="0.0.1",
        source_view_api="broken@1",
        cls=_BrokenAssetsConverter,
    )


class TestDeclaredInputsDefects:
    """A failing input_assets declaration keeps the run going, but is logged.

    The digest then misses the declared files, so a stale cache entry may be
    reused; the warning makes that visible.
    """

    def test_orchestrator_logs_failing_declaration(self, caplog):
        from audition.formats import convert

        ep = EpisodeInput(input_id="e1", episode_id="e1", uri="/x")
        with caplog.at_level("WARNING", logger="audition.formats.convert"):
            assert convert._declared_inputs(_broken_assets_info(), ep, {}) == []
        [log] = caplog.records
        assert "broken-assets" in log.getMessage()
        assert isinstance(log.exc_info[1], TypeError)

    def test_runner_logs_failing_declaration(self, monkeypatch, caplog):
        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        monkeypatch.setattr(
            "audition.quality.registry.discover_converters",
            lambda: [_broken_assets_info()],
        )
        runner = Runner(
            ops=["FLT-001"], converters={"fakefmt": "broken-assets"}
        )
        ep = EpisodeInput(
            input_id="e1", episode_id="e1", uri="/x", format="fakefmt"
        )
        with caplog.at_level("WARNING", logger="audition.quality.runner"):
            assert runner._declared_inputs(ep) == []
        [log] = caplog.records
        assert "broken-assets" in log.getMessage()
        assert isinstance(log.exc_info[1], TypeError)
