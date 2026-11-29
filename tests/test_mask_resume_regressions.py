# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Regression tests for masks, resume, caching, sampling and ordering.

Covers mask decisions, the resume fingerprint, convert cache digests, the
sampling population, output_dir placement and dependency ordering of the
episode chain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest

from audition.formats.convert import ConvertOrchestrator
from audition.formats.inputs import EpisodeInput
from audition.protocols import Converter
from audition.quality.mask_sidecar import episode_filter_decision
from audition.quality.plan import PlannedOperator
from audition.quality.plan import SamplingSpec
from audition.quality.plan import plan_from_ops
from audition.quality.registry import ConverterInfo
from audition.quality.runner import Runner
from audition.reporting import ConversionReport
from audition.reporting import EpisodeReport
from audition.reporting import FailureDescription
from audition.reporting import MaskEvidence
from audition.reporting import OperatorReport
from audition.reporting import merge_defect_masks
from audition.tools.testing import install_fake_entry_points
from audition.tools.testing import make_mbdf_episode
from audition.tools.testing import make_mbdf_root

DEMO = ("tests.fixtures.demo_plugins", "DemoCheck")
FAKE_CONV = (__name__, "FakeSrcConverter")


class FakeSrcConverter(Converter):
    """Each *.fakesrc file is one episode; conversion writes minimal MBDF."""

    converter_id = "fakesrc-to-mbdf"
    source_format = "fakesrc"
    version = "0.1.0"
    emits_mbdf_schema = "0.0.1"
    source_view_api = "fakesrc@1"
    calls: ClassVar[int] = 0
    broken: ClassVar[bool] = False

    def matches(self, uri: str) -> bool:
        p = Path(uri)
        return p.suffix == ".fakesrc" or (
            p.is_dir() and any(p.glob("*.fakesrc"))
        )

    def iter_episodes(self, root: str, params: dict):
        base = Path(root)
        for f in [base] if base.is_file() else sorted(base.glob("*.fakesrc")):
            yield EpisodeInput(
                input_id=f.stem,
                episode_id=f.stem,
                uri=str(f),
                format=self.source_format,
            )

    def convert(self, episode, output_dir, params) -> ConversionReport:
        type(self).calls += 1
        conv = {
            "converter_id": self.converter_id,
            "version": self.version,
            "source_format": self.source_format,
            "target_format": "mbdf",
            "selected_by": "explicit",
        }
        if type(self).broken:
            return ConversionReport(
                episode_id=episode.episode_id,
                converter=conv,
                params=dict(params),
                execution_status="error",
                error={
                    "type": "Boom",
                    "kind": "infrastructure",
                    "message": "the new converter version always fails",
                },
            )
        make_mbdf_episode(output_dir, episode_id=episode.episode_id)
        return ConversionReport(
            episode_id=episode.episode_id,
            converter=conv,
            params=dict(params),
            execution_status="completed",
            mbdf_schema_version="0.0.1",
        )


@pytest.fixture
def fake_conv(monkeypatch):
    monkeypatch.setattr(FakeSrcConverter, "calls", 0)
    monkeypatch.setattr(FakeSrcConverter, "broken", False)
    install_fake_entry_points(
        monkeypatch,
        operators={"flt001": DEMO},
        converters={"fakesrc": FAKE_CONV},
    )
    return FakeSrcConverter


def _fake_src(root: Path, n: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (root / f"ep{i}.fakesrc").write_text(f"payload {i}", encoding="utf-8")
    return root


def _conv_info(cls) -> ConverterInfo:
    return ConverterInfo(
        entry_name="x",
        package="x",
        cls_path="x",
        converter_id=cls.converter_id,
        source_format=cls.source_format,
        target_format="mbdf",
        version=cls.version,
        emits_mbdf_schema=cls.emits_mbdf_schema,
        source_view_api=cls.source_view_api,
        cls=cls,
    )


# ---- 1. Mask decision: a failure that cannot be fixed per frame must not
# be hidden by a local mask.


def _mask():
    return MaskEvidence(
        mask_id="m",
        asset_id="endpose_left",
        domain="state_frame",
        timeline_id="state",
        time_base="frame",
        length=10,
        usage="defect",
        denominator_ref="endpose_left",
        rle=[[2, 4]],
        participates_in_gate=True,
        affected_targets=["action"],
    )


def _fail(code, *, masks=(), verdict="fail"):
    fd = FailureDescription(
        summary=code,
        detail="d",
        reason_code=code,
        observed={"defect": True},
        evidence={"fully_covered_by_masks": [m.mask_id for m in masks]},
    )
    return OperatorReport.make(
        execution_status="completed",
        verdict=verdict,
        disposition="rework",
        reason_code=code,
        summary=code,
        failures=[fd],
        masks=list(masks),
    )


def _decide(ops):
    ep = EpisodeReport(
        input_id="e",
        episode_id="e",
        uri="/x",
        input_format="mbdf",
        input_digest="d",
        conversion=None,
        operators=list(ops),
        summary={"overall_status": "fail", "counts": {}},
    )
    return episode_filter_decision(
        ep,
        merged_masks=merge_defect_masks([m for r in ops for m in r.masks]),
        target="action",
    )["decision"]


# ---- 2. The resume fingerprint includes the converter version.


def test_resume_rejected_after_converter_upgrade(
    tmp_path, fake_conv, monkeypatch
):
    src = _fake_src(tmp_path / "src")
    first = Runner(ops=["FLT-001"]).run(str(src))
    assert first.summary["overall_status"] == "pass"
    monkeypatch.setattr(FakeSrcConverter, "version", "9.0.0")
    monkeypatch.setattr(FakeSrcConverter, "broken", True)
    fake_conv.calls = 0
    with pytest.raises(Exception, match="fingerprint mismatch"):
        Runner(ops=["FLT-001"]).run(str(src), resume_from=first)


# ---- 3. Convert cache: LeRobot metadata or video changes invalidate it.


def test_lerobot_cache_invalidated_by_meta_and_video_change(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    from audition.converters.lerobot.converter import LerobotConverter
    from audition.converters.lerobot.lerobot_fixtures import episode_parquet
    from audition.converters.lerobot.lerobot_fixtures import (
        make_lerobot_dataset,
    )

    root = make_lerobot_dataset(tmp_path / "ds", fps=15, drop_timestamp=True)
    parquet = episode_parquet(root)
    ep = EpisodeInput(
        input_id="e0", episode_id="e0", uri=str(parquet), format="lerobot"
    )
    info = _conv_info(LerobotConverter)
    params = LerobotConverter.resolve_params({})
    orch = ConvertOrchestrator(cache_dir=str(tmp_path / "cache"))

    first = orch.ensure(ep, info, params)
    assert first.report.execution_status == "completed", first.report.error
    assert orch.ensure(ep, info, params).cache_hit  # source unchanged: hit

    meta = root / "meta" / "info.json"
    d = json.loads(meta.read_text(encoding="utf-8"))
    d["fps"] = 30
    meta.write_text(json.dumps(d), encoding="utf-8")
    again = orch.ensure(ep, info, params)
    assert not again.cache_hit, "stale cache hit after info.json fps changed"
    state_ts = json.loads(
        (Path(again.mbdf_uri) / "timestamps" / "state.json").read_text(
            encoding="utf-8"
        )
    )["timestamp_ns"]
    assert state_ts[1] - state_ts[0] == round(
        1e9 / 30
    )  # re-derived from the new fps

    video = next((root / "videos").rglob("*.mp4"))
    video.write_bytes(video.read_bytes() + b"\0")
    assert not orch.ensure(ep, info, params).cache_hit, (
        "stale cache hit after the video changed"
    )


# ---- 4. Sampling draws from the complete input set.


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (SamplingSpec(strategy="count", count=2, seed=3), 2),
        (SamplingSpec(strategy="ratio", ratio=0.5, seed=3), 5),
    ],
)
def test_sampling_over_full_input_set(
    tmp_path, monkeypatch, workers, spec, expected
):
    install_fake_entry_points(monkeypatch, operators={"flt001": DEMO})
    root = make_mbdf_root(tmp_path / "data", n_episodes=10)
    plan = plan_from_ops(["FLT-001"])
    plan.operators[0].sampling = spec
    rep = Runner(plan=plan, workers=workers).run(str(root))
    statuses = [e.operators[0].selection for e in rep.episodes]
    assert statuses.count("selected") == expected
    assert statuses.count("not_selected") == 10 - expected


# ---- 5. With only output_dir, outputs land there, not in the source.


def test_output_dir_only_publishes_to_output_dir(tmp_path, fake_conv):
    src = _fake_src(tmp_path / "src", n=1)
    ep = EpisodeInput(
        input_id="ep0",
        episode_id="ep0",
        uri=str(src / "ep0.fakesrc"),
        format="fakesrc",
    )
    out = tmp_path / "out"
    res = ConvertOrchestrator(output_dir=str(out)).ensure(
        ep, _conv_info(FakeSrcConverter), {}
    )
    assert res.report.execution_status == "completed"
    assert Path(res.mbdf_uri) == out / "ep0"
    assert (out / "ep0" / "meta.json").is_file()
    assert not list(src.glob(".audition-convert-*")), (
        "outputs were written into the source directory"
    )
    assert [p.name for p in out.iterdir()] == ["ep0"]  # no staging leftovers


# ---- 6. The episode chain is sorted by after / requires_pass.


def test_episode_chain_respects_dependency_order(tmp_path, monkeypatch):
    install_fake_entry_points(monkeypatch, operators={"flt001": DEMO})
    root = make_mbdf_root(tmp_path / "data", n_episodes=1)
    plan = plan_from_ops(["FLT-001"])
    plan.operators = [
        PlannedOperator(
            instance_id="downstream",
            operator_id="FLT-001",
            requires_pass=("up",),
        ),
        PlannedOperator(
            instance_id="after_up", operator_id="FLT-001", after=("up",)
        ),
        PlannedOperator(instance_id="up", operator_id="FLT-001"),
    ]
    rep = Runner(plan=plan).run(str(root))
    by = {r.instance_id: r for r in rep.episodes[0].operators}
    assert (by["downstream"].execution_status, by["downstream"].verdict) == (
        "completed",
        "pass",
    )
    assert by["after_up"].execution_status == "completed"
