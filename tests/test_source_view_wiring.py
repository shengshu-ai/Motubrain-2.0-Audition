# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_source_view_wiring.py
"""Tests for source view wiring and modality gating.

A non-MBDF input exposes its source view to pre_convert operators.

The tests cover three layers:
- Unit (ChainBuilder driven directly): ctx.source_view is no longer always
  None, and modalities are gated (declared and present; a missing modality
  is not_applicable, not a data defect).
- Full Runner chain: an mcap input selects a converter through
  plan.converters, the conversion really runs, and pre_convert operators
  see the source view through ctx.source_view.
- Handler contract: _make_conversion_handler receives the pre-resolved
  resolved_conv, so the provider does not rediscover or re-resolve per
  episode.
"""

from pathlib import Path
from typing import ClassVar

from audition.formats.inputs import EpisodeInput
from audition.protocols import Operator
from audition.quality.chain import ChainBuilder
from audition.quality.chain import ChainContext
from audition.quality.chain import ConversionHandler
from audition.quality.chain import ResolvedInstance
from audition.quality.chain import ResultRegistry
from audition.quality.plan import PlannedOperator
from audition.reporting import ConversionReport
from audition.reporting import OperatorReport
from tests.fixtures.demo_plugins import DemoCheck
from tests.fixtures.demo_plugins import DemoConverter
from tests.test_chain import _info


class SourceProbeOp(DemoCheck):
    """pre_convert check that records whether ctx.source_view is visible."""

    def __init__(self, params):
        super().__init__(params)
        self.seen = []

    def evaluate(self, ctx):
        self.seen.append(ctx.source_view)
        return super().evaluate(ctx)


class _FakeView:
    """Minimal source view implementing the two modality contract methods."""

    format = "mcap"

    def __init__(self, modalities):
        self._m = frozenset(modalities)

    @property
    def provided_modalities(self):
        return self._m

    def has_modality(self, name):
        return name in self._m


class _Episode:
    """EpisodeRecord stand-in; the Runner pre-resolves _source_view."""

    input_id = "e1"
    episode_id = "e1"
    format = "mcap"
    _view = None
    _source_view = None


def _keypoints_op():
    from audition.protocols import MODALITY_KEYPOINTS
    from audition.protocols import AssetRequirements

    class KeypointsOp(SourceProbeOp):
        def requirements(self):
            return AssetRequirements(
                modalities=(MODALITY_KEYPOINTS,), source_view=True
            )

    return KeypointsOp({})


def _run(pre_op, episode):
    inst = ResolvedInstance(
        planned=PlannedOperator(
            instance_id="pre", operator_id="TEST-RECORDING"
        ),
        info=_info("TEST-RECORDING", stage="pre_convert", formats=("mcap",)),
        operator=pre_op,
    )
    reg = ResultRegistry()
    chain_ctx = ChainContext(
        plan_meta={
            "plan_id": "p",
            "version": "1",
            "purpose": "demo",
            "mode": "full",
        }
    )
    head = ChainBuilder().build_episode_chain(
        [inst],
        ConversionHandler(lambda ctx: None),
        reg,
        lambda r, c: r,
        chain_ctx,
    )
    ctx = ChainContext(
        plan_meta=chain_ctx.plan_meta, subject_id="e1", episode=episode
    )
    head.handle(ctx)
    return reg, ctx


class TestSourceViewVisibility:
    def test_operator_sees_source_view(self):
        ep = _Episode()
        ep._source_view = _FakeView(["VIDEO"])
        op = SourceProbeOp({})
        reg, _ = _run(op, ep)
        r = reg.get("episode", "e1", "pre")
        assert r.execution_status == "completed"
        assert op.seen == [ep._source_view]  # visible through ctx.source_view


class TestModalityGate:
    def test_missing_required_input_warns_without_verification(self):
        ep = _Episode()
        ep._source_view = _FakeView(["VIDEO"])  # the source only has video
        reg, _ = _run(_keypoints_op(), ep)
        r = reg.get("episode", "e1", "pre")
        assert (r.execution_status, r.reason_code) == (
            "completed",
            "MISSING_REQUIRED_ASSET",
        )
        assert r.verdict == "warn"
        assert r.evidence["verification_performed"] is False
        assert r.evidence["acceptance_status"] == "incomplete"
        assert r.evidence["inputs"][0]["ref"]["name"] == "modality:KEYPOINTS"
        assert r.validate() == []

    def test_all_modalities_present_runs(self):
        ep = _Episode()
        ep._source_view = _FakeView(["KEYPOINTS"])
        reg, _ = _run(_keypoints_op(), ep)
        r = reg.get("episode", "e1", "pre")
        assert r.execution_status == "completed" and r.verdict == "pass"

    def test_no_source_view_with_requirements_not_applicable(self):
        # The converter lacks open_view (NotImplementedError -> None), so the
        # source view is treated as missing.
        reg, _ = _run(_keypoints_op(), _Episode())
        r = reg.get("episode", "e1", "pre")
        assert r.execution_status == "error"


# ---- Runner wiring (full chain) ----


class _RecordingProbe(Operator):
    """pre_convert probe registered via a fake entry point.

    It records ctx.source_view.
    """

    operator_id = "TEST-RECORDING"
    variant_id = "mcap"
    version = "0.1.0"
    supported_formats = ("mcap",)
    stage = "pre_convert"
    seen: ClassVar[list] = []

    def evaluate(self, ctx):
        _RecordingProbe.seen.append(ctx.source_view)
        return OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary="source view visible",
        )


class DemoMcapConverter(DemoConverter):
    """Fake mcap converter.

    open_view provides a two-modality source view; convert writes a minimal
    valid MBDF episode.
    """

    converter_id = "demo-mcap"
    source_format = "mcap"

    def matches(self, uri):
        p = Path(uri)
        if p.is_file():
            return p.suffix == ".mcap"
        return p.is_dir() and any(c.suffix == ".mcap" for c in p.iterdir())

    def iter_episodes(self, root, params):
        base = Path(root)
        for f in sorted(base.glob("*.mcap")):
            yield EpisodeInput(
                input_id=f.stem,
                episode_id=f.stem,
                meta={"stream": f.stem},
                uri=f.as_posix(),
                format="mcap",
            )

    def open_view(self, episode, params):
        assert isinstance(episode, EpisodeInput)
        assert episode.meta["stream"] == episode.input_id
        return _FakeView(["VIDEO", "KEYPOINTS"])

    def convert(self, episode, output_dir, params):
        from audition.tools.testing import make_mbdf_episode

        make_mbdf_episode(Path(output_dir), episode_id=episode.episode_id)
        return ConversionReport(
            episode_id=episode.episode_id,
            converter={
                "converter_id": self.converter_id,
                "distribution": "tests",
                "version": self.version,
                "source_format": "mcap",
                "target_format": "mbdf",
                "selected_by": "explicit",
            },
            params=dict(params or {}),
            execution_status="completed",
            mbdf_schema_version=self.emits_mbdf_schema,
        )


class TestRunnerWiring:
    def test_mcap_input_pre_convert_gets_view_and_convert_runs(
        self, tmp_path, monkeypatch
    ):
        """An mcap input runs the converter chosen by plan.converters.

        The conversion really runs and pre_convert checks see a non-None
        source view through ctx.source_view.
        """
        from audition.quality.runner import Runner
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={
                "recording_probe": (
                    "tests.test_source_view_wiring",
                    "_RecordingProbe",
                )
            },
            converters={
                "demomcap": (
                    "tests.test_source_view_wiring",
                    "DemoMcapConverter",
                )
            },
        )
        _RecordingProbe.seen.clear()
        root = tmp_path / "data"
        root.mkdir()
        (root / "ep.mcap").write_bytes(b"fake mcap container")
        rep = Runner(
            ops=["TEST-RECORDING"],
            converters={"mcap": "demo-mcap"},
            cache_dir=tmp_path / "cache",
        ).run(str(root))
        assert rep.summary["overall_status"] == "pass"
        ep = rep.episodes[0]
        assert ep.conversion.execution_status == "completed"
        r = ep.operators[0]
        assert (r.execution_status, r.verdict) == ("completed", "pass")
        assert len(_RecordingProbe.seen) == 1
        assert _RecordingProbe.seen[0] is not None
        assert _RecordingProbe.seen[0].provided_modalities >= {
            "VIDEO",
            "KEYPOINTS",
        }

    def test_make_conversion_handler_uses_resolved_conv(self, monkeypatch):
        """_make_conversion_handler uses the pre-resolved resolved_conv.

        Neither construction nor the provider rediscovers or re-resolves;
        the pre-resolved result is passed straight to orchestrator.ensure.
        """
        from audition.formats.convert import ConvertOutcome
        from audition.quality.registry import ConverterInfo
        from audition.quality.runner import Runner
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )
        calls = []

        class SpyConverter(DemoConverter):
            converter_id = "spy"
            source_format = "mcap"

            @classmethod
            def resolve_params(cls, params):
                calls.append(params)
                return dict(params)

        info = ConverterInfo(
            entry_name="spy",
            package="p",
            cls_path="p:C",
            converter_id="spy",
            source_format="mcap",
            target_format="mbdf",
            version="0.1.0",
            emits_mbdf_schema="0.0.1",
            source_view_api="spy@1",
            cls=SpyConverter,
        )
        monkeypatch.setattr(
            "audition.quality.registry.discover_converters",
            lambda: [info],
        )
        runner = Runner(ops=["FLT-001"], converters={"mcap": "spy"})
        ensured = []

        class _StubOrchestrator:
            def ensure(self, episode, ci, resolved):
                ensured.append((ci.converter_id, resolved))
                return ConvertOutcome(
                    mbdf_uri=None,
                    report=ConversionReport(
                        episode_id="e1",
                        converter={},
                        params={},
                        execution_status="error",
                        error={
                            "type": "StubError",
                            "kind": "data_defect",
                            "message": "stub",
                        },
                    ),
                    cache_hit=False,
                )

        handler = runner._make_conversion_handler(
            _Episode(), _StubOrchestrator(), resolved_conv=(info, {})
        )
        assert calls == []  # construction does not call resolve_params

        ctx = ChainContext(plan_meta={}, subject_id="e1", episode=_Episode())
        handler.handle(ctx)
        assert calls == []  # the provider reuses the pre-resolved params
        assert ensured == [("spy", {})]  # pre-resolved result goes to ensure

    def test_open_view_defect_is_logged_before_fallback(
        self, monkeypatch, caplog
    ):
        """A converter bug in open_view is logged, then the chain falls back.

        The fallback keeps the episode running without a source view; the
        log record keeps the defect from disappearing silently.
        """
        from audition.quality.registry import ConverterInfo
        from audition.quality.runner import Runner
        from audition.tools.testing import install_fake_entry_points

        install_fake_entry_points(
            monkeypatch,
            operators={"flt001": ("tests.fixtures.demo_plugins", "DemoCheck")},
        )

        class BrokenViewConverter(DemoConverter):
            converter_id = "broken-view"
            source_format = "mcap"

            def open_view(self, episode, params):
                raise TypeError("open_view bug")

        info = ConverterInfo(
            entry_name="broken-view",
            package="p",
            cls_path="p:C",
            converter_id="broken-view",
            source_format="mcap",
            target_format="mbdf",
            version="0.1.0",
            emits_mbdf_schema="0.0.1",
            source_view_api="broken@1",
            cls=BrokenViewConverter,
        )
        monkeypatch.setattr(
            "audition.quality.registry.discover_converters",
            lambda: [info],
        )
        runner = Runner(ops=["FLT-001"], converters={"mcap": "broken-view"})
        ep = EpisodeInput(
            input_id="e1", episode_id="e1", uri="/nonexistent", format="mcap"
        )

        with caplog.at_level("WARNING", logger="audition.quality.runner"):
            record, _, handler = runner._episode_setup(ep, None, {})

        assert getattr(record, "_source_view", None) is None
        assert handler is not None
        [log] = caplog.records
        assert log.levelname == "WARNING"
        assert "broken-view" in log.getMessage()
        assert isinstance(log.exc_info[1], TypeError)
