# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the conversion cache key and `ConvertOrchestrator`."""

import concurrent.futures
import json
import pathlib
import threading

from audition import reporting
from audition.formats import convert
from audition.formats import inputs
from audition.tools import testing


class ConvInfo:
    """Minimal stand-in for the registry entry of the fake converter."""

    converter_id = testing.FakeFmtConverter.converter_id
    version = testing.FakeFmtConverter.version
    cls = testing.FakeFmtConverter


def make_src(tmp_path: pathlib.Path, name: str = "a") -> pathlib.Path:
    """Creates a source episode of the fake format."""
    src = tmp_path / "src" / name
    src.mkdir(parents=True)
    (src / "data.fake").write_text(f"payload-{name}", encoding="utf-8")
    return src


def ep_for(src: pathlib.Path, name: str = "a") -> inputs.EpisodeInput:
    """Returns the episode input of a source episode."""
    return inputs.EpisodeInput(
        input_id=name, episode_id=name, uri=str(src), format="fakefmt"
    )


class TestCacheKey:
    def test_sensitivity(self) -> None:
        base = convert.cache_key("/x", "d1", "c", "1", {})
        assert base == convert.cache_key("/x", "d1", "c", "1", {})
        assert base != convert.cache_key("/x", "d2", "c", "1", {})
        assert base != convert.cache_key("/x", "d1", "c", "2", {})
        assert base != convert.cache_key("/x", "d1", "c", "1", {"preset": "y"})
        assert base != convert.cache_key("/y", "d1", "c", "1", {})


class TestOrchestrator:
    def test_first_convert_then_cache_hit(self, tmp_path: pathlib.Path) -> None:
        src = make_src(tmp_path)
        orchestrator = convert.ConvertOrchestrator(cache_dir=tmp_path / "cache")
        first = orchestrator.ensure(ep_for(src), ConvInfo, {})
        assert first.cache_hit is False
        assert (pathlib.Path(first.mbdf_uri) / "meta.json").exists()
        second = orchestrator.ensure(ep_for(src), ConvInfo, {})
        assert second.cache_hit is True
        assert second.mbdf_uri == first.mbdf_uri
        # The converter ran only once.
        assert orchestrator._convert_calls == 1
        # The report of the hit says that the product was reused.
        assert "convert cache" in "".join(second.report.warnings)

    def test_product_matches_report_after_episode_is_renamed(self, tmp_path):
        src = make_src(tmp_path)
        cache = convert.ConvertOrchestrator(cache_dir=tmp_path / "cache")
        for name in (
            "episode_000000",
            "dataset.episode_000000",
            "episode_000000",
        ):
            result = cache.ensure(ep_for(src, name), ConvInfo, {})
            meta = pathlib.Path(result.mbdf_uri) / "meta.json"
            assert json.loads(meta.read_text())["episode_id"] == name
            assert result.report.episode_id == name
        assert result.cache_hit

    def test_concurrent_cache_writers_share_only_the_finished_product(
        self, tmp_path
    ):
        barrier = threading.Barrier(2)

        class ParallelConverter(testing.FakeFmtConverter):
            def convert(self, episode, output_dir, params):
                barrier.wait(timeout=5)
                return super().convert(episode, output_dir, params)

        class ParallelInfo(ConvInfo):
            cls = ParallelConverter

        src = make_src(tmp_path)
        root = tmp_path / "cache"
        cache = convert.ConvertOrchestrator(cache_dir=root, cleanup="always")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda _: cache.ensure(ep_for(src), ParallelInfo, {}),
                    range(2),
                )
            )
        product = pathlib.Path(results[0].mbdf_uri)
        assert {result.mbdf_uri for result in results} == {str(product)}
        assert list(root.iterdir()) == [product]
        assert cache.ensure(ep_for(src), ParallelInfo, {}).cache_hit

    def test_source_change_invalidates(self, tmp_path: pathlib.Path) -> None:
        src = make_src(tmp_path)
        orchestrator = convert.ConvertOrchestrator(cache_dir=tmp_path / "cache")
        orchestrator.ensure(ep_for(src), ConvInfo, {})
        (src / "data.fake").write_text("payload-changed", encoding="utf-8")
        second = orchestrator.ensure(ep_for(src), ConvInfo, {})
        assert second.cache_hit is False
        assert orchestrator._convert_calls == 2

    def test_corrupt_cache_reconverts(self, tmp_path: pathlib.Path) -> None:
        src = make_src(tmp_path)
        orchestrator = convert.ConvertOrchestrator(cache_dir=tmp_path / "cache")
        first = orchestrator.ensure(ep_for(src), ConvInfo, {})
        # Tamper with a cached file. Sample verification covers the first
        # and the last file of the manifest: camera.pt and state.pt.
        (pathlib.Path(first.mbdf_uri) / "state.pt").write_text(
            "corrupted", encoding="utf-8"
        )
        second = orchestrator.ensure(ep_for(src), ConvInfo, {})
        assert second.cache_hit is False
        assert (
            (pathlib.Path(second.mbdf_uri) / "data.txt")
            .read_text(encoding="utf-8")
            .startswith("converted:")
        )

    def test_output_dir_publish_copies(self, tmp_path: pathlib.Path) -> None:
        src = make_src(tmp_path)
        orchestrator = convert.ConvertOrchestrator(
            cache_dir=tmp_path / "cache", output_dir=tmp_path / "published"
        )
        outcome = orchestrator.ensure(ep_for(src), ConvInfo, {})
        published = tmp_path / "published" / "a"
        assert (published / "meta.json").exists()
        assert pathlib.Path(outcome.mbdf_uri) == published
        # The cache and the published directory are independent, because
        # publishing makes a deep copy.
        assert (tmp_path / "cache").is_dir()

    def test_conversion_failure_reported_not_raised(
        self, tmp_path: pathlib.Path
    ) -> None:
        class FailingConv(testing.FakeFmtConverter):
            def convert(
                self,
                episode: inputs.EpisodeInput,
                output_dir: pathlib.Path,
                params: dict,
            ) -> reporting.ConversionReport:
                return reporting.ConversionReport(
                    episode_id=episode.episode_id,
                    converter={
                        "converter_id": self.converter_id,
                        "version": self.version,
                    },
                    params={},
                    execution_status="error",
                    error={
                        "type": "InfrastructureError",
                        "kind": "infrastructure",
                        "message": "decoding failed",
                    },
                )

        class FailingInfo(ConvInfo):
            cls = FailingConv

        src = make_src(tmp_path)
        orchestrator = convert.ConvertOrchestrator(cache_dir=tmp_path / "cache")
        outcome = orchestrator.ensure(ep_for(src), FailingInfo, {})
        assert outcome.report.execution_status == "error"
        assert outcome.mbdf_uri is None
        # A failed conversion leaves no cache entry.
        assert not (tmp_path / "cache" / "tmp").exists()
