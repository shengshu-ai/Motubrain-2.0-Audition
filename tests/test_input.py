# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_input.py
import pytest

from audition.formats.fs import UnsupportedSchemeError
from audition.formats.fs import assert_local
from audition.formats.inputs import EpisodeInput
from audition.formats.inputs import FormatDetectionError
from audition.formats.inputs import compute_input_digest
from audition.formats.inputs import detect_format
from audition.formats.inputs import enumerate_with_converter


class FakeConv:
    converter_id = "fake-to-mbdf"
    source_format = "fake"
    version = "0.1.0"
    emits_mbdf_schema = "0.0.1"
    source_view_api = "fake-view@1"
    target_format = "mbdf"

    def matches(self, uri):
        from pathlib import Path

        return (Path(uri) / "data.fake").exists()


class FakeConvInfo:
    def __init__(self, cls):
        self.cls = cls
        self.converter_id = cls.converter_id
        self.source_format = cls.source_format


class TestFs:
    def test_rejects_remote_scheme(self):
        with pytest.raises(UnsupportedSchemeError):
            assert_local("s3://bucket/ep1")

    def test_bare_and_file_paths_accepted(self, tmp_path):
        assert assert_local(str(tmp_path)) == tmp_path
        assert assert_local(tmp_path.as_uri()) == tmp_path


class TestDetectFormat:
    def test_mbdf_dir_detected(self, tmp_path):
        (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
        assert detect_format(str(tmp_path), []) == "mbdf"

    def test_unique_converter_claim(self, tmp_path):
        (tmp_path / "data.fake").write_text("x", encoding="utf-8")
        assert detect_format(str(tmp_path), [FakeConvInfo(FakeConv)]) == "fake"

    def test_ambiguous_raises(self, tmp_path):
        (tmp_path / "data.fake").write_text("x", encoding="utf-8")
        with pytest.raises(FormatDetectionError) as ei:
            detect_format(
                str(tmp_path), [FakeConvInfo(FakeConv), FakeConvInfo(FakeConv)]
            )
        assert ei.value.code == "CONVERTER_AMBIGUOUS"
        assert len(ei.value.candidates) == 2

    def test_empty_episode_dir_under_root_detected_as_mbdf(self, tmp_path):
        """An empty episode directory under the root is a broken MBDF episode.

        The skeleton check catches it instead of failing format detection.
        """
        (tmp_path / "empty_ep").mkdir()
        assert detect_format(str(tmp_path), []) == "mbdf"

    def test_dirs_without_episode_markers_not_mbdf(self, tmp_path):
        """A non-empty directory without meta.json/state.pt is not MBDF.

        Directory-based source data is an example.
        """
        (tmp_path / "ep_a").mkdir()
        (tmp_path / "ep_a" / "video.mp4").write_text("x", encoding="utf-8")
        with pytest.raises(FormatDetectionError) as ei:
            detect_format(str(tmp_path), [])
        assert ei.value.code == "FORMAT_UNDETECTED"

    def test_empty_root_undetected(self, tmp_path):
        with pytest.raises(FormatDetectionError) as ei:
            detect_format(str(tmp_path), [])
        assert ei.value.code == "FORMAT_UNDETECTED"

    def test_no_match_raises_undetected(self, tmp_path):
        (tmp_path / "random.bin").write_text("x", encoding="utf-8")
        with pytest.raises(FormatDetectionError) as ei:
            detect_format(str(tmp_path), [])
        assert ei.value.code == "FORMAT_UNDETECTED"


class TestDigest:
    def test_content_digest_stable_and_sensitive(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
        d1 = compute_input_digest(str(tmp_path))
        d2 = compute_input_digest(str(tmp_path))
        assert d1 == d2
        (tmp_path / "a.txt").write_text("world!", encoding="utf-8")
        assert compute_input_digest(str(tmp_path)) != d1

    def test_stat_and_uri_modes(self, tmp_path):
        assert compute_input_digest(str(tmp_path), mode="uri").startswith(
            "uri:"
        )
        assert compute_input_digest(str(tmp_path), mode="stat").startswith(
            "stat:"
        )


class TestEnumerateWithConverter:
    def test_converter_drives_enumeration(self, tmp_path):
        class EnumConv(FakeConv):
            def iter_episodes(self, root, params):
                yield EpisodeInput(
                    input_id="ep-a", episode_id="EPA", uri=f"{root}/a"
                )
                yield EpisodeInput(
                    input_id="ep-b", episode_id="EPA", uri=f"{root}/b"
                )

        infos = FakeConvInfo(EnumConv)
        eps = enumerate_with_converter(str(tmp_path), infos, {})
        assert [e.input_id for e in eps] == ["ep-a", "ep-b"]
        # Duplicate episode_id with distinct input_ids: both are kept.
        assert eps[0].episode_id == eps[1].episode_id == "EPA"
        assert eps[0].input_id != eps[1].input_id
