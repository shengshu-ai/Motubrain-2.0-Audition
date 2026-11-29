# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for MBDF schema negotiation, enumeration and `MbdfView`."""

import pathlib

import pytest
import torch

from audition import protocols
from audition import status
from audition.formats import mbdf
from audition.formats.mbdf import schema
from audition.formats.mbdf import view as view_lib
from audition.tools import testing
from tests.fixtures import media


class TestSchema:
    def test_supported(self) -> None:
        assert schema.negotiate_schema("0.0.1") == (True, None)

    def test_unsupported(self) -> None:
        ok, reason = schema.negotiate_schema("9.9.9")
        assert ok is False and reason == "UNSUPPORTED_SCHEMA"


class TestView:
    def test_lazy_loaders(self, tmp_path: pathlib.Path) -> None:
        root = testing.make_mbdf_root(tmp_path, n_episodes=2, n_frames=50)
        episodes = mbdf.enumerate_mbdf_root(str(root))
        assert len(episodes) == 2
        assert episodes[0].input_id != episodes[1].input_id
        # The first two episodes of make_mbdf_root share one episode_id.
        assert episodes[0].episode_id == episodes[1].episode_id
        view = view_lib.MbdfView(episodes[0].uri, episodes[0].episode_id)
        assert view.mbdf_schema_version == "0.0.1"
        assert "endpose_left" in view.list_signals()
        assert "cam_high" in view.list_cameras()
        assert view.list_videos() == []
        assert view.frame_count() == 50
        signal = view.load_signal("endpose_left")
        assert isinstance(signal, torch.Tensor) and signal.shape == (50, 55)
        camera = view.load_camera("cam_high")
        assert isinstance(camera, protocols.CameraPayload)
        assert camera.intrinsic.shape == (3, 3)
        assert view.signal_spec("endpose_left").role == "state"
        # The episode stores no validity flags.
        assert view.load_validity("endpose_left") is None
        assert view.load_validity("nope") is None

    def test_missing_camera_file_raises(self, tmp_path: pathlib.Path) -> None:
        episode_dir = testing.make_mbdf_episode(
            tmp_path, cameras={"cam_high": None}
        )
        view = view_lib.MbdfView(str(episode_dir), "ep")
        # A missing camera.pt is a readable infrastructure error; operators
        # translate it into a data defect.
        with pytest.raises(status.InfrastructureError):
            view.load_camera("cam_high")

    def test_deterministic_enumeration(self, tmp_path: pathlib.Path) -> None:
        root = testing.make_mbdf_root(tmp_path, n_episodes=3)
        first = [e.input_id for e in mbdf.enumerate_mbdf_root(str(root))]
        second = [e.input_id for e in mbdf.enumerate_mbdf_root(str(root))]
        assert first == second == sorted(first)

    def test_empty_episode_dir_enumerated_only_at_top_level(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Only an empty directory directly below the root is an episode.

        It is returned as a candidate for a defective episode. Empty
        directories inside an episode or deeper in the tree are not episodes.
        """
        root = testing.make_mbdf_root(tmp_path, n_episodes=1)
        (root / "empty_ep").mkdir()
        (root / "ep_000" / "scratch").mkdir()
        input_ids = [e.input_id for e in mbdf.enumerate_mbdf_root(str(root))]
        assert "empty_ep" in input_ids
        assert not any(i.endswith("scratch") for i in input_ids)


class TestViewIsolation:
    """An operator that edits tensors in place must not pollute the cache."""

    def test_signal_inplace_mutation_does_not_pollute_cache(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep")
        view = view_lib.MbdfView(str(episode_dir), "ep-000")
        first = view.load_signal("endpose_left")
        # In-place edit, as a malicious or careless operator would do.
        first -= 12345.0
        second = view.load_signal("endpose_left")
        assert not torch.equal(first, second)
        # Later operators still read the original data.
        assert torch.all(second == 0)

    def test_camera_payload_isolated(self, tmp_path: pathlib.Path) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep")
        view = view_lib.MbdfView(str(episode_dir), "ep-000")
        first = view.load_camera("cam_high")
        first.intrinsic -= 1.0
        second = view.load_camera("cam_high")
        assert second.intrinsic[0][0] == 811.9

    def test_frame_count_survives_mutation(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=30)
        view = view_lib.MbdfView(str(episode_dir), "ep-000")
        view.load_signal("endpose_left").fill_(7.0)
        # The frame count is not derived from the polluted copy.
        assert view.frame_count() == 30


class TestVideoReadOnlyBounded:
    def _episode_with_video(
        self, tmp_path: pathlib.Path, n: int = 6
    ) -> view_lib.MbdfView:
        episode_dir = testing.make_mbdf_episode(tmp_path / "ep", n_frames=n)
        media.write_test_video(episode_dir / "cam_high.mp4", n=n)
        return view_lib.MbdfView(str(episode_dir), "ep-000")

    def test_frames_read_only(self, tmp_path: pathlib.Path) -> None:
        view = self._episode_with_video(tmp_path)
        frames = list(view.open_video("cam_high"))
        assert len(frames) == 6
        # An in-place write must be rejected.
        with pytest.raises(ValueError, match="read-only"):
            frames[0][0, 0, 0] = 255

    def test_max_frames_bound(self, tmp_path: pathlib.Path) -> None:
        view = self._episode_with_video(tmp_path, n=6)
        assert len(list(view.open_video("cam_high", max_frames=4))) == 4
        # No bound by default.
        assert len(list(view.open_video("cam_high"))) == 6

    def test_default_open_video_signature_compat(
        self, tmp_path: pathlib.Path
    ) -> None:
        view = self._episode_with_video(tmp_path, n=3)
        assert len(list(view.open_video("cam_high"))) == 3
