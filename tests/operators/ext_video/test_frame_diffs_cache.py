# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for the bounded per-view cache of frame differences.

The frame differences used by EXT-015 are reused per view without caching
decoded pixels.
"""

from collections.abc import Iterator
import os
import pathlib

import numpy as np
import pytest

from audition import status
from audition.operators.ext_video import common


class FakeVideoView:
    """Minimal view that serves in-memory frames and counts decode passes."""

    def __init__(
        self, path: pathlib.Path, frames: list[np.ndarray] | None = None
    ) -> None:
        self.path = path
        self.frames = (
            frames
            if frames is not None
            else [np.full((8, 8, 3), i * 11, dtype=np.uint8) for i in range(8)]
        )
        self.calls = 0
        self.fail_at: int | None = None
        self.change_during_decode = False

    def video_info(self, camera: str) -> dict[str, str]:
        return {"path": str(self.path)}

    def open_video(self, camera: str, max_frames: int) -> Iterator[np.ndarray]:
        self.calls += 1
        for i, frame in enumerate(self.frames[:max_frames]):
            if i == self.fail_at:
                raise OSError("broken frame")
            if self.change_during_decode and i == 1:
                self.path.write_bytes(self.path.read_bytes() + b"x")
            yield frame


@pytest.fixture
def view(tmp_path: pathlib.Path) -> FakeVideoView:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"asset")
    return FakeVideoView(path)


def test_same_key_decodes_once_and_mutation_cannot_poison_cache(
    view: FakeVideoView,
) -> None:
    first = common.frame_diffs(view, "head", 8, 4)
    saved = first.copy()
    first[1] = -1000
    second = common.frame_diffs(view, "head", 8, 4)
    assert second.tobytes() == saved.tobytes()
    second.setflags(write=True)
    second[1] = 999
    third = common.frame_diffs(view, "head", 8, 4)
    assert third.tobytes() == saved.tobytes()
    assert view.calls == 1


def test_camera_window_stride_and_view_are_isolated(
    view: FakeVideoView,
) -> None:
    for camera, limit, stride in [
        ("head", 8, 4),
        ("left", 8, 4),
        ("head", 7, 4),
        ("head", 8, 2),
    ]:
        common.frame_diffs(view, camera, limit, stride)
    assert view.calls == 4
    other_view = FakeVideoView(view.path)
    common.frame_diffs(other_view, "head", 8, 4)
    assert other_view.calls == 1


def test_replaced_asset_and_algorithm_version_do_not_reuse(
    view: FakeVideoView,
) -> None:
    common.frame_diffs(view, "head", 8, 4)
    view.path.write_bytes(b"different asset bytes")
    common.frame_diffs(view, "head", 8, 4)
    common.cached_video_feature(
        view, "head", ("other-algorithm/1", 8, 4), lambda: np.array([999.0])
    )
    assert common.frame_diffs(view, "head", 8, 4)[1] == 11
    assert view.calls == 2


def test_asset_changed_during_decode_is_not_cached(
    view: FakeVideoView,
) -> None:
    view.change_during_decode = True
    common.frame_diffs(view, "head", 8, 4)
    common.frame_diffs(view, "head", 8, 4)
    assert view.calls == 2


def test_asset_replacement_with_same_size_and_mtime_is_not_reused(
    view: FakeVideoView,
) -> None:
    common.frame_diffs(view, "head", 8, 4)
    stat = view.path.stat()
    replacement = view.path.with_suffix(".replacement")
    replacement.write_bytes(b"other")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(view.path)
    common.frame_diffs(view, "head", 8, 4)
    assert view.calls == 2


def test_partial_failure_not_cached(view: FakeVideoView) -> None:
    view.fail_at = 2
    for _ in range(2):
        with pytest.raises(status.EvidenceInsufficientError, match="frame 2 "):
            common.frame_diffs(view, "head", 8, 4)
    view.fail_at = None
    result = common.frame_diffs(view, "head", 8, 4)
    assert result.shape == (8,)
    common.frame_diffs(view, "head", 8, 4)
    assert view.calls == 3


def test_slots_or_unidentified_video_falls_back(view: FakeVideoView) -> None:
    class SlotsView:
        """View that cannot take new attributes, so it cannot hold a cache."""

        __slots__ = ("inner",)

        def __init__(self, inner: FakeVideoView) -> None:
            self.inner = inner

        def video_info(self, camera: str) -> dict[str, str]:
            return self.inner.video_info(camera)

        def open_video(
            self, camera: str, max_frames: int
        ) -> Iterator[np.ndarray]:
            return self.inner.open_video(camera, max_frames)

    slots_view = SlotsView(view)
    common.frame_diffs(slots_view, "head", 8, 4)
    common.frame_diffs(slots_view, "head", 8, 4)
    assert view.calls == 2
    view.path = pathlib.Path("/nonexistent/frame-diff-cache-test.mp4")
    common.frame_diffs(view, "head", 8, 4)
    common.frame_diffs(view, "head", 8, 4)
    assert view.calls == 4


def test_total_byte_bound_lru_and_oversized_result(
    view: FakeVideoView, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "VIDEO_FEATURE_CACHE_BYTES", 64)
    common.frame_diffs(view, "head", 4, 4)  # 32 bytes
    common.frame_diffs(view, "head", 3, 4)  # 24 bytes
    common.frame_diffs(view, "head", 4, 2)  # Evicts the oldest 32 bytes.
    cache = view._audition_video_feature_cache
    assert cache.nbytes == 56 and len(cache.values) == 2
    common.frame_diffs(view, "head", 4, 4)
    assert view.calls == 4
    oversized = FakeVideoView(view.path, view.frames * 2)
    common.frame_diffs(oversized, "head", 16, 4)
    common.frame_diffs(oversized, "head", 16, 4)
    assert oversized.calls == 2
    assert oversized._audition_video_feature_cache.nbytes == 0


def test_entry_limit_bounds_small_feature_bookkeeping(
    view: FakeVideoView, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "VIDEO_FEATURE_CACHE_ENTRIES", 2)
    for camera in ("one", "two", "three"):
        common.frame_diffs(view, camera, 1, 4)
    assert len(view._audition_video_feature_cache.values) == 2
    assert view._audition_video_feature_cache.nbytes == 16


def test_dtype_and_values_match_original_formula_at_shape_boundaries(
    view: FakeVideoView,
) -> None:
    rng = np.random.default_rng(49)
    view.frames = [
        rng.integers(0, 256, size=shape, dtype=np.uint8)
        for shape in [(8, 8, 3), (8, 8, 3), (12, 8, 3), (12, 8, 3)]
    ]
    expected_values, previous = [], None
    for frame in view.frames:
        luma = common.luma(frame[::4, ::4])
        expected_values.append(
            float("inf")
            if previous is None or previous.shape != luma.shape
            else float(np.abs(luma - previous).mean())
        )
        previous = luma
    expected = np.asarray(expected_values, dtype=np.float64)
    for _ in range(2):
        actual = common.frame_diffs(view, "head", 4, 4)
        assert actual.dtype == np.float64
        assert actual.tobytes() == expected.tobytes()
    assert view.calls == 1


def test_brightness_supplies_compatible_colour_features(view):
    from audition.operators.ext_video import photometry

    rng = np.random.default_rng(7)
    view.frames = [
        rng.integers(0, 256, size=(842, 846, 3), dtype=np.uint8)
        for _ in range(8)
    ]
    roi = (0.1, 0.15, 0.8, 0.85)
    regions = [common.crop(frame[::2, ::2], roi) for frame in view.frames[:6]]
    expected = (
        np.array([common.luma(region).mean() for region in regions]),
        np.array([region.reshape(-1, 3).mean(axis=0) for region in regions]),
    )
    photometry.luma_statistics(view, "head", roi, 6, 2)
    actual = photometry.frame_colors(view, "head", roi, 6, 2)
    assert view.calls == 1
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(observed, reference)
    photometry.frame_colors(view, "head", None, 6, 2)
    photometry.frame_colors(view, "head", roi, 3, 2)
    view.path.write_bytes(b"updated")
    photometry.frame_colors(view, "head", roi, 6, 2)
    assert view.calls == 4


def test_colour_first_supplies_brightness_statistics(view):
    from audition.operators.ext_video import photometry

    roi = (0.1, 0.15, 0.8, 0.85)
    reference_view = FakeVideoView(view.path, view.frames)
    expected = photometry.luma_statistics(reference_view, "head", roi, 6, 2)

    photometry.frame_colors(view, "head", roi, 6, 2)
    actual = photometry.luma_statistics(view, "head", roi, 6, 2)

    assert view.calls == 1
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(observed, reference)


def test_full_exposure_supplies_sampled_flags_and_adjacent_diffs(view):
    from audition.operators.ext_video import exposure

    rng = np.random.default_rng(63)
    view.frames = [
        rng.integers(0, level, (64, 89, 3), dtype=np.uint8)
        for level in (8, 17, 24, 255)
    ]
    thresholds = {
        "black_p99_max": 10,
        "dark_level": 16,
        "bright_level": 240,
        "underexposed_fraction": 0.9,
        "overexposed_fraction": 0.9,
    }
    reference_view = FakeVideoView(view.path, view.frames)
    expected = exposure.flags(reference_view, "head", 4, 4, **thresholds)
    expected_diffs = common.frame_diffs(reference_view, "head", 4, 4)
    exposure.flags(view, "head", 4, 1, **thresholds)

    np.testing.assert_array_equal(
        exposure.flags(view, "head", 4, 4, **thresholds), expected
    )
    np.testing.assert_array_equal(
        exposure.frame_diffs(view, "head", 4, 4), expected_diffs
    )
    assert view.calls == 1


@pytest.mark.parametrize("singleton_channel", [False, True])
def test_grayscale_photometry_reuses_neutral_channel_means(
    view, singleton_channel
):
    from audition.operators.ext_video import photometry

    grey = np.tile(np.arange(1, 9, dtype=np.uint8), (6, 1))
    view.frames = [grey[..., None] if singleton_channel else grey]
    roi = (0.25, 0.0, 0.75, 1.0)
    photometry.luma_statistics(view, "head", roi, 1, 1)
    for _ in range(2):
        brightness, rgb = photometry.frame_colors(view, "head", roi, 1, 1)
        np.testing.assert_array_equal(brightness, [4.5])
        np.testing.assert_array_equal(rgb, [[4.5, 4.5, 4.5]])
    assert view.calls == 1


@pytest.mark.parametrize(
    "ids",
    [
        ["EXT-014", "EXT-015", "EXT-019", "VID-002"],
        ["EXT-019", "EXT-015", "EXT-014", "VID-002"],
        ["VID-002", "EXT-014", "EXT-015", "EXT-019"],
    ],
)
def test_custom_plan_shares_full_scan_without_changing_operator_order(
    tmp_path, monkeypatch, ids
):
    import audition
    from audition.formats.mbdf.view import MbdfView
    from tests.operators.ext_video import extvideo_helpers as helpers

    episode = helpers.make_episode(tmp_path, helpers.flat_frames(8))
    opens = []
    open_video = MbdfView.open_video

    def trace(reader, camera, max_frames=None):
        opens.append((camera, max_frames))
        return open_video(reader, camera, max_frames=max_frames)

    monkeypatch.setattr(MbdfView, "open_video", trace)
    plan = audition.plan_from_ops(ids)
    for index, entry in enumerate(plan.operators):
        entry.params["cameras"] = [helpers.CAMERA]
        if index:
            entry.after = (plan.operators[index - 1].instance_id,)
    report = audition.inspect(str(episode), format="mbdf", plan=plan)
    rows = report.episodes[0].operators
    assert {row.operator_id for row in rows} == set(ids)
    assert all(row.execution_status == "completed" for row in rows), [
        (row.operator_id, row.summary) for row in rows
    ]
    assert opens == [(helpers.CAMERA, None)]


def test_full_scan_does_not_replace_a_different_prefix(tmp_path, monkeypatch):
    import audition
    from audition.formats.mbdf.view import MbdfView
    from tests.operators.ext_video import extvideo_helpers as helpers

    episode = helpers.make_episode(tmp_path, helpers.flat_frames(8))
    limits = []
    open_video = MbdfView.open_video

    def trace(reader, camera, max_frames=None):
        limits.append(max_frames)
        return open_video(reader, camera, max_frames=max_frames)

    monkeypatch.setattr(MbdfView, "open_video", trace)
    plan = audition.plan_from_ops(
        ["EXT-014", "VID-002"],
        params={
            "EXT-014": {"cameras": [helpers.CAMERA], "max_frames": 3},
            "VID-002": {"cameras": [helpers.CAMERA]},
        },
    )
    report = audition.inspect(str(episode), format="mbdf", plan=plan)
    rows = {row.operator_id: row for row in report.episodes[0].operators}
    assert (
        rows["EXT-014"].observed["cameras"][helpers.CAMERA]["decoded_frames"]
        == 3
    )
    assert (
        rows["VID-002"].observed["cameras"][helpers.CAMERA]["decoded_frames"]
        == 8
    )
    assert limits == [3, None]
