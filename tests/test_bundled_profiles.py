# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The public suite profiles must bind every operator to a valid variant."""

import json

import pytest

from audition import status
from audition.quality import registry
from audition.quality import runner

_DUAL_ARM_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _lerobot_dataset(root, cameras):
    meta = root / "meta"
    meta.mkdir(parents=True)
    features = {
        f"observation.images.{camera}": {"dtype": "video", "shape": [1, 1, 3]}
        for camera in cameras
    }
    (meta / "info.json").write_text(json.dumps({"features": features}))
    return root


def _mbdf_episode(root, cameras):
    video = root / "raw_video"
    video.mkdir(parents=True)
    (root / "meta.json").write_text("{}")
    for camera in cameras:
        (video / f"{camera}.mp4").write_bytes(b"")
    return root


def test_auto_selects_a_bundled_profile_when_cameras_match(tmp_path):
    cases = (
        (
            "lerobot",
            "dual_arm_lerobot_v3",
            _lerobot_dataset(tmp_path / "lerobot", _DUAL_ARM_CAMERAS),
        ),
        (
            "mbdf",
            "dual_arm_mbdf",
            _mbdf_episode(tmp_path / "episode", _DUAL_ARM_CAMERAS),
        ),
    )
    for source_format, name, source in cases:
        inspection = runner.Runner(
            suite="all",
            profile="auto",
            params={"CAM-001": {"distortion_bounds": {"caller": True}}},
        )
        inspection._apply_bundled_profile(str(source), source_format)
        record = inspection.plan.profile
        assert record["profile_id"] == name
        assert record["source_format"] == source_format
        assert inspection._auto_profile is False
        cam001 = next(
            operator
            for operator in inspection.plan.operators
            if operator.operator_id == "CAM-001"
        )
        assert cam001.params["distortion_bounds"] == {"caller": True}


def test_auto_keeps_inference_for_a_different_camera_layout(tmp_path):
    source = _lerobot_dataset(tmp_path / "lerobot", ("laptop", "phone"))
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(source), "lerobot")
    assert inspection.plan.profile["profile_id"] == "auto"
    assert inspection._auto_profile is True

    nested = tmp_path / "mbdf" / "episode"
    _mbdf_episode(nested, ("front",))
    mbdf = runner.Runner(suite="all", profile="auto")
    mbdf._apply_bundled_profile(str(tmp_path / "mbdf"), "mbdf")
    assert mbdf.plan.profile["profile_id"] == "auto"
    assert mbdf._auto_profile is True


_NATIVE_SIGNALS = (
    "qpos",
    "endpose_left",
    "endpose_right",
    "qpos_left",
    "qpos_right",
    "qpos_torso",
    "gripper_left",
    "gripper_right",
)


def _write_mbdf_meta(episode, *, cameras, signals=None):
    meta = {"cameras": list(cameras)}
    if signals is not None:
        meta["signals"] = list(signals)
    (episode / "meta.json").write_text(json.dumps(meta))


def test_converted_mbdf_keeps_inference_when_signals_are_not_native(tmp_path):
    episode = _mbdf_episode(tmp_path / "episode", _DUAL_ARM_CAMERAS)
    _write_mbdf_meta(
        episode,
        cameras=_DUAL_ARM_CAMERAS,
        signals=["observation.state", "observation.eef", "action"],
    )
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "auto"
    assert inspection._auto_profile is True

    mixed = _mbdf_episode(tmp_path / "mixed", _DUAL_ARM_CAMERAS)
    _write_mbdf_meta(
        mixed,
        cameras=_DUAL_ARM_CAMERAS,
        signals=["qpos", "observation.state", "gripper_right"],
    )
    mixed_run = runner.Runner(suite="all", profile="auto")
    mixed_run._apply_bundled_profile(str(mixed), "mbdf")
    assert mixed_run.plan.profile["profile_id"] == "auto"
    assert mixed_run._auto_profile is True


def test_recorded_action_still_selects_the_mbdf_profile(tmp_path):
    episode = _mbdf_episode(tmp_path / "episode", _DUAL_ARM_CAMERAS)
    _write_mbdf_meta(
        episode,
        cameras=_DUAL_ARM_CAMERAS,
        signals=[*_NATIVE_SIGNALS, "action"],
    )
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "dual_arm_mbdf"
    assert inspection._auto_profile is False


def test_unreadable_camera_pt_keeps_inference(tmp_path, monkeypatch):
    from audition.quality import profile

    episode = tmp_path / "episode"
    episode.mkdir()
    (episode / "meta.json").write_text(
        json.dumps({"signals": list(_NATIVE_SIGNALS)})
    )
    camera = episode / "camera.pt"
    camera.write_bytes(b"")
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "auto"

    camera.write_bytes(b"\x80\x02not-a-complete-pickle")

    def raise_eof(*_args, **_kwargs):
        raise EOFError("truncated camera.pt")

    monkeypatch.setattr(profile.deps.torch, "load", raise_eof)
    again = runner.Runner(suite="all", profile="auto")
    again._apply_bundled_profile(str(episode), "mbdf")
    assert again.plan.profile["profile_id"] == "auto"

    def raise_missing(*_args, **_kwargs):
        raise status.DependencyMissingError("torch is required")

    monkeypatch.setattr(profile.deps.torch, "load", raise_missing)
    without_torch = runner.Runner(suite="all", profile="auto")
    without_torch._apply_bundled_profile(str(episode), "mbdf")
    assert without_torch.plan.profile["profile_id"] == "auto"


def test_unreadable_directory_keeps_inference(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        for source_format in ("lerobot", "mbdf"):
            inspection = runner.Runner(suite="all", profile="auto")
            inspection._apply_bundled_profile(str(locked), source_format)
            assert inspection.plan.profile["profile_id"] == "auto"
            assert inspection._auto_profile is True
    finally:
        locked.chmod(0o700)


def test_native_signal_list_selects_the_mbdf_profile(tmp_path):
    episode = _mbdf_episode(tmp_path / "episode", _DUAL_ARM_CAMERAS)
    _write_mbdf_meta(
        episode, cameras=_DUAL_ARM_CAMERAS, signals=_NATIVE_SIGNALS
    )
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "dual_arm_mbdf"
    assert inspection._auto_profile is False


def test_incomplete_native_signals_still_select_the_mbdf_profile(tmp_path):
    from audition.formats.mbdf.view import MbdfView
    from audition.operators.flt_assets.check import AssetIntegrityCheck
    from audition.protocols import EpisodeRecord
    from audition.protocols import EvaluationContext
    from audition.tools import testing

    present = {name: {} for name in _NATIVE_SIGNALS if name != "gripper_right"}
    episode = testing.make_mbdf_episode(
        tmp_path / "episode",
        n_frames=4,
        signals=present,
        cameras={name: {} for name in _DUAL_ARM_CAMERAS},
    )
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "dual_arm_mbdf"
    assert inspection._auto_profile is False
    params = next(
        operator.params
        for operator in inspection.plan.operators
        if operator.operator_id == "FLT-001"
    )
    context = EvaluationContext(
        params=params,
        view=MbdfView(str(episode), "episode"),
        episode=EpisodeRecord(
            input_id="episode",
            episode_id="episode",
            uri=str(episode),
            format="mbdf",
            input_digest="d",
        ),
    )
    with pytest.raises(status.DataDefectError) as caught:
        AssetIntegrityCheck(params).evaluate(context)
    assert caught.value.reason_code == status.MISSING_REQUIRED_ASSET
    assert caught.value.observed["missing_signals"] == ["gripper_right"]


def test_cameras_only_in_camera_pt_select_the_mbdf_profile(tmp_path):
    from audition.tools import testing

    episode = testing.make_mbdf_episode(
        tmp_path / "episode",
        n_frames=2,
        signals={name: {} for name in _NATIVE_SIGNALS},
        cameras={name: {} for name in _DUAL_ARM_CAMERAS},
    )
    meta_path = episode / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("cameras")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(episode), "mbdf")
    assert inspection.plan.profile["profile_id"] == "dual_arm_mbdf"
    assert inspection._auto_profile is False


def test_profile_match_rejects_a_profile_without_cameras(tmp_path):
    from audition.quality import profile

    source = _lerobot_dataset(tmp_path / "lerobot", _DUAL_ARM_CAMERAS)
    assert (
        profile.dataset_matches_profile(str(source), "lerobot", {"params": {}})
        is False
    )


def test_profile_match_reads_camera_dict_and_parent_dataset(tmp_path):
    from audition.quality import profile

    episode = tmp_path / "episode"
    episode.mkdir()
    (episode / "meta.json").write_text(
        json.dumps(
            {
                "cameras": {name: {} for name in _DUAL_ARM_CAMERAS},
                "signals": list(_NATIVE_SIGNALS),
            }
        )
    )
    (episode / "broken.json").write_text("{")
    assert profile._read_json(episode / "broken.json") is None
    assert profile.dataset_matches_profile(
        str(episode),
        "mbdf",
        {
            "params": {"CAM-001": {"cameras": list(_DUAL_ARM_CAMERAS)}},
            "native_mbdf": {"state_reference": "qpos"},
        },
    )

    root = _lerobot_dataset(tmp_path / "lerobot", ("head_rgb",))
    parquet = root / "data" / "episode.parquet"
    parquet.parent.mkdir()
    parquet.write_bytes(b"")
    assert profile._lerobot_roots(parquet) == [root]


def test_auto_keeps_inference_without_a_single_bundled_profile(tmp_path):
    inspection = runner.Runner(suite="all", profile="auto")
    inspection._apply_bundled_profile(str(tmp_path), "mcap")
    assert inspection.plan.profile["profile_id"] == "auto"
    assert inspection._auto_profile is True

    plain = runner.Runner(suite="all")
    plain._apply_bundled_profile(str(tmp_path), "lerobot")
    assert plain.plan.profile in (None, {})
    assert plain._auto_profile is False


@pytest.mark.parametrize(
    ("name", "source_format"),
    [("dual_arm_mbdf", "mbdf"), ("dual_arm_lerobot_v3", "lerobot")],
)
def test_bundled_profile_resolves_every_operator(name, source_format):
    inspection = runner.Runner(suite="all", profile=name)
    record = inspection.plan.profile
    assert record["profile_id"] == name
    assert record["source_format"] == source_format
    bundle = registry.discover_suites()["all"]
    instances = inspection._resolve_instances(
        registry.discover_operators(), input_format=source_format
    )
    assert [i.planned.operator_id for i in instances] == [
        p.operator_id for p in bundle.plan.operators
    ]
    assert all(i.operator is not None for i in instances)
    selected = {i.planned.operator_id: i for i in instances}
    assert {"EXT-001", "FMT-028"}.isdisjoint(selected)
    assert len(selected) == 60
    for key in ("EXT-014", "EXT-019", "VID-002"):
        assert selected[key].planned.params["cameras"] == [
            "cam_high",
            "cam_left_wrist",
            "cam_right_wrist",
        ]
    assert set(selected["FMT-012"].planned.params["tolerance_ms"]) == {
        "video_cam_high",
        "video_cam_left_wrist",
        "video_cam_right_wrist",
    }
    for key in ("FMT-001", "FMT-006", "FMT-008", "EXT-050"):
        assert selected[key].info.variant_id == source_format
    if source_format == "mbdf":
        assert record["native_mbdf"]["video_pts"] is True
        assert (
            selected["FMT-008"].planned.params["reference_signal"]
            in (selected["FMT-006"].planned.params["signals"])
        )


@pytest.mark.parametrize(
    ("op", "key"),
    [
        ("EXT-020", "task_key"),
        ("EXT-020", "subtask_key"),
        ("FMT-005", "segments_key"),
    ],
)
def test_profile_annotation_keys_require_strings(op, key):
    inspection = runner.Runner(
        suite="all", profile="dual_arm_mbdf", params={op: {key: 5}}
    )
    with pytest.raises(status.PlanResolutionError, match=key):
        inspection._resolve_instances(
            registry.discover_operators(), input_format="mbdf"
        )


@pytest.mark.parametrize(
    "document",
    [
        "{bad",
        "[]",
        "params: []",
        "remove: [FMT-005]",
        "params: {UNKNOWN: {}}",
        "unknown_field: 42",
        "3: value",
        "bindings: {cameras: []}",
        "bindings: {signals: 42}",
        "data_kind: invalid",
        "conversion: {converter_id: example}",
        "sampling: {default: {strategy: random_unsupported}}",
    ],
)
def test_invalid_local_profile_fails_during_resolution(tmp_path, document):
    path = tmp_path / "override.yaml"
    path.write_text(document)
    with pytest.raises(status.PlanResolutionError):
        runner.Runner(suite="all", profile=str(path))


def test_profile_rejects_invalid_encoding(tmp_path):
    path = tmp_path / "unreadable.yaml"
    path.write_bytes(b"\xff")
    with pytest.raises(
        status.PlanResolutionError, match="failed to read profile"
    ):
        runner.Runner(suite="all", profile=str(path))


def test_profile_none_string_is_allowed_with_ops(tmp_path):
    import audition
    from audition.tools import testing

    source = testing.make_mbdf_episode(tmp_path / "episode", n_frames=4)
    report = audition.inspect(
        str(source), mode="filter", ops=["FMT-010"], profile="none"
    )
    assert report.episodes[0].operators[0].operator_id == "FMT-010"


@pytest.mark.parametrize("ops", [[], ["FMT-005"]])
def test_plan_and_ops_are_exclusive_at_both_public_entry_points(tmp_path, ops):
    import audition

    plan = audition.plan_from_ops(["FMT-006"])
    with pytest.raises(status.PlanResolutionError, match="mutually exclusive"):
        runner.Runner(plan=plan, ops=ops)
    with pytest.raises(status.PlanResolutionError, match="mutually exclusive"):
        audition.inspect(str(tmp_path), plan=plan, ops=ops)


@pytest.mark.parametrize(
    ("operator_id", "params", "message"),
    [
        (
            "FMT-012",
            {"master_stream": "state", "tolerance_ms": {"state": 1}},
            "tolerance_ms",
        ),
        (
            "FMT-012",
            {"master_stream": "state", "tolerance_ms": {"video": -1}},
            "tolerance_ms",
        ),
        (
            "FMT-012",
            {
                "master_stream": "state",
                "tolerance_ms": {"video": 1},
                "interpolate_streams": ["other"],
            },
            "interpolate_streams",
        ),
        (
            "EXT-019",
            {"cameras": ["cam"], "key_intervals": [[4, 2]]},
            "key_intervals",
        ),
    ],
)
def test_invalid_cross_field_settings_fail_before_reading_episodes(
    tmp_path, operator_id, params, message
):
    import audition

    with pytest.raises(status.PlanResolutionError, match=message):
        audition.inspect(
            str(tmp_path),
            format="mbdf",
            ops=[operator_id],
            params={operator_id: params},
        )
