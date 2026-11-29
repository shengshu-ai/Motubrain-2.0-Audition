# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Security boundary tests for path traversal and template DoS defenses."""

import hashlib
import json
import pathlib

import pytest

from audition import dataview
from audition import status
from audition.converters import mbdf_writer
from audition.converters.lerobot import layout as layout_lib
from audition.converters.lerobot import view as lerobot_view
from audition.formats import convert
from audition.formats.mbdf import view as mbdf_view


def _make_v3_layout(
    tmp_path: pathlib.Path,
    info: dict,
    record: dict | None = None,
) -> layout_lib.LayoutV3:
    root = tmp_path / "ds_v3"
    root.mkdir(parents=True, exist_ok=True)
    lay = layout_lib.LayoutV3(root, info)
    lay._records = {0: record or {"episode_index": 0}}
    return lay


def test_camera_name_rejects_traversal_and_absolute_paths() -> None:
    assert layout_lib.camera_name("observation.images.cam_high") == "cam_high"
    for bad in ("/tmp/pwned", "../escape", "a/b", "a\\b", "..", ".", ""):
        with pytest.raises(status.DataDefectError):
            layout_lib.camera_name(bad)


def test_lerobot_view_cameras_rejects_colliding_traversal_key(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "ds_v2"
    root.mkdir()
    info = {
        "codebase_version": "v2.1",
        "features": {
            "a/../../../../tmp/pwned.x": {"dtype": "video"},
            "b.x": {"dtype": "video"},
        },
    }
    lay = layout_lib.LayoutV2(root, info)
    v = lerobot_view.LerobotView(str(root / "ep0.parquet"), "episode_0")
    v._layout = lay
    with pytest.raises(status.DataDefectError):
        v.cameras()


def test_lerobot_view_cameras_allows_safe_dotted_collision(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "ds_v2"
    root.mkdir()
    info = {
        "codebase_version": "v2.1",
        "features": {
            "observation.images.rgb": {"dtype": "video"},
            "extra.images.rgb": {"dtype": "video"},
        },
    }
    lay = layout_lib.LayoutV2(root, info)
    v = lerobot_view.LerobotView(str(root / "ep0.parquet"), "episode_0")
    v._layout = lay
    assert v.cameras() == {
        "observation.images.rgb": "observation.images.rgb",
        "extra.images.rgb": "extra.images.rgb",
    }


def test_mbdf_writer_blocks_escape_on_video_timeline_mapping_json(
    tmp_path: pathlib.Path,
) -> None:
    out = tmp_path / "ep"
    builder = mbdf_writer.MbdfEpisodeBuilder(out, "ep0", source={})
    for bad in ("/tmp/pwned", "../escape", "sub/cam", "..", ""):
        with pytest.raises(status.DataDefectError):
            builder.video_path(bad)
        with pytest.raises(status.DataDefectError):
            builder.add_video(bad)
        with pytest.raises(status.DataDefectError):
            builder.add_timeline(bad, [0, 1], clock_id="test")
        with pytest.raises(status.DataDefectError):
            builder.add_mapping(bad, "state", 10)
    for bad_rel in (
        "../escape.json",
        "/tmp/escape.json",
        "a/../../escape.json",
    ):
        with pytest.raises(status.DataDefectError):
            builder.add_json(bad_rel, {"ok": False})


def test_layout_v2_blocks_data_and_video_path_traversal(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "ds_v2"
    root.mkdir()
    for bad in ("../../secret.parquet", "/etc/passwd"):
        lay = layout_lib.LayoutV2(root, {"data_path": bad})
        with pytest.raises(status.DataDefectError):
            lay.data_path(0)
    for bad in ("../../secret.mp4", "/etc/passwd"):
        lay = layout_lib.LayoutV2(root, {"video_path": bad})
        with pytest.raises(status.DataDefectError):
            lay.video_segment(0, "cam_high")
    lay = layout_lib.LayoutV2(root, {})
    with pytest.raises(status.DataDefectError):
        lay.video_segment(0, "../../../../tmp/pwned")


def test_layout_v3_blocks_data_and_video_path_traversal_and_symlink(
    tmp_path: pathlib.Path,
) -> None:
    for bad in ("../../secret.parquet", "/etc/passwd"):
        lay = _make_v3_layout(tmp_path, {"data_path": bad})
        with pytest.raises(status.DataDefectError):
            lay.data_path(0)
    for bad in ("../../secret.mp4", "/etc/passwd"):
        lay = _make_v3_layout(tmp_path, {"video_path": bad})
        with pytest.raises(status.DataDefectError):
            lay.video_segment(0, "cam_high")

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"secret")
    lay = _make_v3_layout(tmp_path, {})
    link_dir = lay.root / "videos" / "cam_high" / "chunk-000"
    link_dir.mkdir(parents=True, exist_ok=True)
    (link_dir / "file-000.mp4").symlink_to(outside)
    with pytest.raises(status.DataDefectError):
        lay.video_segment(0, "cam_high")


def test_layout_templates_block_format_dos_and_bad_placeholders(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "ds_v2"
    root.mkdir()
    malicious_v2 = (
        "{episode_chunk:9999999999}",
        "{episode_chunk:100d}",
        "{episode_chunk.__class__}",
        "{episode_chunk!r}",
        "{unknown_key}",
        "{unclosed",
    )
    for tmpl in malicious_v2:
        lay = layout_lib.LayoutV2(root, {"data_path": tmpl})
        with pytest.raises(status.DataDefectError):
            lay.data_path(0)

    malicious_v3 = (
        "{chunk_index:9999999999}",
        "{video_key:9999999999}",
        "{chunk_index.__class__}",
        "{file_index!s}",
        "{missing}",
    )
    for tmpl in malicious_v3:
        lay = _make_v3_layout(tmp_path, {"video_path": tmpl})
        with pytest.raises(status.DataDefectError):
            lay.video_segment(0, "cam_high")


def test_mbdf_view_blocks_path_traversal(tmp_path: pathlib.Path) -> None:
    outside_json = tmp_path / "outside.json"
    outside_json.write_text('{"secret": 1}', encoding="utf-8")
    outside_mp4 = tmp_path / "outside.mp4"
    outside_mp4.write_bytes(b"fake")

    ep = tmp_path / "ep"
    ep.mkdir()
    (ep / "meta.json").write_text(
        json.dumps(
            {
                "episode_id": "ep0",
                "quality_context": {
                    "cameras": {
                        "cam_rel": {"video_path": "../outside.mp4"},
                        "cam_abs": {"video_path": str(outside_mp4)},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    view = mbdf_view.MbdfView(ep, "ep0")

    with pytest.raises(dataview.DataAccessError) as exc:
        view.load_json("../outside.json")
    assert exc.value.availability == "unreadable"

    with pytest.raises(dataview.DataAccessError) as exc:
        view.load_json(str(outside_json))
    assert exc.value.availability == "unreadable"

    with pytest.raises(dataview.DataAccessError) as exc:
        view.load_pt("../outside.pt")
    assert exc.value.availability == "unreadable"

    with pytest.raises(dataview.DataAccessError) as exc:
        view.load_timestamps("../meta")
    assert exc.value.availability == "unreadable"

    with pytest.raises(dataview.DataAccessError) as exc:
        view.load_mapping("../meta")
    assert exc.value.availability == "unreadable"

    for cam in ("cam_rel", "cam_abs", "../outside"):
        with pytest.raises(dataview.DataAccessError) as exc:
            view._video_path(cam)
        assert exc.value.availability == "unreadable"


def test_convert_verify_rejects_manifest_path_traversal(
    tmp_path: pathlib.Path,
) -> None:
    outside = tmp_path / "outside.txt"
    payload = b"outside-file"
    outside.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    cache_entry = tmp_path / "cache" / "entry"
    cache_entry.mkdir(parents=True)

    for bad_path in ("../../outside.txt", str(outside)):
        manifest = {
            "files": [
                {
                    "path": bad_path,
                    "size": len(payload),
                    "sha256": digest,
                }
            ]
        }
        assert convert._verify(cache_entry, manifest, "all") is False
