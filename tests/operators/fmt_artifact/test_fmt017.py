# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Tests for FMT-017, PT output key uniqueness and reserved paths."""

import json
import pathlib
from typing import Any

import pytest
import torch

from audition import reporting
from audition import status
from audition.operators.fmt_artifact import fmt017
from audition.tools import testing
from tests.operators.fmt_artifact import fmtartifact_helpers

CODE = "FMT_PT_KEY_COLLISION"


def _run(
    ep: pathlib.Path,
    params: dict[str, Any] | None = None,
    conv: reporting.ConversionReport | None = None,
) -> reporting.OperatorReport:
    ctx = fmtartifact_helpers.make_ctx(ep, params, conv)
    return fmt017.PtKeyUniquenessAudit(ctx.params).evaluate(ctx)


def _edit_meta(ep: pathlib.Path, **entries: Any) -> None:
    path = ep / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(entries)
    path.write_text(json.dumps(meta), encoding="utf-8")


def test_contract() -> None:
    assert fmt017.PtKeyUniquenessAudit.operator_id == "FMT-017"
    assert fmt017.PtKeyUniquenessAudit.stage == "post_convert"
    assert fmt017.PtKeyUniquenessAudit.scope == "episode"
    assert fmt017.PtKeyUniquenessAudit.supported_formats == ("mbdf",)
    testing.assert_valid_operator(fmt017.PtKeyUniquenessAudit)


def test_pass(ep: pathlib.Path) -> None:
    report = _run(ep, conv=fmtartifact_helpers.conversion(ep))
    assert (report.execution_status, report.verdict) == ("completed", "pass")
    assert report.validate() == []
    assert "state.pt" in report.observed["pt_files"]


def test_pass_without_conversion_and_without_camera(
    tmp_path: pathlib.Path,
) -> None:
    ep = testing.make_mbdf_episode(tmp_path / "e", cameras={})
    assert _run(ep).verdict == "pass"


def test_duplicate_declared_signal_key(ep: pathlib.Path) -> None:
    _edit_meta(ep, signals=["endpose_left", "endpose_left", "endpose_right"])
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == CODE
    assert (
        excinfo.value.observed["collisions"][0]["kind"]
        == "duplicate_declared_key"
    )


def test_mask_key_declared_as_signal_collides(ep: pathlib.Path) -> None:
    state = torch.load(ep / "state.pt", weights_only=True)
    state["endpose_left__valid__"] = torch.ones(state["endpose_left"].shape[0])
    torch.save(state, ep / "state.pt")
    _edit_meta(
        ep, signals=["endpose_left", "endpose_left__valid__", "endpose_right"]
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert (
        excinfo.value.observed["collisions"][0]["kind"] == "mask_key_collision"
    )


def test_state_key_uses_camera_name(ep: pathlib.Path) -> None:
    state = torch.load(ep / "state.pt", weights_only=True)
    state["cam_high"] = torch.zeros(3, 2)
    torch.save(state, ep / "state.pt")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == CODE
    kinds = {
        collision["kind"] for collision in excinfo.value.observed["collisions"]
    }
    assert "camera_reserved_key" in kinds


def test_signal_payload_in_reserved_camera_path(ep: pathlib.Path) -> None:
    cameras = torch.load(ep / "camera.pt", weights_only=True)
    # A signal tensor is written into camera.pt.
    cameras["endpose_extra"] = torch.zeros(3, 2)
    torch.save(cameras, ep / "camera.pt")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == CODE
    assert (
        excinfo.value.observed["collisions"][0]["kind"]
        == "reserved_path_misuse"
    )


def test_duplicate_pt_path_in_manifest(ep: pathlib.Path) -> None:
    conv = fmtartifact_helpers.conversion(ep)
    conv.artifacts.append(
        dict(
            next(
                artifact
                for artifact in conv.artifacts
                if artifact["path"] == "state.pt"
            )
        )
    )
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep, conv=conv)
    assert (
        excinfo.value.observed["collisions"][0]["kind"] == "duplicate_pt_path"
    )


def test_corrupted_pt_is_structured(ep: pathlib.Path) -> None:
    (ep / "state.pt").write_bytes(b"not a torch file")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == "CONTAINER_CORRUPTED"


def test_non_dict_pt_is_structured(ep: pathlib.Path) -> None:
    torch.save(torch.zeros(3), ep / "state.pt")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == "CONTAINER_CORRUPTED"


def test_missing_state_and_malformed_meta_do_not_crash(
    ep: pathlib.Path,
) -> None:
    (ep / "state.pt").unlink()
    _edit_meta(ep, signals="oops", cameras=None)
    conv = fmtartifact_helpers.conversion(ep, artifacts=["junk", {"nopath": 1}])
    assert _run(ep, conv=conv).verdict == "pass"


def test_broken_meta_json_is_structured(ep: pathlib.Path) -> None:
    (ep / "meta.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == "CONTAINER_CORRUPTED"


def test_declared_signal_uses_camera_name(ep: pathlib.Path) -> None:
    _edit_meta(ep, signals=["endpose_left", "endpose_right", "cam_high"])
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert {
        "kind": "camera_reserved_key",
        "path": "meta.json",
        "key": "cam_high",
    } in excinfo.value.observed["collisions"]


def test_extra_pt_file_key_uses_camera_name(ep: pathlib.Path) -> None:
    torch.save({"cam_high": torch.zeros(3, 7)}, ep / "action.pt")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    collisions = excinfo.value.observed["collisions"]
    assert collisions == [
        {"kind": "camera_reserved_key", "path": "action.pt", "key": "cam_high"}
    ]
    assert "action.pt" in excinfo.value.observed["pt_files"]


def test_corrupted_camera_pt_is_structured(ep: pathlib.Path) -> None:
    (ep / "camera.pt").write_bytes(b"\x00\x01garbage")
    with pytest.raises(status.DataDefectError) as excinfo:
        _run(ep)
    assert excinfo.value.reason_code == "CONTAINER_CORRUPTED"
    assert excinfo.value.observed["path"] == "camera.pt"
