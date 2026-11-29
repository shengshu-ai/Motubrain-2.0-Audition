# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Contract and behaviour tests for EXT-030 (finiteness scan).

Every episode is built under ``tmp_path``.
"""

import json
import math
import pathlib
from typing import Any

import pytest
import torch

from audition import dataview
from audition import protocols
from audition import reporting
from audition import status
from audition.formats.mbdf import view as mbdf_view
from audition.operators.ext_numeric import check
from audition.quality import mask_sidecar
from audition.tools import testing
from tests.fixtures import sidecar_context

T = 10


def _episode(
    tmp_path: pathlib.Path,
    state: dict[str, Any] | None = None,
    n_frames: int = T,
) -> pathlib.Path:
    episode_dir = testing.make_mbdf_episode(
        tmp_path / "ep",
        n_frames=n_frames,
        signals={"endpose_left": {}, "endpose_right": {}},
    )
    if state is not None:
        torch.save(state, episode_dir / "state.pt")
        meta_path = episode_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["signals"] = sorted(state)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return episode_dir


def _context(
    episode_dir: pathlib.Path, params: dict[str, Any]
) -> protocols.EvaluationContext:
    return protocols.EvaluationContext(
        params=params,
        view=mbdf_view.MbdfView(str(episode_dir), "ep"),
        episode=protocols.EpisodeRecord(
            input_id="i",
            episode_id="ep",
            uri=str(episode_dir),
            format="mbdf",
            input_digest="d",
        ),
    )


def _run(episode_dir: pathlib.Path, **params: Any) -> reporting.OperatorReport:
    ctx = _context(episode_dir, params)
    report = check.FullSignalFinitenessCheck(params).evaluate(ctx)
    assert report.validate() == [], report.validate()
    return report


def _frames(report: reporting.OperatorReport) -> set[int]:
    (mask,) = report.masks
    frames = set()
    for start, end in mask.rle:
        frames.update(range(start, end + 1))
    return frames


def _episode_report(
    report: reporting.OperatorReport, tmp_path: pathlib.Path
) -> reporting.EpisodeReport:
    return reporting.EpisodeReport(
        input_id="ep",
        episode_id="ep",
        uri=str(tmp_path),
        input_format="mbdf",
        input_digest="d",
        conversion=None,
        operators=[report],
        summary={"overall_status": "fail"},
    )


def _target_action(report: reporting.OperatorReport) -> None:
    report.affected_targets = ["action"]
    for mask in report.masks:
        mask.affected_targets = ["action"]


class TestContract:
    def test_metadata_and_valid_operator(self) -> None:
        operator_class = check.FullSignalFinitenessCheck
        assert operator_class.operator_id == "EXT-030"
        assert operator_class.stage == "post_convert"
        assert operator_class.scope == "episode"
        assert operator_class.supported_formats == ("*",)
        testing.assert_valid_operator(operator_class)
        testing.assert_valid_operator(
            operator_class,
            {
                "signals": ["a"],
                "exclude_signals": ["b"],
                "max_nan_inf_ratio": 0.1,
            },
        )

    def test_defaults(self) -> None:
        properties = check.FullSignalFinitenessCheck.params_spec()["properties"]
        assert properties["max_nan_inf_ratio"]["default"] == 0.0
        assert properties["exclude_signals"]["default"] == []
        assert properties["signals"]["default"] is None

    def test_requirements_declare_signals(self) -> None:
        # Declaring the signal dependency lets the framework skip this
        # operator when only the state container is missing.
        assert check.FullSignalFinitenessCheck({}).requirements().objects
        requirements = check.FullSignalFinitenessCheck(
            {"signals": ["a", "b"]}
        ).requirements()
        assert requirements.objects[0].kind == "signal"


class TestPass:
    def test_all_finite_pass(self, tmp_path: pathlib.Path) -> None:
        state = {
            "a": torch.randn(T, 3),
            "b": torch.randn(T, 7, dtype=torch.float64),
        }
        report = _run(_episode(tmp_path, state))
        assert (report.execution_status, report.verdict) == (
            "completed",
            "pass",
        )
        (mask,) = report.masks
        assert (mask.domain, mask.usage, mask.participates_in_gate) == (
            "state_frame",
            "defect",
            True,
        )
        assert mask.length == T and mask.rle == []
        assert (
            report.observed["nan_count"] == 0
            and report.observed["checked_elements"] == T * 10
        )

    def test_all_zero_pass(self, tmp_path: pathlib.Path) -> None:
        state = {"z": torch.zeros(T, 4), "nz": -torch.zeros(T, 2)}
        report = _run(_episode(tmp_path, state))
        assert report.verdict == "pass"
        assert _frames(report) == set()

    def test_default_make_mbdf_episode_pass(
        self, tmp_path: pathlib.Path
    ) -> None:
        report = _run(testing.make_mbdf_episode(tmp_path / "ep"))
        assert report.verdict == "pass"

    def test_integer_and_bool_tensors_not_misjudged(
        self, tmp_path: pathlib.Path
    ) -> None:
        state = {
            "i": torch.zeros(T, dtype=torch.int64),
            "b": torch.ones(T, dtype=torch.bool),
            "f": torch.zeros(T, 2),
        }
        assert _run(_episode(tmp_path, state)).verdict == "pass"


class TestFail:
    def test_nan_fail(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 3)
        values[2, 1] = float("nan")
        values[5, 0] = float("nan")
        report = _run(_episode(tmp_path, {"a": values}))
        assert (report.verdict, report.reason_code) == (
            "fail",
            check.NUMERICAL_VALUE_NAN_DETECTED,
        )
        assert report.observed["nan_count"] == 2
        assert _frames(report) == {2, 5}
        assert (
            report.failures
            and report.failures[0].reason_code
            == check.NUMERICAL_VALUE_NAN_DETECTED
        )

    def test_pos_inf_fail(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 3)
        values[4, 2] = math.inf
        report = _run(_episode(tmp_path, {"a": values}))
        assert (report.verdict, report.reason_code) == (
            "fail",
            check.NUMERICAL_VALUE_INF_DETECTED,
        )
        assert (
            report.observed["pos_inf_count"],
            report.observed["neg_inf_count"],
        ) == (1, 0)
        assert _frames(report) == {4}

    def test_neg_inf_fail(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 3, dtype=torch.float64)
        values[7, 0] = -math.inf
        report = _run(_episode(tmp_path, {"a": values}))
        assert (report.verdict, report.reason_code) == (
            "fail",
            check.NUMERICAL_VALUE_INF_DETECTED,
        )
        assert (
            report.observed["pos_inf_count"],
            report.observed["neg_inf_count"],
        ) == (0, 1)

    def test_nan_takes_precedence_over_inf(
        self, tmp_path: pathlib.Path
    ) -> None:
        values = torch.zeros(T, 2)
        values[0, 0] = math.inf
        values[1, 0] = float("nan")
        report = _run(_episode(tmp_path, {"a": values}))
        assert report.reason_code == check.NUMERICAL_VALUE_NAN_DETECTED
        assert {failure.reason_code for failure in report.failures} == {
            check.NUMERICAL_VALUE_NAN_DETECTED,
            check.NUMERICAL_VALUE_INF_DETECTED,
        }

    def test_nested_dict_and_list_nan_detected(
        self, tmp_path: pathlib.Path
    ) -> None:
        inner = torch.zeros(T, 2)
        inner[3, 1] = float("nan")
        deep = torch.zeros(T)
        deep[8] = -math.inf
        state = {
            "ok": torch.zeros(T, 2),
            "robot": {"arm": {"joint": inner}, "hands": [torch.zeros(T), deep]},
        }
        report = _run(_episode(tmp_path, state))
        assert report.verdict == "fail"
        assert _frames(report) == {3, 8}
        per_signal = {
            record["path"]: record for record in report.details["per_signal"]
        }
        assert per_signal["robot/arm/joint"]["nan_count"] == 1
        assert per_signal["robot/hands/1"]["neg_inf_count"] == 1

    def test_non_frame_aligned_tensor_still_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        state = {
            "a": torch.zeros(T, 2),
            "calib": torch.tensor([1.0, float("nan")]),
        }
        report = _run(_episode(tmp_path, state))
        assert report.verdict == "fail"
        assert _frames(report) == set()
        assert "calib" in report.details["unaligned_signals"]

    def test_mixed_aligned_and_unaligned_defects_cannot_be_masked(
        self, tmp_path: pathlib.Path
    ) -> None:
        values = torch.zeros(T, 2)
        values[5, 0] = float("nan")
        report = _run(
            _episode(
                tmp_path,
                {"a": values, "bias": torch.tensor([float("nan"), 0.0])},
            )
        )
        _target_action(report)
        episode_report = _episode_report(report, tmp_path)
        sidecars = mask_sidecar.export_episode_sidecars(
            episode_report, tmp_path / "sidecars", target="action"
        )
        decision = json.loads(sidecars["filter"].read_text())["decision"]
        assert decision == "reject"
        assert sidecars["quality_mask"] is None

    def test_aligned_nan_inf_remain_maskable_after_report_roundtrip(
        self, tmp_path: pathlib.Path
    ) -> None:
        values = torch.zeros(T, 2)
        values[2, 0] = float("nan")
        values[7, 1] = math.inf
        report = _run(_episode(tmp_path, {"a": values}))
        _target_action(report)
        episode_report = _episode_report(report, tmp_path)
        restored = reporting.EpisodeReport.from_json_dict(
            json.loads(json.dumps(episode_report.to_json_dict()))
        )
        sidecars = mask_sidecar.export_episode_sidecars(
            restored,
            tmp_path / "sidecars",
            target="action",
            run_report=sidecar_context.verified_run(restored),
        )
        decision = json.loads(sidecars["filter"].read_text())["decision"]
        assert decision == "mask"
        tensors = torch.load(sidecars["quality_mask"], weights_only=True)[
            "masks"
        ]
        assert len(tensors) == 1
        assert torch.nonzero(
            next(iter(tensors.values()))
        ).flatten().tolist() == [2, 7]


class TestMask:
    def test_nan_where_mask_false_ignored(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 3)
        values[2] = float("nan")
        mask = torch.ones(T, dtype=torch.bool)
        mask[2] = False
        report = _run(_episode(tmp_path, {"a": values, "a_mask": mask}))
        assert report.verdict == "pass"
        assert report.observed["checked_elements"] == (T - 1) * 3

    def test_valid_suffix_convention_uint8(
        self, tmp_path: pathlib.Path
    ) -> None:
        values = torch.zeros(T, 3)
        values[2] = float("nan")
        values[6, 0] = math.inf
        valid = torch.ones(T, dtype=torch.uint8)
        valid[2] = 0
        report = _run(_episode(tmp_path, {"a": values, "a__valid__": valid}))
        assert (report.verdict, report.reason_code) == (
            "fail",
            check.NUMERICAL_VALUE_INF_DETECTED,
        )
        assert _frames(report) == {6}

    def test_elementwise_mask(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 2)
        values[1, 0] = float("nan")
        values[1, 1] = float("nan")
        mask = torch.ones(T, 2, dtype=torch.bool)
        mask[1, 0] = False
        report = _run(_episode(tmp_path, {"a": values, "a_mask": mask}))
        assert report.verdict == "fail" and report.observed["nan_count"] == 1

    def test_nested_mask_pairing(self, tmp_path: pathlib.Path) -> None:
        joint = torch.zeros(T)
        joint[4] = float("nan")
        mask = torch.ones(T, dtype=torch.bool)
        mask[4] = False
        report = _run(
            _episode(tmp_path, {"arm": {"joint": joint, "joint_mask": mask}})
        )
        assert report.verdict == "pass"

    def test_mask_shape_mismatch_falls_back_to_full_scan(
        self, tmp_path: pathlib.Path
    ) -> None:
        values = torch.zeros(T, 3)
        values[2] = float("nan")
        mask = torch.zeros(T + 1, dtype=torch.bool)
        report = _run(_episode(tmp_path, {"a": values, "a_mask": mask}))
        assert report.verdict == "fail"
        assert report.details["mask_warnings"]

    def test_float_named_mask_is_scanned_as_signal(
        self, tmp_path: pathlib.Path
    ) -> None:
        # A floating-point tensor named *_mask is not a mask. It is scanned
        # as an ordinary signal so that nothing is skipped.
        values = torch.zeros(T, 2)
        values[0, 0] = float("nan")
        float_mask = torch.ones(T)
        report = _run(_episode(tmp_path, {"a": values, "a_mask": float_mask}))
        assert report.verdict == "fail"


class TestParams:
    def test_ratio_threshold(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 10)
        values[0, 0] = float("nan")  # 1 / 100 = 0.01
        episode_dir = _episode(tmp_path, {"a": values})
        report = _run(episode_dir, max_nan_inf_ratio=0.02)
        assert report.verdict == "pass"
        # Below the limit, the defect frames are still written to the mask.
        assert _frames(report) == {0}
        assert report.observed["nan_inf_ratio"] == pytest.approx(0.01)
        report = _run(episode_dir, max_nan_inf_ratio=0.005)
        assert report.verdict == "fail"

    def test_exclude_signals(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 2)
        values[0, 0] = float("nan")
        nested = torch.zeros(T)
        nested[1] = math.inf
        episode_dir = _episode(
            tmp_path, {"a": values, "b": torch.zeros(T), "grp": {"x": nested}}
        )
        assert _run(episode_dir, exclude_signals=["a"]).verdict == "fail"
        report = _run(episode_dir, exclude_signals=["a", "grp/x"])
        assert report.verdict == "pass"
        report = _run(episode_dir, exclude_signals=["a", "grp"])
        assert report.verdict == "pass"

    def test_signals_selection(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 2)
        values[0, 0] = float("nan")
        episode_dir = _episode(tmp_path, {"a": values, "b": torch.zeros(T)})
        assert _run(episode_dir, signals=["b"]).verdict == "pass"
        assert _run(episode_dir, signals=["a"]).verdict == "fail"

    def test_selected_signal_missing_is_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = _episode(tmp_path, {"a": torch.zeros(T)})
        ctx = _context(episode_dir, {"signals": ["nope"]})
        with pytest.raises(status.DataDefectError):
            check.FullSignalFinitenessCheck(ctx.params).evaluate(ctx)


class TestRobustness:
    def test_corrupt_state_pt_is_structured_defect(
        self, tmp_path: pathlib.Path
    ) -> None:
        episode_dir = _episode(tmp_path)
        (episode_dir / "state.pt").write_bytes(b"not a torch file")
        ctx = _context(episode_dir, {})
        with pytest.raises(dataview.DataAccessError):
            check.FullSignalFinitenessCheck({}).evaluate(ctx)

    def test_complex_tensor_scanned(self, tmp_path: pathlib.Path) -> None:
        values = torch.zeros(T, 2, dtype=torch.complex64)
        values[3, 0] = complex(0.0, float("nan"))
        report = _run(_episode(tmp_path, {"c": values}))
        assert report.verdict == "fail" and _frames(report) == {3}
