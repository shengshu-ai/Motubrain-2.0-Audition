# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Test helpers for the `ext_camera` operators.

The module has a name of its own, rather than living in a conftest, so that
it cannot clash with the helpers of other test packages.
"""

import json
import pathlib
from typing import Any

import numpy as np
import torch

from audition import protocols
from audition import reporting
from audition.formats.mbdf import view as view_lib
from audition.tools import testing

DEFAULT_INTRINSIC = [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]


def build_episode(
    tmp_path: pathlib.Path,
    *,
    cameras: dict[str, dict[str, Any]],
    videos: dict[str, tuple[int, int, int]] | None = None,
) -> view_lib.MbdfView:
    """Builds a minimal episode and returns its view.

    Args:
        tmp_path: Directory the episode is created in.
        cameras: Camera spec by name. Each spec may hold ``K`` (intrinsic
            matrix), ``calibration`` (entry of the quality manifest) and
            ``context`` (entry of ``quality_context.cameras``).
        videos: ``(width, height, n_frames)`` of the video to write, by
            camera name.

    Returns:
        A view of the episode.
    """
    ep = testing.make_mbdf_episode(
        tmp_path / "ep", n_frames=10, cameras={name: {} for name in cameras}
    )
    payloads, calibrations, contexts = {}, {}, {}
    for name, spec in cameras.items():
        payloads[name] = {
            "intrinsic": torch.as_tensor(
                spec.get("K", DEFAULT_INTRINSIC), dtype=torch.float64
            )
        }
        calibrations[name] = spec.get(
            "calibration", {"intrinsic_model": "pinhole"}
        )
        contexts[name] = dict(spec.get("context") or {})
    torch.save(payloads, ep / "camera.pt")
    (ep / "quality_manifest.json").write_text(
        json.dumps({"camera_calibration": calibrations})
    )
    for name, (width, height, n_frames) in (videos or {}).items():
        testing.write_test_video(
            ep / f"{name}.mp4",
            np.zeros((n_frames, height, width, 3), dtype=np.uint8),
            fps=10,
        )
    meta = json.loads((ep / "meta.json").read_text())
    meta["quality_context"] = {"cameras": contexts}
    (ep / "meta.json").write_text(json.dumps(meta))
    return view_lib.MbdfView(str(ep), "ep-000")


def ctx_for(
    view: view_lib.MbdfView, params: dict[str, Any]
) -> protocols.EvaluationContext:
    """Returns an evaluation context for `view` with the given parameters."""
    record = protocols.EpisodeRecord(
        input_id="i",
        episode_id="ep-000",
        uri=view.uri,
        format="mbdf",
        input_digest="d",
    )
    return protocols.EvaluationContext(params=params, view=view, episode=record)


def run(
    op_cls: type[protocols.Operator],
    view: view_lib.MbdfView,
    params: dict[str, Any],
) -> reporting.OperatorReport:
    """Runs an operator and asserts that its report is well formed.

    A report that passes `OperatorReport.validate` is not replaced by the
    framework with an invalid-report error.
    """
    report = op_cls(params).evaluate(ctx_for(view, params))
    errors = report.validate()
    assert errors == [], f"invalid report: {errors}"
    return report


def codes(report: reporting.OperatorReport) -> list[str]:
    """Returns the reason codes of all failure descriptions of a report."""
    return [failure.reason_code for failure in report.failures]
