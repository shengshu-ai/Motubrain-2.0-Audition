# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Optional evidence that cannot be read is skipped, and the skip is logged.

Operators treat a manifest, a mapping, a video timeline or the container
metadata as hints. A view that fails to provide one must not fail the check,
but a bug in a plugin view would then go unnoticed without a log record.
"""

import logging

import pytest

from audition.operators.ext_video import common as video_common
from audition.operators.fmt_camera import fmt019


class _FailingView:
    """View whose optional loaders raise an unexpected error."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError(f"{name} bug")

        return fail


@pytest.mark.parametrize(
    ("call", "expected", "logger"),
    [
        (
            lambda view: video_common.video_timestamps(view, "head"),
            None,
            "audition.operators.ext_video.common",
        ),
        (
            lambda view: video_common.video_info(view, "head"),
            {},
            "audition.operators.ext_video.common",
        ),
        (
            fmt019._load_manifest,
            {},
            "audition.operators.fmt_camera.fmt019",
        ),
        (
            lambda view: fmt019._load_mapping(view, "m"),
            None,
            "audition.operators.fmt_camera.fmt019",
        ),
    ],
    ids=["video_timestamps", "video_info", "manifest", "mapping"],
)
def test_unreadable_optional_evidence_is_logged(call, expected, logger, caplog):
    with caplog.at_level(logging.DEBUG, logger=logger):
        assert call(_FailingView()) == expected
    [record] = [r for r in caplog.records if r.name == logger]
    assert record.levelno == logging.DEBUG
    assert isinstance(record.exc_info[1], RuntimeError)
