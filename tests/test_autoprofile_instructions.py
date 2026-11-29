# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The inventory treats an absent or corrupt instructions.json as absent.

Any other failure while reading it is a bug and must surface.
"""

import pytest

from audition.formats.mbdf import view as mbdf_view
from audition.quality import autoprofile
from audition.tools.testing import make_mbdf_episode


def _episode(tmp_path):
    return make_mbdf_episode(tmp_path / "ep")


def _view(episode):
    return mbdf_view.MbdfView(str(episode), "ep")


def test_missing_instructions(tmp_path):
    episode = _episode(tmp_path)
    assert not (episode / "instructions.json").exists()
    assert autoprofile.inspect_episode(_view(episode)).has_instructions is False


def test_corrupt_instructions(tmp_path):
    episode = _episode(tmp_path)
    (episode / "instructions.json").write_text("{not json", "utf-8")
    assert autoprofile.inspect_episode(_view(episode)).has_instructions is False


def test_code_error_propagates(tmp_path, monkeypatch):
    view = _view(_episode(tmp_path))

    def broken(self, name):
        raise TypeError("load_json bug")

    monkeypatch.setattr(mbdf_view.MbdfView, "load_json", broken)
    with pytest.raises(TypeError, match="load_json bug"):
        autoprofile.inspect_episode(view)
