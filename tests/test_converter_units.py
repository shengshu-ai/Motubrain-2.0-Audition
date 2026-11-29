# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

# tests/test_converter_units.py
"""Tests for the unit declarations in converter signal_specs.

A unit is written only with a source; otherwise it is null with a note.
"""

import pytest

UNDECLARED = "unit undeclared (not provided by source)"


def _assert_null_units_explained(specs: dict):
    for name, spec in specs.items():
        assert "unit" in spec, name
        if spec["unit"] is None:
            assert UNDECLARED in (spec.get("note") or ""), name
        else:
            assert spec.get("unit_source"), (
                name
            )  # a declared unit needs a source


def _meta_and_qm(view):
    meta = view.meta
    qm = view.load_json("quality_manifest.json")
    assert meta["signal_specs"] == qm["signal_specs"]  # both declarations agree
    return meta["signal_specs"]


@pytest.mark.parametrize("unit", [None, "rad"])
def test_lerobot_units_from_features(tmp_path, unit):
    import json

    from audition.converters.lerobot.converter import LerobotConverter
    from audition.converters.lerobot.lerobot_fixtures import episode_parquet
    from audition.converters.lerobot.lerobot_fixtures import (
        make_lerobot_dataset,
    )
    from audition.formats.inputs import EpisodeInput

    root = make_lerobot_dataset(tmp_path / "ds", n_frames=6)
    if unit:
        info_p = root / "meta" / "info.json"
        info = json.loads(info_p.read_text())
        info["features"]["observation.state"]["unit"] = unit
        info_p.write_text(json.dumps(info))
    p = episode_parquet(root, 0)
    conv = LerobotConverter()
    rep = conv.convert(
        EpisodeInput(
            input_id=p.stem,
            episode_id=p.stem,
            uri=p.as_posix(),
            format="lerobot",
        ),
        tmp_path / "out",
        conv.resolve_params({"no_video": True}),
    )
    assert rep.execution_status == "completed", rep.error
    specs = json.loads((tmp_path / "out" / "meta.json").read_text())[
        "signal_specs"
    ]
    _assert_null_units_explained(specs)
    assert specs["observation.state"]["unit"] == unit
    assert specs["action"]["unit"] is None
