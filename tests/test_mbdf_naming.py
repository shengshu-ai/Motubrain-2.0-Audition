# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Public naming of Motubrain Data Format."""

import json

from audition.tools import testing


def _make_episode(root):
    episode = testing.make_mbdf_episode(root / "episode", n_frames=4)
    folder = episode / "timestamps"
    folder.mkdir()
    (folder / "state.json").write_text(
        json.dumps({"timeline_id": "state", "timestamp_ns": [0, 1, 2, 3]})
    )
    return episode


def test_mbdf_is_the_canonical_format_in_cli_and_reports(tmp_path, capsys):
    from audition import cli

    source = _make_episode(tmp_path)
    result = tmp_path / "report.json"
    exit_code = cli.main(
        [
            "inspect",
            str(source),
            "--format",
            "mbdf",
            "--mode",
            "filter",
            "--ops",
            "FMT-010",
            "--report",
            str(result),
            "--quiet",
        ]
    )
    assert exit_code == 0, capsys.readouterr().err
    episode = json.loads(result.read_text())["episodes"][0]
    assert episode["input_format"] == "mbdf"
    assert "mbdf_uri" in episode
