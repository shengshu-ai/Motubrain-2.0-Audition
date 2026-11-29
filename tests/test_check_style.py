# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The public style checker keeps organization-specific names out of source."""

import importlib.util
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CHECKER = _ROOT / "tools" / "check_style.py"
# Sanitized examples; the public checker must stay free of organization names.
_PRIVATE_EXAMPLES = (
    "internal.example",
    "artifacts.example",
    "/mnt/private",
    "chat.example",
    "s3://private-bucket",
)


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_style", _CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_checker_omits_organization_names():
    source = _CHECKER.read_text(encoding="utf-8")
    for name in _PRIVATE_EXAMPLES:
        assert name not in source


def test_environment_extends_the_private_pattern(monkeypatch, tmp_path):
    module = _load_checker()
    monkeypatch.setattr(module, "_PRIVATE_NAMES_FILE", tmp_path / "absent")
    monkeypatch.setenv("AUDITION_PRIVATE_NAMES", _PRIVATE_EXAMPLES[0])
    pattern = module._private_pattern()
    home = "/Users" + "/me/proj"
    access_key = "AK" + "IAEXAMPLE"
    github_token = "gh" + "p_example"
    gitlab_token = "gl" + "pat-example"
    assert pattern.search("gitlab.prod." + _PRIVATE_EXAMPLES[0])
    assert pattern.search(home)
    assert pattern.search(access_key)
    assert pattern.search(github_token)
    assert pattern.search(gitlab_token)
    assert pattern.search(_PRIVATE_EXAMPLES[0]) is not None
    assert pattern.search("ordinary dataset name") is None
