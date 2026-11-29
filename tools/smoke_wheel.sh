#!/usr/bin/env bash
# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Build the wheel from the sdist, then check the base installation in isolation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
if [[ -n ${PYTHON:-} ]]; then
  python=$PYTHON
elif [[ -x "$repo/.venv/bin/python" ]]; then
  python="$repo/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  python=python3
elif command -v python >/dev/null 2>&1; then
  python=python
else
  echo "error: no Python interpreter found; set PYTHON=/path/to/python" >&2
  exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

"$python" -m build --outdir "$work/dist" "$repo"
"$python" -m venv "$work/venv"
cd "$work"
unset PYTHONPATH
venv/bin/python -m pip install dist/*.whl
venv/bin/audition list
venv/bin/python - <<'PY'
import importlib.util
from importlib import metadata

import audition

assert audition.__version__ == metadata.version("ss-audition")
# Test-only synthetic datasets must not ship in the wheel.
assert (
    importlib.util.find_spec(
        "audition.converters.lerobot.lerobot_fixtures"
    )
    is None
)
for name in ("dual_arm_mbdf", "dual_arm_lerobot_v3"):
    assert audition.Runner(suite="all", profile=name).plan.profile["profile_id"] == name
plugins = audition.discover()
assert {"all", "base"} <= plugins["suites"].keys()
assert {"lerobot-to-mbdf", "mcap-to-mbdf"} <= {
    item["converter_id"] for item in plugins["converters"]
}
assert "CAM-001" in {item["operator_id"] for item in plugins["operators"]}
PY
