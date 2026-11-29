#!/usr/bin/env bash
# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
#
# Build a local wheel and sdist for distribution without PyPI.
#
# Usage:
#   tools/build_local_release.sh [--output DIR]
#
# The default output directory is dist-local/ at the repository root. The
# script verifies the wheel in a disposable virtual environment and prints
# the install command for the machine that needs it.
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
out="$repo/dist-local"

usage() {
  echo "usage: $0 [--output DIR]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      out=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

has_hatchling=0
if "$python" -c "import hatchling" >/dev/null 2>&1; then
  has_hatchling=1
fi

# Resolve a relative --output against the caller's directory.
case "$out" in
  /*) ;;
  *) out=$(pwd)/$out ;;
esac

mkdir -p "$out"
# Remove only the artifacts this script owns; leave other files alone.
rm -f "$out"/ss_audition-*.whl "$out"/ss_audition-*.tar.gz "$out"/SHA256SUMS

echo "building sdist and wheel into $out"
if "$python" -c "import build" >/dev/null 2>&1; then
  build_args=()
  if [[ $has_hatchling -eq 1 ]]; then
    # Use the installed backend, so an offline build needs no downloads.
    build_args+=(--no-isolation)
  fi
  "$python" -m build "${build_args[@]}" --outdir "$out" "$repo" >/dev/null
elif [[ $has_hatchling -eq 1 ]]; then
  # `build` is absent but the declared backend is installed.
  (
    cd "$repo"
    "$python" -m hatchling build -t wheel -t sdist -d "$out" >/dev/null
  )
else
  echo "error: neither 'build' nor 'hatchling' is available for $python" >&2
  echo "install one with: $python -m pip install build" >&2
  exit 1
fi

wheel=$(find "$out" -maxdepth 1 -name 'ss_audition-*.whl' -print -quit)
sdist=$(find "$out" -maxdepth 1 -name 'ss_audition-*.tar.gz' -print -quit)
if [[ -z "$wheel" || -z "$sdist" ]]; then
  echo "error: build did not produce the expected artifacts" >&2
  exit 1
fi

echo "verifying the wheel in a disposable virtual environment"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$python" -m venv "$work/venv"
"$work/venv/bin/python" -m pip install --quiet "$wheel"
"$work/venv/bin/audition" list >/dev/null
(
  cd "$work"
  "$work/venv/bin/python" - <<'PY'
from importlib import metadata

import audition

assert audition.__version__ == metadata.version("ss-audition")
PY
)

(
  cd "$out"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum ./*.whl ./*.tar.gz > SHA256SUMS
  else
    shasum -a 256 ./*.whl ./*.tar.gz > SHA256SUMS
  fi
)

wheel_name=$(basename "$wheel")
sdist_name=$(basename "$sdist")

cat <<EOF

artifacts:
  $wheel
  $sdist
  $out/SHA256SUMS

on this build machine:
  $python -m pip install "$wheel"
  $python -m pip install "ss-audition[torch] @ file://$wheel"

on another machine, after copying dist-local/:
  cd dist-local
  python -m pip install "./$wheel_name"
  python -m pip install "ss-audition[torch] @ file://\$PWD/$wheel_name"
  python -m pip install "./$sdist_name"

install from this source tree instead:
  $python -m pip install "$repo[torch]"

This project is distributed as these local artifacts and is not published
on PyPI. Copy the wheel, the sdist, or dist-local/ as a whole to the target
machine, then run the relative-path commands from the copied directory.
EOF
