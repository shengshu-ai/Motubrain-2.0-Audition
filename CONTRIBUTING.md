# Contributing

Thank you for helping improve ss-audition! Please read this guide before opening an issue or pull request.

## Development environment

Requires Python ≥ 3.11. Run these commands from the source checkout.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"   # The dev extra includes torch, required by tests
pre-commit install   # Optional: run the checks below before each commit
```

## Pre-submission checks

All of these checks must pass. The maintainers run them in continuous integration:

```bash
ruff check src tests tools
ruff format --check src tests tools
python tools/check_style.py src tests tools
python tools/check_catalog.py
python -m mypy
pytest -m "not slow" --cov=audition --cov-fail-under=88
bash tools/smoke_wheel.sh
```

The initial mypy gate covers the plugin protocols, reports, status types,
inspection API, registry and missing-evidence policy. New options on
`inspect` and `OperatorReport.make` should remain keyword-only.

`tools/check_style.py` checks conventions that ruff cannot cover:

- Imports in `src/` must name modules, rather than classes or functions (except `typing` and `collections.abc`).
- Comments and docstrings must be in English.
- Code must not contain machine-specific paths or credential prefixes. Organization-specific names belong in git-ignored `.private-names` or `AUDITION_PRIVATE_NAMES`, not in the public checker.

All user-facing text, including errors, warnings, and report messages, must also be in English.

## Adding or modifying an operator

1. Implement the operator class under `src/audition/operators/<group>/`, declaring its `operator_id`, `variant_id`, `version`, supported formats, `scope`, and `stage`.
2. Register it under `[project.entry-points."audition.operators"]` in `pyproject.toml`.
3. Add an entry to `catalog.yaml`, then run `python tools/check_catalog.py --write` to update the technical fields.
4. To include it in a default suite, update the corresponding plan under `src/audition/suites/`.
5. Add tests under `tests/operators/<group>/`, covering at least pass, fail, and `not_applicable` cases.

Third-party operators can live in independent distributions declaring the same entry-point group, without changes to this repository. See [docs/architecture.md](docs/architecture.md).

## Real-data tests

Some tests require local datasets and are skipped automatically when the data is unavailable:

| Environment variable | Purpose |
| --- | --- |
| `AUDITION_REALDATA_LEROBOT_V3` | Path to a LeRobot v3.0 dataset root |
| `AUDITION_REALDATA_FULL=1` / `AUDITION_REALDATA=1` | Also run the full suite (marked `slow`) |

Do not commit real data, private dataset names, or machine-specific paths.

## Pull requests

- Keep each PR focused on one change and describe its motivation and validation.
- Update tests and documentation (README, `docs/`, `catalog.yaml`) when changing behavior.
- Prefer [Conventional Commits](https://www.conventionalcommits.org/) messages, such as `feat:`, `fix:`, or `docs:`.
- By contributing, you agree to license your code under [CC BY-NC-SA 4.0](LICENSE).
