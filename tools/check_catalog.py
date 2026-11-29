# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Keeps `catalog.yaml` consistent with the installed operators.

`catalog.yaml` is the human-readable list of the checks this package ships:
identifier, name, implementation variant, version, where it runs and which
class implements it. The technical fields are derived from the operator
classes, so they can be verified and regenerated; the names are maintained
by hand.

Usage:
    python tools/check_catalog.py            verify; exit status 1 on drift
    python tools/check_catalog.py --write    rewrite the technical fields
"""

import argparse
import pathlib
import sys
from typing import Any

import yaml

from audition.quality import registry

CATALOG_PATH = pathlib.Path(__file__).resolve().parents[1] / "catalog.yaml"
SCHEMA_VERSION = "2.0"
_PACKAGE = "audition"
_DERIVED_FIELDS = (
    "variant_id",
    "version",
    "entry_point",
    "module",
    "implementation",
    "formats",
    "scope",
    "stage",
)


def installed_entries() -> dict[tuple[str, str], dict[str, Any]]:
    """Returns the derived catalog fields of every built-in operator.

    Returns:
        `(operator_id, variant_id)` mapped to the derived fields. Operators
        provided by other distributions are not part of the catalog.
    """
    entries = {}
    for info in registry.discover_operators():
        if not info.cls_path.startswith(f"{_PACKAGE}."):
            continue
        entries[(info.operator_id, info.variant_id)] = {
            "variant_id": info.variant_id,
            "version": info.version,
            "entry_point": info.entry_name,
            "module": info.cls_path,
            "implementation": info.cls_path,
            "formats": list(info.supported_formats),
            "scope": info.scope,
            "stage": info.stage,
        }
    return entries


def load_catalog(path: pathlib.Path = CATALOG_PATH) -> dict[str, Any]:
    """Loads the catalog file."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def check_catalog(path: pathlib.Path = CATALOG_PATH) -> list[str]:
    """Compares the catalog with the installed operators.

    Args:
        path: Catalog file.

    Returns:
        One message per difference; empty when the catalog is consistent.
    """
    catalog = load_catalog(path)
    installed = installed_entries()
    problems = []
    seen = set()
    for entry in catalog.get("operators", []):
        key = (entry.get("operator_id"), entry.get("variant_id"))
        label = f"{key[0]} ({key[1]})"
        if key in seen:
            problems.append(f"{label}: listed more than once")
        seen.add(key)
        if not entry.get("name"):
            problems.append(f"{label}: missing name")
        expected = installed.get(key)
        if expected is None:
            problems.append(f"{label}: not installed")
            continue
        for field in _DERIVED_FIELDS:
            if entry.get(field) != expected[field]:
                problems.append(
                    f"{label}: {field} is {entry.get(field)!r}, "
                    f"installed operator has {expected[field]!r}"
                )
    for key in sorted(set(installed) - seen):
        problems.append(f"{key[0]} ({key[1]}): installed but not listed")
    return problems


def write_catalog(path: pathlib.Path = CATALOG_PATH) -> None:
    """Rewrites the derived fields, keeping names and other manual fields.

    Operators that are installed but not listed are appended with an empty
    name; entries whose operator is no longer installed are dropped.
    """
    catalog = load_catalog(path) if path.is_file() else {}
    manual: dict[tuple[str, str], dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for entry in catalog.get("operators", []):
        kept = {
            key: value
            for key, value in entry.items()
            if key not in _DERIVED_FIELDS and key != "operator_id"
        }
        manual[(entry.get("operator_id"), entry.get("variant_id"))] = kept
        by_id.setdefault(entry.get("operator_id"), kept)
    operators = []
    for key, derived in sorted(installed_entries().items()):
        kept = manual.get(key) or by_id.get(key[0]) or {"name": ""}
        operators.append({"operator_id": key[0], **kept, **derived})
    document = {"schema_version": SCHEMA_VERSION, "operators": operators}
    path.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main(argv: list[str]) -> int:
    """Verifies or rewrites the catalog."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write", action="store_true", help="rewrite the derived fields"
    )
    args = parser.parse_args(argv)
    if args.write:
        write_catalog()
        print(f"wrote {CATALOG_PATH}")
        return 0
    problems = check_catalog()
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
