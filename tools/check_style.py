# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Checks repository conventions that ruff cannot express.

The script enforces three rules on the given files or directories:

1.  Imports name packages and modules only, never classes or functions
    (Google Python Style Guide 2.2.4). `typing`, `collections.abc`,
    `typing_extensions` and `__future__` are exempt, and a package
    `__init__` module may re-export its public API. Applied to `src/`.
2.  Comments and docstrings are written in English. String literals shown to
    users may use other languages. Applied to every file.
3.  No machine-specific paths or references to private datasets. Applied to
    every file. Private names are read from a git-ignored `.private-names`
    file or the AUDITION_PRIVATE_NAMES environment variable.

Usage:
    python tools/check_style.py [PATH ...]

The exit status is non-zero when a violation is found.
"""

import ast
import importlib.util
import io
import os
import pathlib
import re
import sys
import tokenize

_EXEMPT_MODULES = frozenset(
    {"typing", "collections.abc", "typing_extensions", "__future__"}
)
_CJK = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")
# Generic machine paths and credential prefixes only. Organization hosts,
# mounts, and dataset names stay out of this file: one name per line in
# git-ignored `.private-names`, or comma-separated in AUDITION_PRIVATE_NAMES.
_PRIVATE_BASE = r"/Users/|/home/\w+/|AKIA|ghp_|glpat-"
_PRIVATE_NAMES_FILE = pathlib.Path(__file__).resolve().parents[1] / (
    ".private-names"
)


def _private_pattern() -> re.Pattern[str]:
    """Builds the private-reference pattern from the base and local names."""
    names = [
        name.strip()
        for name in os.environ.get("AUDITION_PRIVATE_NAMES", "").split(",")
    ]
    if _PRIVATE_NAMES_FILE.is_file():
        names.extend(
            line.strip()
            for line in _PRIVATE_NAMES_FILE.read_text("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    alternatives = [_PRIVATE_BASE] + [re.escape(name) for name in names if name]
    return re.compile("|".join(alternatives), re.IGNORECASE)


_PRIVATE = _private_pattern()


def _is_module(package: str, name: str) -> bool:
    """Returns whether `package.name` resolves to a module or package."""
    try:
        return importlib.util.find_spec(f"{package}.{name}") is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _import_violations(tree: ast.AST) -> list[tuple[int, str]]:
    """Finds `from x import Name` statements that import non-modules."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            found.append((node.lineno, "relative import"))
            continue
        if node.module in _EXEMPT_MODULES:
            continue
        for alias in node.names:
            if not _is_module(node.module, alias.name):
                found.append(
                    (
                        node.lineno,
                        f"imports name '{alias.name}' from '{node.module}';"
                        " import the module instead",
                    )
                )
    return found


def _language_violations(source: str, tree: ast.AST) -> list[tuple[int, str]]:
    """Finds comments and docstrings containing CJK characters."""
    found = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type == tokenize.COMMENT and _CJK.search(token.string):
            found.append((token.start[0], "non-English comment"))
    documented = (
        ast.Module,
        ast.ClassDef,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
    )
    for node in ast.walk(tree):
        if not isinstance(node, documented):
            continue
        docstring = ast.get_docstring(node, clean=False)
        if docstring and _CJK.search(docstring):
            line = node.body[0].lineno
            found.append((line, "non-English docstring"))
    return found


def _private_violations(source: str) -> list[tuple[int, str]]:
    """Finds machine-specific paths and private dataset references."""
    found = []
    for number, line in enumerate(source.splitlines(), start=1):
        match = _PRIVATE.search(line)
        if match:
            found.append((number, f"private reference '{match.group(0)}'"))
    return found


def check_file(path: pathlib.Path) -> list[str]:
    """Returns formatted violations for one Python file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    violations = []
    if path.resolve() != pathlib.Path(__file__).resolve():
        violations.extend(_private_violations(source))
    if "src" in path.parts and path.name != "__init__.py":
        violations.extend(_import_violations(tree))
    violations.extend(_language_violations(source, tree))
    return [f"{path}:{line}: {message}" for line, message in sorted(violations)]


def main(argv: list[str]) -> int:
    """Checks the given paths and prints every violation."""
    targets = [pathlib.Path(arg) for arg in argv] or [
        pathlib.Path("src"),
        pathlib.Path("tests"),
        pathlib.Path("tools"),
    ]
    files = []
    for target in targets:
        if target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
        else:
            files.append(target)
    violations = []
    for file in files:
        violations.extend(check_file(file))
    for violation in violations:
        print(violation)
    print(f"{len(violations)} violation(s) in {len(files)} file(s)")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
