# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Helpers for the LeRobot source-check tests.

The helpers build source views and evaluation contexts on the synthetic
datasets of `audition.converters.lerobot.lerobot_fixtures`, and list the
entry points the end-to-end tests install.
"""

import pathlib
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from audition import protocols
from audition import reporting
from audition.converters.lerobot import layout as layout_lib
from audition.converters.lerobot import lerobot_fixtures as fixtures
from audition.converters.lerobot import view as view_lib

# Dataset generations every version-independent test runs against.
VERSIONS = ("v2.1", "v3.0")
HEAD_KEY = "observation.images.head_rgb"
EPISODES_FILE = "meta/episodes/chunk-000/file-000.parquet"

LEROBOT_OPS = {
    "ext050-lerobot": (
        "audition.operators.fmt_lerobot.ext050",
        "LerobotContainerIntegrityCheck",
    ),
    "fmt001-lerobot": (
        "audition.operators.fmt_lerobot.fmt001",
        "LerobotSourceMatchCheck",
    ),
    "fmt006-lerobot": (
        "audition.operators.fmt_lerobot.fmt006",
        "LerobotLengthShapeCheck",
    ),
    "fmt008-lerobot": (
        "audition.operators.fmt_lerobot.fmt008",
        "LerobotVideoPacketCheck",
    ),
    "fmt010-lerobot": (
        "audition.operators.fmt_lerobot.fmt010",
        "LerobotTimestampMonotonicityCheck",
    ),
}
LEROBOT_CONVERTER = {
    "lerobot-to-mbdf": (
        "audition.converters.lerobot.converter",
        "LerobotConverter",
    )
}


def view_of(
    root: pathlib.Path,
    episode: int = 0,
    convert_params: dict[str, Any] | None = None,
) -> view_lib.LerobotView:
    """Returns the source view of one episode of a synthetic dataset."""
    return view_lib.LerobotView(
        fixtures.episode_parquet(root, episode).as_posix(),
        layout_lib.episode_id(episode),
        convert_params or {},
    )


def ctx_of(
    root: pathlib.Path,
    params: dict[str, Any] | None = None,
    episode: int = 0,
    convert_params: dict[str, Any] | None = None,
) -> protocols.EvaluationContext:
    """Returns an evaluation context holding the source view of an episode."""
    return protocols.EvaluationContext(
        params=dict(params or {}),
        source_view=view_of(root, episode, convert_params),
        conversion_params=dict(convert_params or {}),
    )


def run_op(
    cls: type[protocols.Operator],
    root: pathlib.Path,
    params: dict[str, Any] | None = None,
    **context: Any,
) -> reporting.OperatorReport:
    """Evaluates an operator on one episode of a synthetic dataset.

    Args:
        cls: Operator class.
        root: Dataset root.
        params: Operator parameters.
        **context: `episode` and `convert_params`, passed to `ctx_of`.

    Returns:
        The report of the operator. Failures and warnings are raised as
        exceptions, because no operator chain is involved.
    """
    operator = cls(dict(params or {}))
    return operator.evaluate(ctx_of(root, params, **context))


def remove_tree(directory: pathlib.Path) -> None:
    """Deletes a directory with everything in it."""
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    directory.rmdir()


def remove_meta(root: pathlib.Path, name: str) -> None:
    """Deletes one metadata table of a dataset in either layout."""
    location = view_of(root).meta_paths()[name]
    if location.is_dir():
        remove_tree(location)
    else:
        location.unlink()


def replace_column(path: pathlib.Path, name: str, column: pa.Array) -> None:
    """Rewrites a Parquet file with one column replaced."""
    table = pq.read_table(str(path))
    table = table.set_column(table.column_names.index(name), name, column)
    pq.write_table(table, str(path))


def edit_v3_episode_records(
    root: pathlib.Path, episode: int, changes: dict[str, Any]
) -> None:
    """Changes fields of one episode record of a v3.0 dataset.

    Args:
        root: Dataset root.
        episode: Index of the episode whose record is changed.
        changes: Column name mapped to the new value.
    """
    path = root / EPISODES_FILE
    table = pq.read_table(str(path))
    for name, value in changes.items():
        values = table.column(name).to_pylist()
        values[episode] = value
        table = table.set_column(
            table.column_names.index(name),
            name,
            pa.array(values, type=table.schema.field(name).type),
        )
    pq.write_table(table, str(path))
