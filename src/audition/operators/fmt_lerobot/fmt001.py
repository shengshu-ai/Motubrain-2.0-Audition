# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""FMT-001 (LeRobot variant): metadata and required sources are present.

The sources of a LeRobot episode are the dataset metadata tables, the
columns of the Parquet file that holds the episode rows, and one video per
video key. An entry of `required_sources` is one of:

*   the alias `info`, `episodes` or `tasks`: the metadata table exists and
    parses;
*   the alias `data`: the rows of the episode exist;
*   the alias `video`: the video of every selected video key exists and is
    not empty;
*   a Parquet column name such as `observation.state` or `action`;
*   a video key such as `observation.images.head_rgb`, or its camera name
    `head_rgb`.

In v3.0 datasets the data and video files are shared between episodes, so
the existence of a file does not show that this episode is in it. The rows
of the episode must be present in the data file, and the episode must own a
time span of the video file.

The check runs before conversion. A failure stops the conversion of the
episode.
"""

import pathlib
from typing import Any

from audition import protocols
from audition import reporting
from audition import status
from audition.operators.fmt_lerobot import _common
from audition.operators.fmt_lerobot import reasons

_META_ALIASES = ("info", "episodes", "tasks")
_BOOKKEEPING_COLUMNS = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)
_MAX_REPORTED_SOURCES = 50


class LerobotSourceMatchCheck(protocols.Operator):
    """Checks that every required source of a LeRobot episode is present.

    The check fails with `FMT_SOURCE_MISSING_REQUIRED` when a required
    source is missing. With `allow_extra_sources` false it also fails, with
    `FMT_SOURCE_UNEXPECTED`, when a column or video exists that was not
    required; bookkeeping columns are never counted as extra. Otherwise it
    passes.

    Plan parameters (see `params_spec`):
        required_sources: Aliases, column names, video keys or camera names
            that must be present. Required.
        allow_extra_sources: Whether sources that were not required may
            exist.
    """

    operator_id = "FMT-001"
    variant_id = "lerobot"
    version = "0.2.1"
    supported_formats = ("lerobot",)
    scope = "episode"
    stage = "pre_convert"

    @classmethod
    def params_spec(cls) -> dict[str, Any]:
        """Returns the JSON schema of the accepted parameters."""
        return {
            "type": "object",
            "properties": {
                "required_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "alias info/episodes/tasks/data/"
                    "video, parquet column name, video key or camera name",
                },
                "allow_extra_sources": {
                    "type": "boolean",
                    "default": True,
                    "description": "when False, undeclared columns/videos fail",
                },
            },
            "required": ["required_sources"],
            "additionalProperties": False,
        }

    def requirements(self) -> protocols.AssetRequirements:
        """Declares that the check reads the source view only."""
        return protocols.AssetRequirements(
            source_view=True,
            view_required=False,
            note="LerobotView: meta, parquet columns, video paths",
        )

    def evaluate(
        self, ctx: protocols.EvaluationContext
    ) -> reporting.OperatorReport:
        """Matches the required sources against the episode.

        Args:
            ctx: Evaluation context holding the LeRobot source view.

        Returns:
            A passing report listing the matched sources.

        Raises:
            status.DataDefectError: If a required source is missing, or an
                undeclared source exists while extra sources are forbidden.
            status.InfrastructureError: If the context has no LeRobot
                source view.
        """
        view = _common.lerobot_view(ctx, self.operator_id)
        required = list(self.params.get("required_sources") or [])
        allow_extra = bool(self.params.get("allow_extra_sources", True))
        matcher = _SourceMatcher(view)
        for source in required:
            matcher.match(source)
        available = (matcher.columns - set(_BOOKKEEPING_COLUMNS)) | set(
            matcher.cameras.values()
        )
        thresholds = {
            "required_sources": required,
            "allow_extra_sources": allow_extra,
        }
        if matcher.missing:
            names = [entry["source"] for entry in matcher.missing]
            raise status.DataDefectError(
                f"required sources not matched: {names}",
                reason_code=reasons.FMT_SOURCE_MISSING_REQUIRED,
                observed={
                    "missing": matcher.missing,
                    "available": sorted(available)[:_MAX_REPORTED_SOURCES],
                },
                thresholds=thresholds,
                impact={"episode_blocked": True},
                suggestion="check the export config and meta/info.json "
                "features; add the missing columns/videos/meta",
            )
        extra = sorted(available - matcher.matched)
        if extra and not allow_extra:
            raise status.DataDefectError(
                f"{len(extra)} undeclared sources present "
                "(allow_extra_sources=False)",
                reason_code=reasons.FMT_SOURCE_UNEXPECTED,
                observed={"extra": extra},
                thresholds=thresholds,
                suggestion="add them to required_sources, "
                "or enable allow_extra_sources",
            )
        return reporting.OperatorReport.make(
            execution_status="completed",
            verdict="pass",
            disposition="accept",
            summary=f"all {len(required)} required sources matched",
            observed={
                "matched": sorted(matcher.matched),
                "extra_count": len(extra),
            },
            thresholds=thresholds,
        )


class _SourceMatcher:
    """Matches required sources against one episode and records the result.

    Attributes:
        columns: Columns of the episode rows; empty when the episode has no
            rows to read.
        cameras: Selected cameras, as camera name mapped to video key.
        matched: Labels of the sources found so far.
        missing: One entry per source that was not found.
    """

    def __init__(self, view: Any):
        """Reads the data file state and the camera selection of the view.

        Args:
            view: LeRobot source view.
        """
        self._view = view
        self._data_path = pathlib.Path(view.parquet_path)
        self._data_problem = self._find_data_problem()
        self.columns: set[str] = (
            set() if self._data_problem else set(view.columns())
        )
        try:
            self.cameras: dict[str, str] = view.cameras()
        except status.DataDefectError:
            # Without a readable info.json no video key is known, so every
            # video source counts as missing.
            self.cameras = {}
        self.matched: set[str] = set()
        self.missing: list[dict[str, Any]] = []

    def match(self, source: str) -> None:
        """Looks up one required source and records whether it exists."""
        if source in _META_ALIASES:
            self._match_meta(source)
        elif source == "data":
            self._match_data()
        elif source == "video":
            self._match_all_videos()
        elif source in self.cameras or source in self.cameras.values():
            self._match_video(self.cameras.get(source, source), label=source)
        elif source in self.columns:
            self.matched.add(source)
        else:
            self.missing.append(
                {
                    "source": source,
                    "kind": "parquet" if self._data_problem else "column",
                    "unmatched": [source],
                }
            )

    def _find_data_problem(self) -> str | None:
        """Returns why the episode rows cannot be read, or None.

        A data file shared by several episodes may exist without holding
        any row of this episode; the episode then has no data source.
        """
        if not _is_non_empty_file(self._data_path):
            return "missing_file"
        view = self._view
        if _common.shares_data_files(view) and view.num_rows() == 0:
            return "no_episode_rows"
        return None

    def _match_meta(self, name: str) -> None:
        try:
            self._view.read_meta(name)
        except status.DataDefectError as exc:
            self.missing.append(
                {"source": name, "kind": "meta", "error": exc.message}
            )
        else:
            self.matched.add(f"meta:{name}")

    def _match_data(self) -> None:
        if self._data_problem is None:
            self.matched.add("data")
            return
        entry: dict[str, Any] = {
            "source": "data",
            "kind": "parquet",
            "unmatched": [str(self._data_path)],
        }
        if self._data_problem == "no_episode_rows":
            entry["note"] = "no rows for this episode in the shared parquet"
        self.missing.append(entry)

    def _match_all_videos(self) -> None:
        if not self.cameras:
            self.missing.append(
                {
                    "source": "video",
                    "kind": "video",
                    "note": "info.features declares no video keys",
                }
            )
        for key in self.cameras.values():
            self._match_video(key, label=key)

    def _match_video(self, key: str, label: str) -> None:
        """Records whether the episode has frames stored for a video key.

        Args:
            key: Video key to look up.
            label: Name to report the source under when it is missing.
        """
        try:
            span = _common.video_span(self._view, key)
        except status.DataDefectError as exc:
            self.missing.append(
                {"source": label, "kind": "video", "error": exc.message}
            )
            return
        if not _is_non_empty_file(span.path):
            self.missing.append(
                {
                    "source": label,
                    "kind": "video",
                    "unmatched": [str(span.path)],
                }
            )
        elif span.is_empty:
            self.missing.append(
                {
                    "source": label,
                    "kind": "video",
                    "unmatched": [str(span.path)],
                    "note": "episode time span in the shared video is empty",
                    "segment": {"start_s": span.start_s, "end_s": span.end_s},
                }
            )
        else:
            self.matched.add(key)


def _is_non_empty_file(path: pathlib.Path) -> bool:
    """Returns whether `path` is an existing file with content."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
