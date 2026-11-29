# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reason codes reported by the LeRobot source checks.

The `FMT_*` codes have the same names and meanings as the codes of the
other variants of the same checks, so one check reports one code whatever
the source format. The `EXT_*` codes extend EXT-050 for LeRobot; a damaged
container is reported with the framework code `CONTAINER_CORRUPTED`.
"""

# FMT-001
# A required source (column, video or metadata table) is missing.
FMT_SOURCE_MISSING_REQUIRED = "FMT_SOURCE_MISSING_REQUIRED"
# A source that was not declared is present while extra sources are
# forbidden.
FMT_SOURCE_UNEXPECTED = "FMT_SOURCE_UNEXPECTED"

# FMT-006
# The row count, the per-row shape or the non-null row count is
# inconsistent.
FMT_SHAPE_LENGTH_MISMATCH = "FMT_SHAPE_LENGTH_MISMATCH"

# FMT-008
# The packets, the index or the declared encoding of a video are wrong.
FMT_VIDEO_PACKET_CORRUPTED = "FMT_VIDEO_PACKET_CORRUPTED"

# FMT-010
# The timestamp column is missing or unusable.
FMT_TIMESTAMP_INPUT_MISSING = "FMT_TIMESTAMP_INPUT_MISSING"
# Timestamps go backwards, repeat or are not finite.
FMT_TIMESTAMP_NON_MONOTONIC = "FMT_TIMESTAMP_NON_MONOTONIC"
# There are too few timestamps to interpolate between.
FMT_TIMESTAMP_INSUFFICIENT_POINTS = "FMT_TIMESTAMP_INSUFFICIENT_POINTS"

# EXT-050
# The episode has fewer rows than the configured minimum.
EXT_CONTAINER_TOO_FEW_ROWS = "EXT_CONTAINER_TOO_FEW_ROWS"
# A metadata table is missing or cannot be parsed.
EXT_CONTAINER_META_CORRUPTED = "EXT_CONTAINER_META_CORRUPTED"
# The declared dataset version is not among the supported ones (warning).
EXT_CONTAINER_VERSION_UNSUPPORTED = "EXT_CONTAINER_VERSION_UNSUPPORTED"
