# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reason codes of the source structure checks.

Reports and exceptions share these codes. Framework-wide codes are defined in
`audition.status`.
"""

# A required source matched no channel.
FMT_SOURCE_MISSING_REQUIRED = "FMT_SOURCE_MISSING_REQUIRED"
# An undeclared source exists while `allow_extra_sources` is false.
FMT_SOURCE_UNEXPECTED = "FMT_SOURCE_UNEXPECTED"
# One grouping key matched several inputs.
FMT_EPISODE_MATCH_NON_UNIQUE = "FMT_EPISODE_MATCH_NON_UNIQUE"
# A grouping key could not be extracted from an input.
FMT_EPISODE_KEY_UNBOUND = "FMT_EPISODE_KEY_UNBOUND"
# Shared-axis lengths, row counts or stacked shapes disagree.
FMT_SHAPE_LENGTH_MISMATCH = "FMT_SHAPE_LENGTH_MISMATCH"
# Per-frame sizes or the frame index disagree with the stored data.
FMT_VIDEO_PACKET_CORRUPTED = "FMT_VIDEO_PACKET_CORRUPTED"
