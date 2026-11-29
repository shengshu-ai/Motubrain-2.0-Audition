# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reason codes reported by the timeline operators (EXT-026 and EXT-027)."""

# Timeline inputs, shared by all operators of the package.
# A required timeline is absent; reported as a failure.
EXT_TIMELINE_MISSING = "EXT_TIMELINE_MISSING"
# A timeline file is damaged; reported as a failure.
EXT_TIMELINE_MALFORMED = "EXT_TIMELINE_MALFORMED"
# A timeline has too few samples for statistics; reported as a warning.
EXT_TIMELINE_INSUFFICIENT_SAMPLES = "EXT_TIMELINE_INSUFFICIENT_SAMPLES"
# Timestamps go backwards, which rules out statistics; reported as a warning.
EXT_TIMELINE_NON_MONOTONIC = "EXT_TIMELINE_NON_MONOTONIC"

# EXT-026: actual sampling frequency.
EXT_FREQUENCY_MISMATCH = "EXT_FREQUENCY_MISMATCH"
EXT_PERIOD_MISMATCH = "EXT_PERIOD_MISMATCH"

# EXT-027: multi-stream time coverage.
EXT_STREAM_NO_COMMON_COVERAGE = "EXT_STREAM_NO_COMMON_COVERAGE"
EXT_STREAM_COVERAGE_INSUFFICIENT = "EXT_STREAM_COVERAGE_INSUFFICIENT"
EXT_STREAM_START_OFFSET_EXCEEDED = "EXT_STREAM_START_OFFSET_EXCEEDED"
EXT_STREAM_TAIL_GAP_EXCEEDED = "EXT_STREAM_TAIL_GAP_EXCEEDED"
