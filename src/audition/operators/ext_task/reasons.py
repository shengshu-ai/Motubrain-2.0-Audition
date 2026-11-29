# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reason codes of the task and sample validity operators."""

# EXT-020: task text adaptation contract.
# Warn: metadata seems to be mixed into the text and cannot be split reliably.
EXT_TASK_TEXT_METADATA_MIXED = "EXT_TASK_TEXT_METADATA_MIXED"
# Fail: the plan requires the raw field to be kept, but it is absent.
EXT_TASK_TEXT_RAW_FIELD_MISSING = "EXT_TASK_TEXT_RAW_FIELD_MISSING"
# Fail: a mapped field declared by the plan is absent.
EXT_TASK_TEXT_MAPPED_FIELD_MISSING = "EXT_TASK_TEXT_MAPPED_FIELD_MISSING"

# EXT-022: idle head and tail.
# Warn: the idle head and tail take too large a share of the episode.
EXT_TASK_IDLE_BOUNDARY_LONG = "EXT_TASK_IDLE_BOUNDARY_LONG"
# Warn: no trustworthy manipulation event was found.
EXT_TASK_NO_ACTIVE_EVENT = "EXT_TASK_NO_ACTIVE_EVENT"
# Warning attached to a passing report: waiting frames at the head or tail
# were excluded from sampling.
EXT_TASK_ENDPOINT_WAITING = "EXT_TASK_ENDPOINT_WAITING"
