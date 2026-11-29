# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Reason codes of the structure checks EXT-053 to EXT-055.

Reports and exceptions share these codes. The framework-wide codes are
defined in `audition.status`.
"""

# EXT-053: a required metadata field is absent or empty.
EXT_META_FIELD_MISSING = "EXT_META_FIELD_MISSING"
# EXT-054: too few files match a required asset.
EXT_ASSET_MISSING = "EXT_ASSET_MISSING"
# EXT-055: a capture parameter differs from the baseline or declaration.
EXT_BASELINE_MISMATCH = "EXT_BASELINE_MISMATCH"
# EXT-055: the frame rate is below the native rate without a declaration.
EXT_BASELINE_UNDECLARED_DOWNSAMPLING = "EXT_BASELINE_UNDECLARED_DOWNSAMPLING"
