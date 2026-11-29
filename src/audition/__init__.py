# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Pluggable data quality checks for embodied and world-model datasets.

The package inspects LeRobot v2/v3 datasets, MCAP recordings and MBDF
episodes with a catalog of check operators, and returns a structured
report:

    import audition

    report = audition.inspect("/data/my_dataset")
    print(report.summary["overall_status"])

The names below are the public API. Status constants, reason codes and
exceptions live in `audition.status`.
"""

from audition._version import __version__
from audition.dataview import DATA_VIEW_API_VERSION
from audition.dataview import DataAccessError
from audition.dataview import DataChunk
from audition.dataview import DataDescriptor
from audition.dataview import DataObject
from audition.dataview import DataRef
from audition.dataview import DataView
from audition.protocols import AssetRequirements
from audition.protocols import Converter
from audition.protocols import DatasetOperator
from audition.protocols import EpisodeRecord
from audition.protocols import EpisodeView
from audition.protocols import EvaluationContext
from audition.protocols import Operator
from audition.protocols import OutputSelection
from audition.protocols import PortBinding
from audition.protocols import PortSpec
from audition.protocols import PrepareContext
from audition.protocols import RunInfo
from audition.quality.api import discover
from audition.quality.api import inspect
from audition.quality.api import suggest_profile
from audition.quality.mask_sidecar import episode_filter_decision
from audition.quality.mask_sidecar import export_episode_sidecars
from audition.quality.mask_sidecar import write_quality_sidecar
from audition.quality.plan import Applicability
from audition.quality.plan import InspectionPlan
from audition.quality.plan import PlannedOperator
from audition.quality.plan import SamplingSpec
from audition.quality.plan import plan_from_ops
from audition.quality.registry import PluginRegistry
from audition.quality.runner import Runner
from audition.reporting import ConversionReport
from audition.reporting import EpisodeReport
from audition.reporting import FailureDescription
from audition.reporting import MaskEvidence
from audition.reporting import MaskMergeError
from audition.reporting import OperatorReport
from audition.reporting import RunReport
from audition.reporting import merge_defect_masks

__all__ = [
    "DATA_VIEW_API_VERSION",
    "Applicability",
    "AssetRequirements",
    "ConversionReport",
    "Converter",
    "DataAccessError",
    "DataChunk",
    "DataDescriptor",
    "DataObject",
    "DataRef",
    "DataView",
    "DatasetOperator",
    "EpisodeRecord",
    "EpisodeReport",
    "EpisodeView",
    "EvaluationContext",
    "FailureDescription",
    "InspectionPlan",
    "MaskEvidence",
    "MaskMergeError",
    "Operator",
    "OperatorReport",
    "OutputSelection",
    "PlannedOperator",
    "PluginRegistry",
    "PortBinding",
    "PortSpec",
    "PrepareContext",
    "RunInfo",
    "RunReport",
    "Runner",
    "SamplingSpec",
    "__version__",
    "discover",
    "episode_filter_decision",
    "export_episode_sidecars",
    "inspect",
    "merge_defect_masks",
    "plan_from_ops",
    "suggest_profile",
    "write_quality_sidecar",
]
