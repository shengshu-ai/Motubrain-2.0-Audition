# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The ``all`` suite: all bundled checks from appendices A and B."""

from importlib import resources

import yaml

from audition.quality.plan import InspectionPlan
from audition.quality.plan import SuiteBundle

__version__ = "1.0.0"


def load_plan() -> InspectionPlan:
    """Parses the bundled plan; a fresh object is returned on every call."""
    text = (
        resources.files(__package__)
        .joinpath("plans", "all.yaml")
        .read_text(encoding="utf-8")
    )
    return InspectionPlan.from_dict(yaml.safe_load(text))


def load_bundle() -> SuiteBundle:
    """Returns the suite bundle registered under the name ``all``."""
    return SuiteBundle(
        name="all",
        version=__version__,
        plan=load_plan(),
        profiles={
            name: yaml.safe_load(
                resources.files(__package__)
                .joinpath("profiles", f"{name}.yaml")
                .read_text(encoding="utf-8")
            )
            for name in ("dual_arm_mbdf", "dual_arm_lerobot_v3")
        },
        description="60 bundled checks from appendices A (40) and B (20)",
    )
