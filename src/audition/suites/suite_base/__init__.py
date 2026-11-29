# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""The ``base`` suite: the bundled appendix A checks."""

from importlib import resources

import yaml

from audition.quality.plan import InspectionPlan
from audition.quality.plan import SuiteBundle

__version__ = "1.0.0"


def load_plan() -> InspectionPlan:
    """Parses the bundled plan; a fresh object is returned on every call."""
    text = (
        resources.files(__package__)
        .joinpath("plans", "base.yaml")
        .read_text(encoding="utf-8")
    )
    return InspectionPlan.from_dict(yaml.safe_load(text))


def load_bundle() -> SuiteBundle:
    """Returns the suite bundle registered under the name ``base``."""
    return SuiteBundle(
        name="base",
        version=__version__,
        plan=load_plan(),
        description="40 bundled checks from appendix A",
    )
