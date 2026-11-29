# Copyright 2026 Shengshu Technology
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Runs the command-line interface with `python -m audition`."""

import sys

from audition import cli

if __name__ == "__main__":
    sys.exit(cli.main())
