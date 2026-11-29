# Third-party dependencies

High-level notes for the runtime dependencies declared in `pyproject.toml`, plus one optional import. This file is **not** a substitute for the license texts that ship with each package; consult those packages (and your compliance process) for authoritative terms. `audition` itself is licensed under [CC BY-NC-SA 4.0](LICENSE), which does not permit commercial use. Third-party dependencies remain under their own licenses.

| Package | Role in audition | License | Upstream |
| --- | --- | --- | --- |
| **numpy** | Array math for signals, masks, numeric checks | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | [numpy/numpy](https://github.com/numpy/numpy) |
| **pyarrow** | Read LeRobot Parquet tables (v2/v3 layouts) | [Apache-2.0](https://github.com/apache/arrow/blob/main/LICENSE.txt) | [apache/arrow](https://github.com/apache/arrow) |
| **torch** (optional, `[torch]` extra) | Stores MBDF signals as `.pt` files; tensor ops in several motion / video / numeric operators | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE) | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| **av** (PyAV) | Decode / inspect video (and related media) streams | [BSD-3-Clause](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt) | [PyAV-Org/PyAV](https://github.com/PyAV-Org/PyAV) |
| **mcap** | Read MCAP containers | [MIT](https://github.com/foxglove/mcap/blob/main/LICENSE) | [foxglove/mcap](https://github.com/foxglove/mcap) |
| **mcap-protobuf-support** | Decode protobuf-encoded MCAP schemas (e.g. Foxglove) | [MIT](https://github.com/foxglove/mcap/blob/main/LICENSE) | [foxglove/mcap](https://github.com/foxglove/mcap/tree/main/python/mcap-protobuf-support) |
| **mcap-ros2-support** | Decode ROS 2 CDR schemas inside MCAP | [MIT](https://github.com/foxglove/mcap/blob/main/LICENSE) | [foxglove/mcap](https://github.com/foxglove/mcap/tree/main/python/mcap-ros2-support) |
| **pyyaml** | Load profiles, convert-params, suite plans | [MIT](https://github.com/yaml/pyyaml/blob/main/LICENSE) | [yaml/pyyaml](https://github.com/yaml/pyyaml) |

Without the `torch` extra the package still imports, detects formats and runs
the source-format checks that precede conversion. Conversion to MBDF and any
path that reads or writes MBDF need it.

## Optional import

| Package | Role in audition | License | Upstream |
| --- | --- | --- | --- |
| **zstandard** | Optional. `audition.converters.mcap.decode` imports it when installed so zstd-compressed MCAP chunks can be read. It is not declared in `pyproject.toml`. Without it, those chunks cannot be decoded. | [BSD-3-Clause](https://github.com/indygreg/python-zstandard/blob/main/LICENSE) | [indygreg/python-zstandard](https://github.com/indygreg/python-zstandard) |

## Optional / development

| Package | Role | License | Upstream |
| --- | --- | --- | --- |
| **pytest** | Test runner (`pip install -e ".[dev]"`) | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) | [pytest-dev/pytest](https://github.com/pytest-dev/pytest) |
| **ruff** | Lint / format (`.[dev]`) | [MIT](https://github.com/astral-sh/ruff/blob/main/LICENSE) | [astral-sh/ruff](https://github.com/astral-sh/ruff) |

The MCAP packages share the [upstream MIT license](https://github.com/foxglove/mcap/blob/main/LICENSE).

## Binary media libraries

**av** (PyAV) itself is BSD-3-Clause. The binary wheels published for PyAV are built with FFmpeg, and those FFmpeg builds are LGPL. FFmpeg is installed by the user through `pip` together with PyAV. This repository does not vendor, package, or redistribute FFmpeg. Building PyAV from source follows the FFmpeg license of the libraries you link.

## Notes

- Versions are lower bounds in `pyproject.toml` (`numpy>=1.26`, `torch>=2.2`, `av>=12`, etc.). Pin tighter ranges in your own environment if you need bit-stable reports.
- Video and MCAP features require the corresponding packages above; they are listed as hard dependencies of this distribution. torch is the one exception: it is an extra, and the converters and every check on converted data need it, so install `ss-audition[torch]` (or `pip install -e ".[torch]"` from source) to run the full suite. See the README for what works without it.
- Transitive dependencies (e.g. libraries pulled in by torch or pyarrow) are not enumerated here.
