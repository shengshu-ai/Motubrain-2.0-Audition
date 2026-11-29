<p align="center">
  <img src="docs/assets/motubrain-wordmark.png" width="420" alt="Motubrain">
</p>
<h3 align="center">Motubrain-2.0-Audition: 60 Data Quality Operators for Embodied AI and World-Action Models</h3>
<p align="center">
  <a href="https://shengshu-ai.github.io/Motubrain-2-data/#/data-strength" title="Explore Motubrain Open Embodied Data"><img src="https://img.shields.io/badge/Open%20Data-Homepage-087db7?style=flat" alt="Open Data Homepage"></a>
  <a href="https://www.motubrain.com/assets/motubrain-2-tech-report.pdf"><img src="https://img.shields.io/badge/Technical%20Report-PDF-c34545?style=flat" alt="Technical Report (PDF)"></a>
  <a href="https://huggingface.co/datasets/GensPI/Motubrain-Astribot-S1" title="Find Motubrain-Astribot-S1 on Hugging Face"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-d6a900?style=flat&amp;logo=huggingface" alt="Hugging Face dataset"></a>
  <a href="https://modelscope.cn/datasets/GensPI/Motubrain-Astribot-S1" title="Find Motubrain-Astribot-S1 on ModelScope"><img src="https://img.shields.io/badge/Dataset-ModelScope-87249a?style=flat&amp;logo=modelscope" alt="ModelScope dataset"></a>
  <a href="https://github.com/shengshu-ai/Motubrain-2.0" title="Motubrain 2.0 World-Action Model"><img src="https://img.shields.io/badge/Model-Motubrain%202.0-24292f?style=flat&amp;logo=github" alt="Motubrain 2.0 repository"></a>
  <a href="https://www.motubrain.com/"><img src="docs/assets/badge-website.svg" alt="Motubrain Homepage"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-72a728?style=flat" alt="CC BY-NC-SA 4.0 license"></a>
  <br><sub><a href="#overview">Overview</a> · <a href="#news">News</a> · <a href="#quickstart">Quickstart</a> · <a href="#operators">Operators</a> · <a href="#configuration">Configuration</a> · <a href="#reports">Reports</a> · <a href="#extend-and-contribute">Contribute</a> · <a href="#citation">Citation</a></sub>
</p>

## Overview

**Motubrain-2.0-Audition** is the open-source data quality inspection toolkit for embodied AI and world–action model (WAM) datasets, accompanying [Motubrain 2.0](https://github.com/shengshu-ai/Motubrain-2.0) and the [Motubrain Open Embodied Data](https://shengshu-ai.github.io/Motubrain-2-data/#/data-strength) initiative.

- **60 quality operators across 69 implementations.** Covers data structure and completeness, timelines and synchronization, motion and pose, camera calibration, video quality, task instructions, execution prerequisites, and use-specific audits. The `base` suite runs the 40 checks in Appendix A; the `all` suite runs all 60 checks including the 20 specialized checks in Appendix B.
- **Multi-format inspection pipeline.** Inspects local **LeRobot v2.x / v3.0**, **MCAP** (Foxglove / ROS 2), and **Motubrain Data Format (MBDF)** datasets before training or delivery. Source-format checks validate raw inputs directly, and downstream checks run on a common MBDF view.
- **Specification-aligned, traceable reports.** Every report identifies the affected episode or run, operator ID, measurements, thresholds, and evidence, implementing the companion [World Model Data Quality Specification](docs/world_model_data_quality_specification.en.md) (`WM-DQ-2026-001`).

[Operator catalog](catalog.yaml) · [Data quality specification (EN)](docs/world_model_data_quality_specification.en.md) · [数据质量标准规范（中文）](docs/世界模型数据质量标准规范.md) · [Architecture and plugins](docs/architecture.md) · [Open Data Homepage](https://shengshu-ai.github.io/Motubrain-2-data/#/data-strength)

## News

- **2026-11-26** · Released **Motubrain-2.0-Audition v0.1.0** with 60 automated quality operators (69 implementations), LeRobot v2/v3, MCAP, and MBDF support, and the bilingual embodied data quality specification (`WM-DQ-2026-001`). [Changelog](CHANGELOG.md) · [Open Embodied Data](https://shengshu-ai.github.io/Motubrain-2-data/#/data-strength) · [Motubrain-Astribot-S1 Dataset](https://huggingface.co/datasets/GensPI/Motubrain-Astribot-S1)

## Quickstart

Requires **Python 3.11 or newer**. Motubrain-2.0-Audition provides the `audition` CLI and Python API. Its distribution name is `ss-audition` and it is distributed from source or as a local wheel/sdist rather than through PyPI (`pip install audition` installs an unrelated package).

### Install and inspect

Clone the repository and install the `torch` extra for conversion and full inspection:

```bash
git clone https://github.com/shengshu-ai/Motubrain-2.0-Audition.git
cd Motubrain-2.0-Audition
python -m pip install ".[torch]"
```

Run `audition inspect` on a local LeRobot dataset (for example, episodes from [Motubrain-Astribot-S1](https://huggingface.co/datasets/GensPI/Motubrain-Astribot-S1)), an MCAP recording, or an MBDF directory:

```bash
audition inspect /path/to/lerobot_dataset --report lerobot-qc.json
audition inspect /path/to/recording.mcap --report mcap-qc.json
audition inspect /path/to/mbdf_dataset --report mbdf-qc.json
```

The CLI detects the input format and runs the `all` suite by default. When a LeRobot or MBDF dataset contains the cameras named by the bundled dual-arm profile (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), `dual_arm_lerobot_v3` or `dual_arm_mbdf` is applied automatically; other layouts and MCAP recordings use per-episode inference.

<details>
<summary><strong>Offline / multi-machine distribution</strong> · Build a local wheel and sdist</summary>

```bash
bash tools/build_local_release.sh
```

The script writes `dist-local/` (wheel, sdist, and `SHA256SUMS`), verifies the wheel in a disposable virtual environment, and prints the exact `pip install` commands for both the build machine and target machines. Copy the artifacts or the entire `dist-local/` directory to the target machine.

</details>

<details>
<summary><strong>Python API</strong> · Run inspections programmatically</summary>

```python
from pathlib import Path

import audition

report = audition.inspect("/path/to/lerobot_dataset")
print(report.summary["overall_status"])

with Path("qc-report.json").open("w", encoding="utf-8") as output:
    report.write_json(output)
```

Use `audition.discover()` to query the installed inventory and `audition.suggest_profile()` to generate an editable profile dictionary.

</details>

## Operators

The `base` suite contains the 40 checks and execution rules in Appendix A, and the `all` suite adds the 20 specialized checks in Appendix B. Each operator ID is counted once below; available inputs, format, and profile determine which implementation and checks apply. [Full criteria and evidence requirements](docs/world_model_data_quality_specification.en.md#appendix-a-reference-catalog-of-basic-checks-and-execution-rules-informative)

| Area | Checks | Examples |
| :--- | ---: | :--- |
| Data structure and completeness | 11 | Required files and streams, episode grouping, source container readability, and artifact manifests |
| Timelines and synchronization | 9 | Timestamp order, measured sampling rates, time coverage, alignment tolerances, and interior gaps |
| Motion and pose | 9 | Action dimensions, numeric finiteness, pose and rotation validity, displacement limits, and gripper or motion spikes |
| Camera parameters and calibration | 6 | Intrinsic and extrinsic matrices, focal lengths and principal points, declared distortion bounds, and calibration resolution |
| Video and image quality | 10 | Decoded frame counts, crop dimensions, repeated frames, low visibility, brightness, flicker, and color cast |
| Tasks and instructions | 9 | Task text structure, instruction field mappings, and annotation interval order, coverage, and alignment |
| Task execution and sample validity | 1 | Excessive idle intervals at the beginning or end of an episode |
| Configuration and execution prerequisites | 3 | Input locations, format support, configuration references, and runtime settings |
| Use-specific interval selection and audits | 2 | Instruction-based interval exclusion and end-effector 3D position distribution |
| **Total** | **60** | **69 registered implementations across `base` (40) and `all` (60) suites** |

Inspect the installed inventory, including variants, stages, and supported formats:

```bash
audition list
audition list --json
```

### Supported inputs

| Input | Inspection path |
| :--- | :--- |
| LeRobot v2.x / v3.0 | Run source-format checks and convert to MBDF for downstream checks with `lerobot-to-mbdf`. |
| MCAP | Run source-container checks and map supported Foxglove and ROS 2 messages to MBDF with `mcap-to-mbdf`. |
| MBDF | Inspect existing episode files directly, including native layouts with explicit profile bindings. |

Use `--format mbdf` to name an MBDF directory explicitly. [MBDF layout](docs/architecture.md#mbdf)

The base package supports imports, inventory listing, format detection, and torch-free source checks; full inspection requires the `torch` extra. Converted episodes use a temporary cache by default—set `--output-dir` to retain converted episodes or `--cache-dir` to reuse conversions across runs.

## Configuration

### Profiles

- **`--profile auto` (default).** Detects the input format and applies the suite's bundled profile (`dual_arm_lerobot_v3` or `dual_arm_mbdf`) when every dataset contains its declared cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`) and native MBDF signal rules match. These profiles carry device thresholds the data cannot supply, such as `CAM-001` distortion bounds and `FLT-007` displacement limits. Other camera layouts, converted MBDF with LeRobot signal names (e.g., `observation.state`), and MCAP fall back to per-episode inference and mark absent modalities inapplicable. See [autoprofile matching rules](docs/architecture.md#autoprofile-and-inapplicable).
- **`--profile NAME|FILE`.** Explicitly selects a bundled profile (`dual_arm_lerobot_v3`, `dual_arm_mbdf`) or a custom YAML file.
- **`--profile none`.** Disables profiling.

```bash
audition inspect /path/to/lerobot_export --profile dual_arm_lerobot_v3 --report lerobot-qc.json
audition inspect /path/to/mbdf_export --profile dual_arm_mbdf --report mbdf-qc.json
```

The `native_mbdf` section of `dual_arm_mbdf` can derive a 30 Hz state timeline, video presentation timestamps, and 25-channel next-state actions with the final frame repeated; recorded actions and timestamp files take precedence. Inspecting acquisition gaps requires independent timing or source indices. [Dual-arm MBDF profile](src/audition/suites/suite_all/profiles/dual_arm_mbdf.yaml) · [Dual-arm LeRobot v3 profile](src/audition/suites/suite_all/profiles/dual_arm_lerobot_v3.yaml)

### Custom device profiles

For another robot or capture rig, export a starting profile and edit its bindings and thresholds to match your recording contract:

```bash
audition profile /path/to/dataset -o profile.yaml
# Edit profile.yaml, then run the suite with that profile.
audition inspect /path/to/dataset --profile profile.yaml --report qc-report.json
```

A shared export requires consistent inferred bindings across episodes; for mixed inputs, start from a representative episode. Review device-specific declarations such as units, expected stream rates, pose displacement limits (`FLT-007`), and distortion bounds (`CAM-001`):

```yaml
params:
  FLT-007:
    signal: endpose_left
    max_distance: 1.2
```

<details>
<summary><strong>CLI options reference</strong> · All flags for <code>audition inspect</code></summary>

| Option | Behavior |
| :--- | :--- |
| `--suite all\|base` | Select a bundled suite. The default is `all`. |
| `--profile auto\|none\|NAME\|FILE` | `auto` applies the suite's bundled profile when camera and native-signal rules match, and infers bindings otherwise. `none` disables profiling. A name or YAML file selects that profile. |
| `--ops ID …` | Run only the specified operator IDs with default suite parameters. Use separately from `--suite` and named or file-based profiles. |
| `--mode full\|format\|filter` | Run source and downstream checks with conversion (`full`), stop after source checks and conversion (`format`, requires `--output-dir` or `--cache-dir`), or inspect as-is (`filter`). |
| `--format lerobot\|mcap\|mbdf` | Specify the input format explicitly. |
| `--convert-params FILE` | Supply format-keyed converter parameters in YAML or JSON. |
| `--workers N` | Set the number of episode worker processes. |
| `--report FILE` | Save the full JSON report (the parent directory must exist). |
| `--quiet` | Print only the overall status. |

Run `audition inspect --help` for full usage details.

</details>

## Reports

Run a single operator such as timestamp monotonicity (`FMT-010`) on an existing MBDF episode:

```bash
audition inspect /path/to/mbdf_episode --mode filter --ops FMT-010 --report timestamps.json
```

In a four-frame episode with one backward timestamp, the CLI returns exit code `1` and pinpoints the regression at zero-based index `2` on the `state` timeline:

```json
{
  "operator_id": "FMT-010",
  "execution_status": "completed",
  "verification_status": "complete",
  "verdict": "fail",
  "reason_code": "FMT_TIMESTAMP_NON_MONOTONIC",
  "observed": {
    "violations": {
      "state": {
        "backward_positions": [2],
        "backward_count": 1,
        "duplicate_positions": [],
        "duplicate_count": 0
      }
    }
  }
}
```

| Overall status | Meaning | CLI exit code |
| :--- | :--- | ---: |
| `pass` | Required checks in scope were verified and passed. | 0 |
| `warn` | Required checks in scope were verified and findings remain for review. | 0 |
| `fail` | A required check confirmed a defect. | 1 |
| `incomplete` | Required verification is missing or partial, or the inspection did not finish. | 1 |
| `not_evaluated` | There is no applicable assessment to summarize. | 1 |

Unusable arguments or input return exit code `2`. Checks declared inapplicable, unselected samples, and optional checks appear in their own report entries. Missing required evidence (such as absent device thresholds) leaves the run `incomplete`—use the CLI's **why incomplete** summary and the JSON report to locate missing inputs.

Results apply to the configured checks and evidence. Use the specification's acceptance procedure for each training use, including independent review of task semantics and physical consistency. [Inspection and acceptance](docs/world_model_data_quality_specification.en.md#7-inspection-acceptance-and-conformity-assessment)

## Extend and contribute

Third-party packages can register operators, converters, or suites through the `audition.operators`, `audition.converters`, and `audition.suites` Python entry point groups. See the [architecture guide](docs/architecture.md) for pipeline details and plugin contracts.

```bash
python -m pip install -e ".[dev]"
ruff check src tests tools
ruff format --check src tests tools
python tools/check_style.py src tests tools
python tools/check_catalog.py
python -m mypy
pytest -m "not slow"
```

Maintained by the Motubrain Team ([motubrain@shengshu.ai](mailto:motubrain@shengshu.ai)). See the [contribution guide](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), and [security policy](SECURITY.md).

## Citation

If you use **Motubrain-2.0-Audition** or the **World Model Data Quality Specification (`WM-DQ-2026-001`)** in your research, please cite the toolkit and technical report (also available via [CITATION.cff](CITATION.cff)):

```bibtex
@software{motubrain2026audition,
  title   = {Motubrain-2.0-Audition: Data Quality Operators for Embodied AI and World-Action Models},
  author  = {{Motubrain Team}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shengshu-ai/Motubrain-2.0-Audition}
}

@techreport{motubrain2026wam,
  title       = {Motubrain 2.0: An Agentic World Action Model with Aligned and Scaled Data},
  author      = {{Motubrain Team}},
  institution = {Shengshu Technology},
  year        = {2026},
  url         = {https://www.motubrain.com/assets/motubrain-2-tech-report.pdf}
}
```

## License

This repository and its accompanying data quality specification are licensed under [CC BY-NC-SA 4.0](LICENSE) ([legal text](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)). Copyright Shengshu Technology.

**Third-party components.** Third-party software and dependencies are subject to their respective licenses and terms. See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).
