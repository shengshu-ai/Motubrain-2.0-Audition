# Architecture

Design notes for the public distribution **`ss-audition`** (Python import package `audition`). User documentation lives in the root [README](../README.md); the community quality catalog is [the data quality specification](world_model_data_quality_specification.en.md). See the README for installation.

## MBDF

Motubrain Data Format (MBDF) is the unified episode layout used by the readers, converters, and post-conversion checks. Inspect an episode directory with format detection or `--format mbdf`.

| Surface | Name |
| --- | --- |
| CLI and Python format argument | `mbdf` |
| View import | `audition.formats.mbdf.MbdfView` |
| Native MBDF settings | `native_mbdf` section inside profile `dual_arm_mbdf` |
| Built-in converter IDs | `lerobot-to-mbdf` and `mcap-to-mbdf` |
| Format-keyed bindings and format-specific variants | `mbdf` |
| Report JSON | `mbdf_uri` and `mbdf_schema_version` |

Reports use schema 3.0. Resume and conversion cache keys incorporate format and converter identity.

## Pipeline at a glance

```mermaid
flowchart LR
  src[Source: LeRobot / MCAP / MBDF]
  detect[Format detect]
  plan[Suite plan + profile]
  chain[Responsibility chain]
  report[RunReport JSON]

  src --> detect --> plan --> chain --> report
  plan -. auto .-> ap[autoprofile]
  ap -->|params + inapplicable| plan
```

`audition.inspect(path)` (CLI: `audition inspect`) detects the format, loads a suite (`all` by default), applies a profile (`auto` by default), then runs one responsibility chain per episode (plus run-scope and dataset-scope handlers).

Modes:

| Mode | Behavior |
| --- | --- |
| `full` | Pre-convert checks → convert to MBDF → post-convert checks |
| `format` | Source checks, conversion, and conversion audits. Filter-stage episode and dataset checks are recorded as `not_applicable` for a later `filter` run |
| `filter` | Evaluate the input as-is (no converter) |

`format` requires `--output-dir` or `--cache-dir`, so the converted episodes stay available for that later run. It rejects an input that is already MBDF; inspect that input with `filter`.

## LeRobot source metadata

The converter reads video dimensions from each video feature in `meta/info.json`.
For datasets with named camera fields in the episode metadata, it also reads
pinhole parameters in the declared parameter order and the camera-to-parent
extrinsic matrix. Camera overrides in `convert_params.calibration` take priority.
The report records the capture and calibration image sizes separately. An assumed
calibration size after resizing is a review finding in EXT-062.

Named joint, gripper and end-effector components in observation vectors are
exposed as additional signals while the original vectors are retained. A pose
stored as xyz and two rotation columns is checked in its native 6D rotation
layout. Physical units and device limits require source or profile declarations.

The LeRobot converter retains source episode fields listed in
`episode_metadata_keys` under `meta.json`'s `_custom_meta` object. By default it
preserves `rig_id` when present.

The converter reads leveled `instruction_segments` from episode metadata.
For v3 episodes without inline segments, it reads the interval tables named
in `subtask_annotation.index_tables`: `task_index_medium`, `task_index_fine`,
and `subtask_index` as the fine table. Each table is filtered by
`episode_index`. `end_frame_inclusive` decides whether the source end frame
is already inclusive. Gaps and overlaps are preserved. Published level names
are `coarse_en`, `medium_en`, and `fine_en`; a source name that already names
a language or another level is kept. The default level is copied to
`sub_instructions`. When a default level is declared, that level is also
written to `segments.json` as half-open intervals `[start, end)`, which
FMT-005 checks. FMT-025–027 and FMT-029–032 each apply one check to every
level named in `instruction_keys`. With `profile=auto`, those keys are the
levels recorded on the converted episode. When `instruction_keys` is absent,
the checks read only `sub_instructions`. Ordinary LeRobot datasets still
derive instruction text and `coarse_en` slices from runs of equal
`task_index`. Body-part atomic actions can overlap and are outside this
single-axis check.

## Per-target quality gates for plugins

Aggregate plugins can call `audition.quality.target_gates.target_gate_report(ctx, params, items)` from their evaluation method. Each item pairs an upstream instance ID with its operator report. In `params["targets"]`, name the training target, its timeline and its maximum invalid-duration ratio or consecutive invalid duration. Declare the time support of each sample and any mapping between clocks so the helper can project defect masks onto the target timeline.

The returned report includes a verdict for each target in `observed["targets"]`. Missing mask sources or time support produce an unverified or partial result. The helper is available to plugins independently of the bundled suite.

## Singleton plugin registry

Operators, converters and suites are discovered through entry points:

- `audition.operators`
- `audition.converters`
- `audition.suites`

`PluginRegistry` in `src/audition/quality/registry.py` is a **process-wide singleton**. The first construction wins; later `PluginRegistry()` / `PluginRegistry.instance()` return the same object. Metadata is cached per entry-point group so each plugin module is imported once. Suites are not cached the same way, because each run may customize a mutable plan copy.

```mermaid
classDiagram
  class PluginRegistry {
    -_instance
    +instance()
    +operators()
    +converters()
    +suites()
    +refresh()
  }
  PluginRegistry --> OperatorInfo
  PluginRegistry --> ConverterInfo
  PluginRegistry --> SuiteBundle
```

Which checks **run** is decided by the inspection plan, not by the registry. The registry only answers what is installed.

## Chain of responsibility

`src/audition/quality/chain.py` builds a linked list of `Handler`s. Every handler does its work (or records why it skipped), then **always** forwards to `next_handler`. A failed check does not cut off later handlers; exceptions inside a handler are contained so each planned instance still gets exactly one result.

Episode chain (simplified):

```mermaid
flowchart TD
  pre[pre_convert operators]
  conv[ConversionHandler]
  post[post_convert operators]
  agg[aggregate operators]
  map[DatasetMapHandler]

  pre --> conv --> post --> agg --> map
```

Gates on `OperatorHandler` include profile **`inapplicable`**, data-kind mismatch, missing assets / capabilities, and the fail-fast circuit breaker. A failing `pre_convert` check sets `circuit_broken`. Conversion is then skipped, and any later operator that reads the converted view is recorded as `skipped`. An aggregate operator that does not read that view still runs and can summarize the episode.

## Autoprofile and inapplicable

Suite plans refer to generic names (`cam_high`, `endpose_left`). A **profile** binds those names to a concrete dataset, may adjust parameters and sampling, and may mark checks inapplicable — but **must not remove** suite entries.

`profile="auto"` first looks for a bundled profile in `Runner._apply_bundled_profile` and `profile.dataset_matches_profile`. When the suite has exactly one profile whose `input.source_format` is the detected format and every dataset or episode contains the cameras that profile names, that profile is applied and per-episode inference does not run. Cameras are read from metadata, video filenames, or `camera.pt`. An MBDF episode that declares `signals` matches when the list contains any native signal name from the profile, including a recorded `action`, and no LeRobot observation column such as `observation.state`. A native list that omits a required signal still matches, so `FLT-001` can report the missing asset. Episodes that omit `signals` keep the camera match. The bundled `all` suite therefore selects `dual_arm_lerobot_v3` or `dual_arm_mbdf` only for data that has `cam_high`, `cam_left_wrist`, and `cam_right_wrist`. A converted LeRobot episode keeps source signal names such as `observation.state`, so it does not take `dual_arm_mbdf`. A different camera layout, or a format with no such profile such as MCAP, keeps per-episode inference: `inspect` and `suggest_profile` inventory the converted MBDF view through `audition.quality.autoprofile`.

When no bundled profile was selected, `inspect` runs the `pre_convert` operators on the suite plan first. After that episode is converted, autoprofile opens its MBDF view and rebinds only the remaining `post_convert` and aggregate operators:

1. Inventory signals, videos, calibrations, timelines, and instruction or task metadata.
2. Fill those operators' `params` through the registered binding rules.
3. Put checks whose required modality is absent into `inapplicable` with a reason string.

Parameters passed to `inspect` override the derived values. `pre_convert` operators are not rebound from the converted view.

`suggest_profile` and `audition profile` do not run source checks. They convert each episode, inventory the MBDF view, and export one profile only when every episode yields the same bindings.

`apply_profile` copies those reasons onto planned instances. The chain’s `_gate_inapplicable` then emits `execution_status="not_applicable"` without treating the row as a data defect.

```mermaid
sequenceDiagram
  participant Insp as inspect
  participant Chain as episode chain
  participant Auto as autoprofile
  participant Op as post_convert OperatorHandler

  Insp->>Chain: pre_convert, then convert
  Chain->>Auto: inventory converted MBDF view
  Auto-->>Chain: params + inapplicable
  Chain->>Op: rebound PlannedOperator
  Op-->>Op: not_applicable when marked
```

Each episode row records its resolved parameters and any inapplicability reason.

`--profile none` disables profiling. A YAML path or a suite profile name selects a hand-written profile. `audition profile PATH` writes the shared export from `suggest_profile`.

## Converter strategies

### LeRobot layouts

`src/audition/converters/lerobot/layout.py` uses the **Strategy** pattern for on-disk layouts:

| Generation | Layout traits |
| --- | --- |
| v2.x | One Parquet + one video file per episode; `meta/episodes.jsonl`, `meta/tasks.jsonl` |
| v3.0 | Shared Parquet/video files; per-episode spans in `meta/episodes/…`; `meta/tasks.parquet` |

`open_layout` reads `meta/info.json` and returns the matching `DatasetLayout`. The rest of the converter only talks to that interface.

### MCAP schema handlers

`src/audition/converters/mcap/handlers.py` registers one `StreamHandler` class per schema name (Foxglove and ROS2). Examples: compressed image/video → MP4 without re-encode; camera info → intrinsics; TF → pose signals; everything else → structural numeric extraction. Adding a schema means registering another handler class, not forking the reader loop.

## Public surfaces

| Surface | Location |
| --- | --- |
| Library API | `audition.inspect`, `suggest_profile`, `discover` (`quality/api.py`) |
| CLI | `audition.cli:main` → `inspect` / `profile` / `list` |
| Catalog | root `catalog.yaml` (60 operator ids; variants may share an id) |
| Suites | entry points `all`, `base` under `audition.suites` |

Do not invent CLI flags beyond those in `cli.py`. Prefer reading `audition inspect -h` after install.
