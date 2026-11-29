# Changelog

Significant project changes are recorded here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-26

Initial public release.

### Added

- Release under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0). Commercial use is not permitted.
- Convert LeRobot v2.x / v3.0 and MCAP (Foxglove / ROS 2) to Motubrain Data Format (MBDF), or inspect existing MBDF directories directly.
- Implement 60 automated checks from Appendices A and B of the community specification, with 69 entry points including format-specific variants.
- Provide the `all` and `base` suites. `auto` applies a bundled profile only when the dataset contains every camera that profile names, such as the bundled dual-arm camera layout. A declared MBDF signal list must contain a native signal name, including a recorded `action`, and no LeRobot observation column such as `observation.state`. A missing required signal still selects the profile so the asset check can report it. Otherwise bindings are inferred from the data.
- Provide the `audition` CLI and `audition.inspect()` Python API with structured JSON reports.
- Support third-party operators, converters, and suites registered through entry points.
- Summarize repeated findings once, with the number of affected results, and explain an `incomplete` run in a `why incomplete` section.
