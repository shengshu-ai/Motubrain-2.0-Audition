# Security Policy

## Supported versions

Security fixes are released for the latest minor version only.

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a vulnerability

Please **do not** open a public issue for security problems.

Send your report to the Motubrain Team at [motubrain@shengshu.ai](mailto:motubrain@shengshu.ai) and include the following details.

- a description of the issue and its impact,
- steps or a minimal input to reproduce it,
- the affected version and environment.

We aim to acknowledge reports within 3 business days and to share a fix or
mitigation plan within 30 days. We will credit reporters in the release notes
unless you ask us not to.

## Scope

ss-audition reads untrusted dataset files (Parquet, MCAP, video, JSON/YAML).
Crashes, hangs, excessive resource use or code execution triggered by a
crafted input are in scope.
