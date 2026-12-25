# Changelog

## 0.1.0

The first release on crates.io.

The library was called Piper before, and was used from Git. To move a project over from it:

- The crate `piper` is `pipefitter`, and `Piper` in every type name is `Pipefitter`: `Pipefitter`, `PipefitterConfig`, `PipefitterError` and so on. `piper-macros` is `pipefitter-macros`.
- The feature `feeder` is `flowline`, `feeder_link` is `flowline_link`, and `FeederLinkConfig` is `FlowlineLinkConfig`.
- Threads are named `pipe-worker-N`, `pipe-supervisor` and so on, which is also how `source_name()` shows them. Linux keeps 15 characters of a thread's name, so a longer prefix would hide the number.
- Telemetry logs begin with `# pipefitter-telemetry-log-v2`. `TelemetryLog` and `tools/csv-viewer.html` read logs with the old first line as well.
- The addresses `github.com/alexipeck/piper` and `github.com/alexipeck/feeder` lead to the renamed repositories, so a project pinned to a commit keeps building.

What changed between commits before this release is in [docs/changes-before-0.1.md](docs/changes-before-0.1.md).
