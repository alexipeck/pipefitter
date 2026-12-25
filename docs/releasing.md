# Releasing

A version on crates.io is permanent: it can be yanked, but not replaced or deleted, and the name stays taken. Release from a clean `master` with green CI.

1. **Flowline**, if it changed: `cargo publish` in its repository. Then set its version and revision in Pipefitter's `Cargo.toml`.
2. Set the version in `Cargo.toml` and `pipefitter-macros/Cargo.toml`, and in the `pipefitter-macros` dependency, which asks for exactly that version. Update `CHANGELOG.md`.
3. `cargo publish -p pipefitter-macros`
4. `cargo publish -p pipefitter`
5. `git tag v<version>` and push the tag.

Each `cargo publish` can be tried first with `--dry-run`. The order matters: crates.io refuses a crate whose dependencies it does not have, and so does the trial run.
