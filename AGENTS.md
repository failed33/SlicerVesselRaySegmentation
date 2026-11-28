# Extension repository

Rules that must be followed:

- less code;
- no unneeded validation;
- idiomatic code;
- performance;
- frameworks over hand-written code;
- no over-engineering;
- fixes made in the owning module;
- one owner per fact;
- critical review of existing code and of reviewer findings.

GitLab is authoritative. Commit and push changes there, then verify publication
and the corresponding GitHub Actions run. Every file and commit here must be
suitable for public release. Keep research, model weights and private deployment
settings outside this repository.

Keep the standard Slicer SDK build in the root CMake project. Free-runner scripted
packaging lives in `tools/packaging/CMakeLists.txt`; both use the module's
`ModuleFiles.cmake`.
Do not describe scripted-package checks as SDK/native build validation.

Run `python3 -m unittest discover -s tests/infrastructure -v` with Python 3.12+,
Git and CMake 3.28+. Module integration tests must also pass in real stable Slicer, nightly
Slicer and SlicerWeb. Do not replace those gates with mocked imports.

Keep build and publication commands under `tools/`, application/package acceptance
under `tests/integration/`, and infrastructure unit tests under
`tests/infrastructure/`. Detailed instructions belong in `docs/build-and-test.md`.
Put downloads, extracted packages, virtual environments and reports under ignored
`build/`. Do not add generated artifacts or one-off proof files to the root.

The root `pyproject.toml` is the uv workspace root: a virtual development-tools
project that owns the single `uv.lock` and the only Ruff and Pyrefly configuration.
Distributions live in `packages/` and `deployment/monai`. Pyrefly checks types;
Ruff checks lint and formatting; Import Linter checks package boundaries. All are
required by `Python quality` CI.
`uv sync` installs only the tools; the workspace environment documented in
`docs/build-and-test.md` adds every distribution for type checks and tests.
