# CI build and validation

## Scripted modules and native modules

Slicer loads Python scripted modules directly. Building their delivery package
copies their declared scripts and resources to Slicer's module layout. The
application's own Python interpreter executes them. A C++ module must first be
compiled and linked against a matching Slicer developer build tree; the downloaded
desktop application does not contain that SDK.

The root `CMakeLists.txt` and module `CMakeLists.txt` follow Slicer's normal
extension build. With a matching developer build tree:

```sh
cmake -S . -B build/sdk -DSlicer_DIR=/path/to/Slicer-build -DBUILD_TESTING=ON
cmake --build build/sdk
ctest --test-dir build/sdk --output-on-failure
cmake --build build/sdk --target package
```

The free-runner jobs use a separate, scripted-only CMake/CPack project in `tools/packaging/`.
Both builds read `VesselRaySegmentation/ModuleFiles.cmake`, so file selection
does not drift between their packaging rules. The CI project compiles Python
bytecode as a syntax check, packages the scripts, resources and license, then
extracts the archive for application tests. Bytecode is omitted from the archive
because the target applications can have different Python versions.

This is a real scripted archive build, but it does not exercise the root
`find_package(Slicer)` configuration, Slicer CPack metadata or native compilation.
The archives are CI artifacts, not catalog-ready extension releases. Slicer's
extension build infrastructure must validate the standard SDK build and produce
the platform packages when the extension is submitted. The retired VPT C++ application is not included in this build.

## What the jobs prove

- Desktop stable and nightly use current official Linux application packages,
  not mocked Slicer imports. They import the extracted module, construct its
  four-stage widget, and exercise real MRML volumes, segmentations and curves.
- SlicerWeb uses the current `runtime-latest` wheels from
  `lassoan/slicerweb-app`. The runtime's `build-info.json` selects the matching
  `lassoan/SlicerWeb` source commit. Its wheel builder packages the CMake install
  tree. Chrome installs that wheel and runs the same MRML/module checks.
- Backend application jobs also start a temporary native MONAI Label endpoint.
  The actual widget discovers models, uploads one CT, runs input-dependent ARG,
  filters and trims a separate segmentation, submits a manual curve to ModelO,
  edits that curve and verifies the changed mask. They close a scene during a
  pending response and reject stale result imports. Browser requests cross the
  real fetch/CORS boundary. Endpoint dependencies live in a separate test
  environment and are not installed in Slicer or Pyodide.
  The synthetic tasks run through the production process executor and native
  inference route. A server-side barrier holds completion while the test checks
  request activity and locked controls. Playwright also checks that feedback in the DOM.
- Automatic VMTK extraction is checked when VMTK is installed, including endpoint
  coverage. Where SlicerVMTK's ExtractCenterline is installed too, each surface's
  network must equal the one its logic computes. Otherwise the test verifies an
  explicit unavailable state; manual/imported editable Markups remain supported.
  SlicerWeb currently does not bundle VMTK.
- The workflow library also runs in a host with only the `slicer-core`, `vtk` and
  `vmtk` wheels: no Qt, no CTK, no SimpleITK and no Slicer module system. In a bare
  MRML scene it imports ARG from the native endpoint, copies and filters the
  segment, extracts VMTK centerlines and submits them to ModelO, with requests
  scheduled on an asyncio loop. Import Linter keeps its logic, transport, task and
  vessel modules free of Qt, CTK and the module's user interface.
- Local infrastructure tests use real temporary Git repositories to check
  publication rules, and CMake/CPack to check archive contents and source bytes.

Tests must complete with a successful process status. Exceptions, startup errors
and timeouts fail the job. Each target has an independent job; a failed nightly
does not prevent stable or browser results from being collected.

## Free runner setup

GitLab gates publication with the fast production checks and the acceptance jobs
in `.gitlab/acceptance.yml`. Acceptance runs for production/CI changes in branch
and merge-request pipelines, and always on default-branch and tag pipelines.
Cheap checks must pass before the native, WASM and container builds start.
The native and WASM producers then run independently. Their artifacts feed two
desktop matrix jobs and one browser job through explicit `needs` dependencies.
Those three jobs cover the scripted application checks as well as compiled
inference, so GitLab does not launch another copy of the basic application matrix.
All acceptance jobs are required by `publish:github`.

The jobs use Ubuntu 24.04. Shader and numerical-wheel checks use the general
`linux, amd64` pool; memory-intensive jobs use `linux, large, amd64` runners.
Native/WASM builds use three compiler workers and a two-hour build limit.
GitHub retains two compiler workers.
Container acceptance uses the
runner's existing Unix-socket Docker-in-Docker service. Its temporary bind mounts
remain under the shared project directory; `VRS_CONTAINER_HOST=docker` selects
the service network address without changing installed-wheel HTTP acceptance.
Both platforms invoke the same scripts under `tools/ci/`.
The BuildKit builder shares the job-local DinD network so private registry DNS
works on both executors. Cache export failures are nonfatal; image builds and
HTTP acceptance remain required. The optional `acceptance:packages:manual` job
repeats the package gate with a selected `CONTAINER_RUNNER_TAG` (default `large`)
when checking a different executor. It can start independently of the automatic
pipeline's prerequisites. Set the runner-tag variable when creating a web/API
pipeline; variables supplied when playing a manual job do not reselect its runner.

Every job installs the pinned mise and only the tools it needs from `mise.lock`
with `mise install --locked` (see [Tools](#tools)); GitLab caches those installs by
`mise.toml` and `mise.lock`, and GitHub's `jdx/mise-action` caches them by the same
files. GitLab caches uv dependencies by lockfile and job role, and compiler results by
platform and pinned runtime/toolchain. Native and WASM compiler caches are
separate and bounded to 2 GiB each. Emscripten system libraries and npm downloads
are cached alongside the corresponding build. No virtual environment, application
download, CMake build tree or test result is restored from cache. Builds and tests
still run after every restore. GitLab retains its protected/unprotected cache
separation, with pipeline source and ref-protection state also present in keys.
Python caches are pruned with `uv cache prune --ci` before upload.
The cache and environment share the job filesystem so uv can link dependencies
instead of copying them. GitLab uses Fastzip's fastest archive mode and reports
transfer progress. Short acceptance jobs allow twenty minutes, including
Kubernetes startup and cache restoration.

Native and desktop CI use Mesa's Lavapipe software Vulkan driver explicitly,
through `VK_DRIVER_FILES`, and require a software adapter in the resulting
report. Allowing software adapters alone does not select one when a runner
exposes a physical GPU. This baseline tests packaging and numerical integration;
physical GPU acceptance remains a separate run with an explicit adapter check.

BuildKit exports multi-stage container layers to the project's existing registry,
using branch-specific `ci-cache-*` tags and the default branch as a read fallback.
The extension project's daily registry cleanup removes matching tags older than
seven days, keeps the newest tag per image and preserves `ci-cache-main`.
Regular image tags are outside that cleanup policy.
Authentication uses the native CI registry credentials. The private/public trust
bundle is passed to the isolated BuildKit builder when the runner supplies one.
Final acceptance images stay in the job-local daemon. Compiled native/WASM
bundles are pipeline artifacts, retained for one day; reports remain for one week.

Heavy GitHub workflows run on public pull requests, version tags, manual dispatch
and once each Sunday. Extension CI starts at 04:27 UTC and Backend CI at 04:57 UTC.
Main publication pushes run the cheap Python quality workflow. GitHub restores
dependency caches and compiler caches bounded to 1 GiB per producer; it does not
need access to the private GitLab runners or registry.

The public repository uses `ubuntu-24.04` standard runners, read-only workflow
permissions and no repository secrets. GitHub provides standard hosted runner
minutes free for public repositories. Storage has a separate allowance, so retain
extension artifacts and reports for seven days. The private desktop runtime is
retained for one day and passed between jobs once, rather than uploaded again in
each application archive. These jobs do not
upload Slicer applications, the web application bundle or upstream runtime wheels
as artifacts. No larger runners, private GitLab runner access or hosted GPU is needed
for these tests. Chrome and native Vulkan can use explicitly reported software
GPU adapters.

The GitLab publication job pushes ordinary commits using the repository deploy
key, which triggers GitHub's Python quality workflow for matching paths. Direct pull requests can also be tested
on GitHub. Accepted source changes still belong in the authoritative GitLab
repository. GitHub CI has no permission to publish source changes or releases.

Publication is one-way from GitLab to GitHub. Make routine changes in GitLab,
including changes to `.github/workflows/`; publication carries those workflow
files to GitHub with the rest of the source. Extension CI also runs weekly on
Sunday at 04:27 UTC to check upstream stable, nightly and browser runtimes.

For contributions made on GitHub, fetch the contributor's branch and merge its
commits into a branch based on GitLab `main`. Open a GitLab merge request and run
the same checks before merging. If changes have already reached GitHub `main`,
merge that public history into GitLab so the next publication can fast-forward.
There is no automatic reverse synchronization. Preserve public commits rather
than force-pushing over them. Update the private parent's gitlink separately
after selecting the extension revision it should use.

## Run locally

### Tools

`mise.toml` pins the standalone developer and CI tools. `mise.lock` records the
download URL and SHA-256 checksum of each for Linux x86-64, Linux ARM64 and macOS
ARM64 (`lockfile_platforms`); `mise install` verifies every download against it.
Install mise 2026.11.4 or newer, because older releases cannot read this lockfile
format. Then, once per checkout:

```sh
mise trust
mise install --locked
```

Run the commands below in a shell where `mise activate` is loaded, or prefix them
with `mise exec --`. Shader generation needs the real compiler directory on `PATH`,
which both provide; mise shims do not.

| Tool | Owner | Reason |
| --- | --- | --- |
| uv, CMake, Ninja, ccache, Node.js, ShellCheck, Slang compiler | `mise.toml` | Standalone release binaries that must match locally, in CI and on clusters |
| Python interpreters | uv (`requires-python`, `uv python`) | The workspace selects its interpreter; mise pins only the `uv` binary |
| Ruff, Pyrefly, Import Linter, pytest and other Python tools | `uv.lock` | Resolved with the workspace |
| Dawn, ONNX Runtime, their patches and the Emscripten SDK | `packages/vessel-gpu/native/pins.cmake`, `packages/vessel-gpu/wasm/toolchain.json` | Fetched or built from pinned commits |
| Compilers, Make, Git, wget, Vulkan/Mesa, Xvfb, GUI libraries, Docker | apt (`tools/ci/bootstrap.sh`, workflow steps) | System packages tied to the OS image |
| uv and CMake inside images | `deployment/monai/Dockerfile.workers` | Container builds pin their own build tools |

To change a tool, edit its version in `mise.toml`, run `mise lock` to record all
three platforms, run `mise install --locked` and commit both files. A Slang update
also changes `VERSION` in `tools/packaging/compile_shaders.py` and regenerates the
shaders.

### Python quality

`Python quality` runs required Pyrefly type checks separately from Ruff linting
and formatting. The root virtual development project is the uv workspace root.
It pins Pyrefly 0.55.0 and Ruff 0.15.6 and holds their only configuration; it is
not an installable extension or runtime dependency. `uv sync` installs only these
tools. The workspace environment adds `vessel-rays`, `vessel-calcium-cleanup`,
`vessel-gpu`, `vessel-inference` and the MONAI service as editable installs from the one lockfile:

```sh
uv sync --frozen
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv sync --frozen --all-packages --all-extras --group native --group test
uv run --frozen pyrefly check
uv run --frozen lint-imports
.venv/bin/python -m pytest -q --benchmark-disable packages/vessel-rays/tests packages/vessel-calcium-cleanup/tests packages/vessel-gpu/tests packages/vessel-inference/tests
.venv/bin/python -m pytest -q deployment/monai/tests
```

The Pyrefly configuration covers the distributions, the Slicer module,
packaging/publication tools and infrastructure/integration tests. It explicitly
permits missing host modules supplied by Slicer, SlicerVMTK and Pyodide; real
application tests still validate those APIs. The root `pyproject.toml` declares
the service's CUDA groups in conflict with every name of an extra or group that
installs CPU ONNX Runtime. uv rejects a request by those names in every workspace
package, so one entry per name covers the service, `vessel-inference` and `vessel-gpu`.
The CUDA groups are excluded from this environment
and selected only with `--package monai-label-service --group ...`.
No type-error categories are disabled to pass these gates. Import Linter contracts
in the root `pyproject.toml` layer the distributions (`vessel_rays` below the GPU
runtimes and `vessel_calcium_cleanup`, below model inference, below the service) and keep the service's
adapters, tasks and schemas separated. ARG and TA36 share the image workflow and `nnunet_onnx`. ModelO and ModelP
share the ray-patch workflow and `ray_patch_inference`. Each task owns its predictor. The AST
and subprocess boundary tests
additionally pin each package's third-party allow-list and lazy imports.

Infrastructure tests:

```sh
python3 -m unittest discover -s tests/infrastructure -v
```

Scripted archive:

```sh
python3 tools/packaging/build_scripted.py --slicer-version 5.13 --output build/package
```

For a downloaded desktop Slicer, replace the version and launcher path below with
those of that application. Linux needs its normal GUI libraries and Xvfb:

```sh
export PACKAGE_ROOT="$PWD/build/package/unpacked"
export TEST_REPORT="$PWD/build/package/desktop.json"
xvfb-run -a /path/to/Slicer --no-splash --no-main-window --testing \
  --additional-module-paths "$PACKAGE_ROOT/lib/Slicer-5.13/qt-scripted-modules" \
  --python-script "$PWD/tests/integration/slicer/desktop.py"
```

Acceptance installs the module's declared requirements through Slicer's Python
launcher. If that launcher is unavailable, install them into an isolated directory
on Slicer's Python path and set `VRS_TEST_PREINSTALLED_REQUIREMENTS=1`. The harness
validates their installed versions and records this setup in the report.

Browser tests need Python 3.12+, Make, Git, Chrome and the mise tools:

```sh
python3 tools/runtimes/prepare_slicerweb.py --output build/web-runtime
# Use slicer_version printed above; the published runtime currently supplies it.
python3 tools/packaging/build_scripted.py --slicer-version 5.13 --output build/web-package
python3 tools/packaging/build_slicerweb.py --source build/web-runtime/SlicerWeb \
  --slicer-version 5.13 --build build/web-package
export SLICERWEB_WHEELS="$PWD/build/web-runtime/wheels"
export SLICERWEB_EXTENSIONS="$PWD/build/web-package/wheels"
(cd build/web-runtime/SlicerWeb/web && npm ci && npm run build:app)
node tests/integration/slicer/slicerweb.mjs build/web-runtime/SlicerWeb build/web-package
```

## Application workflow acceptance

The shipped module implements endpoint setup, ARG inference, editable centerlines
and ModelO inference. Its "Vessel islands" Segment Editor effect removes islands
below a minimum voxel size; trimming uses the host's Segment Editor.

Pure geometry/transport tests live in `VesselRaySegmentation/Testing/Python`.
Native response decoding is checked there with binary payloads and malformed
responses. Real socket tests hold inference behind a server barrier and verify
that the request stays pending without endpoint polling. Service tests cover
SSE counts, disconnect/reconnection, cancellation, terminal errors and cleanup.
Keep these checks at their
owning seams rather than repeating every failure scenario in the GUI matrix.
MIME fixtures use HTTPX's encoder. Event validation and ordering tests consume
typed events without HTTP or Qt; the HTTP test holds the real worker behind an
explicit release barrier instead of asserting response timing.
Run them with the installed Label test environment to include real HTTP tests:

```sh
uv sync --frozen --all-packages --all-extras
VRS_TEST_ENDPOINT_PYTHON="$PWD/.venv/bin/python" \
  .venv/bin/python -m pytest -q VesselRaySegmentation/Testing/Python
```

The library acceptance without Qt runs the same endpoint:

```sh
bash tools/ci/mrml.sh
```

Set the same `VRS_TEST_ENDPOINT_PYTHON` for the desktop command above. For browser
acceptance, add `--endpoint-python "$PWD/.venv/bin/python"` to
`slicerweb.mjs`. Reports distinguish MRML tests, automatic VMTK availability,
synthetic endpoint workflow and compiled inference runtime acceptance.

These synthetic checks prove geometry, transport and application integration.
Real model weights and inference environments require separate provisioning;
patient-level segmentation quality and target hardware acceptance remain separate
release gates. Scripted packaging does not establish a catalog-ready SDK build.

## Upstream references

- [Slicer extension build and testing requirements](https://slicer.readthedocs.io/en/latest/developer_guide/extensions.html)
- [Slicer Ubuntu runtime prerequisites](https://slicer.readthedocs.io/en/latest/user_guide/getting_started.html#ubuntu-24-04-noble-numbat)
- [Slicer extension and scripted-module templates](https://github.com/Slicer/Slicer/tree/main/Utilities/Templates)
- [SlicerWeb extension packaging](https://github.com/lassoan/SlicerWeb/blob/main/docs/extensions.md)
- [SlicerWeb runtime publication](https://github.com/lassoan/SlicerWeb#building)
- [GitHub Actions billing and public repositories](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

## Backend validation

`backend-ci.yml` runs independently from the stable/nightly/SlicerWeb application checks.
It builds wheel and source distributions for all workspace distributions using the
uv pinned in `mise.toml`. A fresh dependency environment comes from the workspace
lockfile; built wheels replace source-built packages before acceptance. `python -I` and package
origin assertions reject accidental source imports. Tests start the installed
`asgi:app`, use a temporary MLflow registry and execute an input-dependent ONNX
fixture in both direct and process modes through real HTTP. Container acceptance
also checks that the ARG worker has no Torch or nnU-Net installation.

The native job compiles Linux x86-64, bundles the CMake install tree with upstream
licenses and a platform/hash manifest, and tests shared-buffer execution after ZIP
extraction. Software Vulkan validates native integration on a free hosted runner.
Hardware acceptance still requires the selected real model and actual target GPU.
Current macOS local checks use the previously built matching asset set; they do
not claim a fresh macOS native build from this workflow. Windows and Linux ARM64
native builds are configured in CMake but are not part of this first CI slice.

The desktop job also builds an isolated Python 3.12.15 environment with locked
`arg` and `model-o` extras. The bundle contains no Torch, nnU-Net, MONAI Label,
MLflow or Kubernetes installation. ONNX remains necessary for ModelO graph
preparation; SimpleITK remains necessary for native image I/O. The ORT core is
the upstream 1.30.0 Python wheel. The source build compiles the patched WebGPU
provider and Dawn bridge, not a replacement core wheel.

The WASM job compiles that patched C++ WebGPU provider using Emscripten 4.0.23,
SIMD and Asyncify. It builds matching JavaScript bindings from the same checkout,
bundles upstream notices and records source, patch, toolchain and file hashes.
It uses the exact canonical Dawn commit with ORT's required Dawn patches. This
build is independent of SlicerWeb's prebuilt application runtime.

Both runtime jobs package their payload through `RuntimeFiles.cmake`, shared
with the standard Slicer SDK build. Desktop stable/nightly tests launch the
extracted private Python worker. SlicerWeb tests install the extension wheel in
both main and job-worker Pyodide contexts, verify the installed payload hashes,
and invoke the compiled provider from a Python job. Pyodide supplies NumPy/SciPy;
it does not install native ORT or desktop dependencies.

Runtime acceptance executes shared Python ModelO preparation and four synthetic
ConvTranspose3D models: both ARG kernel forms in FP32 and FP16. WGSL produces
changed input buffers, ORT consumes them and writes caller-owned GPU outputs,
and WGSL consumes those outputs. Each case runs three iterations across two
session lifecycles with CPU fallback disabled. The caller submits the chain
without input uploads or intermediate completion waits and performs one final
readback. Those counters observe caller operations; they do not measure internal
ORT/provider synchronization. FP16 is
reported as skipped if the device lacks `shader-f16`; use `--require-f16` for
hardware acceptance. This proves the runtime boundary, not full ModelO/ARG model
parity, clinical accuracy, the complete workflow or a catalog-ready SDK release.

Build a desktop package after compiling and bundling native assets:

```sh
uv build packages/vessel-rays --out-dir build/backend/dist
uv build packages/vessel-gpu --out-dir build/backend/dist
uv build packages/vessel-inference --out-dir build/backend/dist
python tools/packaging/bundle_desktop.py --native-archive build/backend/native/dawn-ort-linux-x86_64.zip \
  --wheel build/backend/dist/vessel_rays-0.1.0-py3-none-any.whl \
  --wheel build/backend/dist/vessel_gpu-0.1.0-py3-none-any.whl \
  --wheel build/backend/dist/vessel_inference-0.1.0-py3-none-any.whl --output build/desktop-runtime
python tools/packaging/build_scripted.py --slicer-version 5.10 \
  --inference-wheel build/backend/dist/vessel_rays-0.1.0-py3-none-any.whl \
  --inference-wheel build/backend/dist/vessel_gpu-0.1.0-py3-none-any.whl \
  --inference-wheel build/backend/dist/vessel_inference-0.1.0-py3-none-any.whl \
  --desktop-runtime build/desktop-runtime/desktop-linux-x86_64 --output build/desktop-package
build/desktop-runtime/desktop-linux-x86_64/python/bin/python3 tests/integration/runtime/fixtures.py --output build/runtime-fixtures
```

Use the desktop command above with `VRS_RUNTIME_FIXTURES="$PWD/build/runtime-fixtures"`.
Software-only hosts also need `VRS_RUNTIME_ALLOW_SOFTWARE=1` and
`ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER=1`. Select the native archive and bundle
directory for the current platform; use the downloaded Slicer's reported version.

For browser acceptance, build the [WASM component](../packages/vessel-gpu/wasm/README.md),
then add the three `--inference-wheel` arguments and `--wasm-runtime build/wasm/dist`
to the scripted packaging command above.
After creating the SlicerWeb wheel and building its web app, invoke:

```sh
node tests/integration/slicer/slicerweb.mjs build/web-runtime/SlicerWeb build/web-package \
  --fixtures build/runtime-fixtures --allow-software
```

The separate shared-Python matrix accepts installed wheels on Python 3.12 and
3.14 with only NumPy/SciPy. The workspace lockfile remains scoped to Python 3.12
because the Label dependency set requires NumPy below 2, while newer Python
versions need newer numerical wheels. Generated WGSL/reflection resources are packaged from the typed Slang sources;
the compiler and SlangPy are not runtime dependencies.

Artifacts expire after seven days. Containers are built and tested locally on the
runner; this workflow does not publish registry images or create a release.

## Slang shader feasibility

Investigated on 2026-10-12. SlangPy 0.43.1 bundles Slang 2026.12, but its macOS
ARM64 wheel sets `SLANG_RHI_ENABLE_WGPU=0`; requesting a WebGPU device failed.
The inspected [upstream build configuration](https://github.com/shader-slang/slangpy/blob/ce68ef8d2079769d29c4234290ca326ff301ea8e/external/CMakeLists.txt)
also disables that backend explicitly, so a source build needs a configuration
change before testing WebGPU.

The [j8asic fork and upstream PR #787](https://github.com/shader-slang/slangpy/pull/787)
add browser WebGPU support to the C++ SGL library. At inspected revision
`d5fa8c5ccb88db86bab9012a28ad8cb4f6b292b7`, its Emscripten configuration explicitly
rejects `SGL_BUILD_PYTHON=ON`. It does not supply the SlangPy Python extension
needed by a SlicerWeb Pyodide worker. Its browser device tests are also separate
from its Node.js CI tests, which skip GPU devices.

[SlangPy PR #1090](https://github.com/shader-slang/slangpy/pull/1090) added native
buffer imports after the inspected wheel release. However, the inspected
[Slang-RHI WebGPU device implementation](https://github.com/shader-slang/slang-rhi/blob/242091b9bee857c46b1a70415afc35f2879853e4/src/wgpu/wgpu-device.cpp)
creates a new device, does not adopt `existingDeviceHandles`, and returns
`SLANG_E_NOT_IMPLEMENTED` for device-handle export. Its native backend loads a
separate Dawn library beside Slang-RHI. Runtime integration would therefore need
device interop changes, matching Dawn headers/library, and Python/Pyodide
packaging work. Importing a buffer handle cannot make a buffer usable on another
device.

The production migration uses typed `.slang` source compiled before packaging
into WGSL plus reflected resource bindings. Python keeps orchestration; the
existing native Dawn host and browser WebGPU host keep device and buffer
ownership. The compiler is a build dependency. SlangPy and Slang-RHI are not
required in the installed application. WebGPU still consumes generated WGSL;
the migration removes hand-written shader strings and derives binding metadata
from the compiler. [SlangWebGPU](https://github.com/eliemichel/SlangWebGPU) provides
an existing native/browser example of Slang compilation and reflected bindings.

A local feasibility probe compiled typed producer/consumer shaders with Slang
2026.12 from the isolated SlangPy wheel and substituted their generated WGSL into
the existing runtime fixtures. Native Dawn/Metal and a real SlicerWeb Python job
worker each passed eight FP32/FP16 cases across 24 changed-input inference
executions. CPU fallback was disabled and caller-owned GPU outputs were retained.
Native values exactly matched the original WGSL fixture results. Evidence lives
under ignored `build/shader-research/`, including `compiler.json`,
`native-metal.json` and `web-acceptance/results/slicerweb.json`.

### Production shader build and contract

The v6 ray-patch input builder, shared by ray-patch models, is authored in
`packages/vessel-inference/src/ray_patch_inference/webgpu/patch_inputs.slang`. It
textually includes the shared Q16 rounding, clamped trilinear sampling and ray
stepping in `packages/vessel-rays/src/vessel_rays/webgpu/rays.slang`; a Slang
module `import` cannot reference the including kernel's buffers, and inclusion
keeps the generated ModelO WGSL byte-identical to the previously inlined source.
The raw-profile kernel `vessel_rays/webgpu/raw_profiles.slang` includes the same
source and implements `CpuRawProfileSampler`'s contract on a GPU. Slang 2026.12
generates WGSL, CUDA and reflection resources in each kernel's
`webgpu/generated/`. Python does not rewrite shader source at runtime.

Regenerate every kernel after editing a shader or the shared constants:

```sh
mise exec -- python tools/packaging/compile_shaders.py
mise exec -- python tools/packaging/compile_shaders.py --check
```

The tool runs the `slangc` on `PATH`, which is the official 2026.12 release that
mise installs; `--compiler /path/to/slangc` selects another 2026.12 compiler. mise
keeps the whole release archive, because generation copies
`include/slang-cuda-prelude.h` and `LICENSE` from beside the compiler's `bin/`.
`--check` compiles into a temporary directory and writes nothing. Generation
uses precise floating-point mode and records source, included-source and
generated-code digests, compiler flags and the Python constants in the
reflection JSON; `vessel_rays.shaders.load_shader` verifies them at load time. CI regenerates on Linux
and rejects stale checked resources. Ordinary source-distribution and wheel
builds consume those resources without downloading or installing a compiler.
SlangPy and Slang-RHI are not application dependencies.

The ray shader directly declares ten storage buffers, a 32-byte config record,
28-byte HU/Q16 ray records, byte-packed bool masks and two-word nonnegative
int64 indices. Three-scalar output records preserve ONNX's 12-byte `(N,3)` row
stride; plain float3 arrays would have a 16-byte stride under the
[WGSL layout rules](https://www.w3.org/TR/WGSL/#alignment-and-size). Each
120-sample ray owns complete packed mask words; `ray_patch_inference.constants`
rejects ray lengths not divisible by four.

| Owner | Responsibility |
| --- | --- |
| Slang sources | Sampling, two features and final GPU storage layout |
| Reflection | Resource names and binding indices, workgroup size, config field offsets |
| Python tensor contract | ONNX names, logical shapes, dtypes and byte lengths |
| Existing GPU hosts | Shared device/buffer ownership, dispatch, ORT binding and readback |

`vessel_rays.shaders` loads and verifies resources; `ray_patch_inference.shaders`
supplies the kernel directory and constants. `shader_contract.py` retains semantic
ONNX types because reflection cannot infer that uint storage holds bool bytes or
int64 words. The `vessel-gpu` hosts bind buffers by reflected resource name;
`dawn_inputs.py` reuses the request's CT buffer. Config marshalling supports the explicit contiguous
32-bit scalar record only; it rejects implicit layout changes rather than
attempting a general-purpose Slang serializer. Native and browser dispatches
use the reflected workgroup size.

### Production shader acceptance

Two GPU parity tests run when `DAWN_ORT_NATIVE_ASSETS` names a native asset set;
the native CI job runs them on Lavapipe. `packages/vessel-gpu/tests/test_raw_sampling_parity.py`
compares the raw-profile kernel with `CpuRawProfileSampler` on randomized lattices
with negative coordinates, half-voxel ties, volume exits, zero-length prefixes,
anisotropic volumes and coordinates above voxel 256: voxel indices and valid lengths
are exact, and HU stays within eight float32 ulps of the largest volume magnitude,
the bound of three rounded float32 lerps against SciPy's float64 interpolation. On
a CUDA device it repeats on `CudaHost`. `tests/integration/runtime/test_patch_parity.py`
requires ModelO's mask and HU on the acceptance fixtures to equal the raw kernel's
physical prefix, and its patch indices to equal the raw voxel indices mapped into
the patch with -1 off the patch or beyond the prefix, bit for bit. Capacity padding
rays stay all-invalid with index -1.

ModelP adds four kernels in `model_p_inference/webgpu/` and chunked ray input. The
patch kernel's `rayStart` lets one geometry upload serve every ray chunk: output row
`i` holds geometry row `rayStart + i`, and dispatching only the chunk's rays leaves
`ct_patch` untouched. The CT context is encoded once per request in stride-aligned
tiles that `model_p_inference.tiles.plan_tiles` selects from the rays' extents.
`context_crop.slang` crops one tile input from the resident CT into `ct_context`
with edge replication and HU / 1000; `model_p_inference.context.crop_context` is
its specification. `store_core.slang` copies the kept core of one encoder level into
the tile's atlas slot, and `sample_context.slang` samples the three atlas levels at
a ray chunk's Q16 sample positions with `grid_sample` trilinear, zero-padding
semantics into `context_features`; `model_p_inference.atlas` specifies both.
`merge_partials.slang` assigns a patch's first chunk of deposits and then adds sums
and counts and keeps maxima, as `model_p_inference.accumulation.merge_partials`
specifies, without atomics. All stride over their elements so a dispatch stays
within 65535 workgroups. `tests/integration/runtime/test_model_p_kernels.py` compares
them and the chunked patch kernel with their NumPy specifications on Dawn and CUDA,
also with a two-workgroup budget: the context is exact on CUDA and within three ulp
on WGSL, whose float32 division may be off by 2.5 ulp; stores, merges, indices,
masks and masked or tile-less zeros are exact, and sampled features stay within
eight float32 ulps of the largest atlas magnitude.

`tests/integration/runtime/test_model_p_operators.py` states the operator patterns
ModelP's graphs need: 5D GridSample and its Gather-based trilinear form, channel
LayerNormalization, 3D/1D Conv, ConvTranspose, 3D MaxPool, the MoE finite guard and
routing, safe-sink ScatterElements add/max and the surrounding glue and casts. Each runs as a
tiny synthetic graph at the shipped opset with the production session options, CPU
fallback disabled explicitly and every node required on the device; the CPU provider supplies
the reference (float `rtol=1e-4`, `atol=1e-5`, integers exact). `KNOWN_UNSUPPORTED`
lists the observed gaps per provider, so the test fails when support changes in
either direction. The WebGPU provider lacks 5D GridSample, ConvTranspose at opset 22+,
MaxPool at the shipped opset, ReduceMin/ReduceMax of INT64 and IsNaN/IsInf/Or. ModelP therefore samples its context with `sample_context.slang`
outside the graphs, ships the finite guard `|x| <= float32 max`, and `ray_patch_inference.graph_preparation` lowers
ConvTranspose with kernel equal to stride and no padding, dilation or groups into a
pointwise Conv followed by Reshape/Transpose depth-to-space; other ConvTranspose forms
are rejected. On ONNX Runtime's CPU provider the lowering equals ConvTranspose bit
for bit in FP32 and FP16. Preparation also lowers MaxPool with kernel equal to stride
and no padding, dilation or ceiling into a Reshape and one ReduceMax, bit for bit, and
runs the ReduceMin/ReduceMax that exporters write for `all` and `any` over integer
casts of booleans in FP32. The raw operators remain listed as unsupported. The test
runs with `DAWN_ORT_NATIVE_ASSETS` in the native CI job and on CUDA when a device is
present:

```sh
python -m unittest discover -s tests/integration/runtime -p test_model_p_operators.py -v
```

A session that ONNX Runtime rejects keeps its partially created native session alive
in the exception's traceback; released after the Dawn host and provider library are
gone, it crashed the process. `dawn_ort.GpuSession` and `cuda_ort.session`
(`create_cuda_session`, `CudaSession.submit`) therefore raise plain `RuntimeError`s
that hold no native object. `packages/vessel-gpu/tests/test_native_session_errors.py`
keeps such an error past device teardown in a subprocess and requires a clean exit;
its CUDA case disables CPU fallback explicitly.

CUDA sessions keep ONNX Runtime's default node-level fallback: nodes without a CUDA
kernel run on the CPU provider. Dawn sessions refuse CPU fallback unless the caller's
options state a policy. Measured on Metal with the pinned 1.30.0 provider on
2026-11-11, a fallback session on the shared Dawn device runs and tears down cleanly,
but a CPU node that reads a graph input bound to a caller-owned Dawn buffer computes
on zeros: the `grid_sample`, `conv_transpose3d_unprepared`, `max_pool3d_unprepared`
and `moe_finite_guard_isnan` patterns equal the CPU provider on all-zero inputs.
CPU nodes that read device intermediates (`moe_finite_guard_unprepared`) and CPU
outputs copied into bound buffers are correct. Fallback on Dawn would therefore return
wrong values silently, so production Dawn graphs still run whole on the device.
Measured on a GB10 (CUDA 13, onnxruntime-gpu 1.30.0) on 2026-11-11, the CUDA provider
assigns only the `max_pool3d_unprepared` pattern to the CPU provider; production
graphs carry its lowering. The values of a CUDA session with a CPU node are not
measured.

Without a GPU, both models run on the CPU (`CpuExecution`, or the automatic policy
`ray_patch_inference.device_selection.select_execution`, which prefers CUDA, then a
hardware Dawn adapter, then the CPU). The CPU runtimes compute the kernels' NumPy
specifications (`reference_patch_inputs`, `crop_context`, `build_atlas`,
`sample_atlas`, `merge_partials`, `request_tiles`) and run the device paths' prepared
graphs on ONNX Runtime's CPU provider, with the same patch schedule and chunking.
They are the reference of the device parity tests.

`tests/integration/runtime/test_model_p_runtime.py` runs whole ModelP requests
without a trained model. `model_p_bundle.py` writes a synthetic bundle with
deterministic weights that satisfies the serving contract, including the safe-sink
partial scatter. Its decoder maps occupied voxels to logits above 0.25 and empty
ones below -0.25, so masks compare exactly while the logits carry every numerical
step. The request has three patches near the CT faces, 48-ray chunks with padded last
chunks and 8-voxel tile cores. CPU checks prove that the rays graph deposits as
`deposit` specifies and that the CPU runtime does not depend on ray chunk or tile
core. On Dawn and CUDA, `predict_model_p_image` must reproduce the CPU runtime's
merged mask exactly and every patch's logits within `rtol=atol=1e-5`; Metal measured
at most 4.7e-6 across runs. `tests/integration/runtime/test_model_o.py` does the same for ModelO
with a synthetic seven-input graph over several capacity groups, within the trained
model tolerance below; Metal measured at most 9.6e-7. Device doubles in
`packages/vessel-inference/tests/test_model_p_runtime.py` check chunk order, tile
encoding, progress, cancellation and resource release on failure and abandonment.
Realistic chunk sizes and tile cores need a large-memory GPU host.

`tests/integration/runtime/fixtures.py` generates the existing shared ORT cases
and `model_o/` fixtures from `ray_patch_inference.inputs.reference_patch_inputs`,
the NumPy specification of the kernel. It reuses the SciPy raw sampler and the
lattice's patch-index rule, and its float32 operations follow the training batch
adapter.
The native runner executes the installed Python package. SlicerWeb's Python job
worker loads its installed shader resources and supplies them to the browser
adapter, which runs the same fixtures on the same device as ORT.

The four production cases exercise 65-ray workgroup tails, negative Q16 ties,
zero-valid rays, physical samples beyond the patch, volume exits, capacity padding
rays, patch padding, constant and varying CT volumes,
zero patch normalization, all seven ONNX input layouts, and repeated buffer
reuse across changed configurations. A synthetic seven-input ONNX graph casts
and reduces each actual shader output on the shared device, verifying ORT's
interpretation of all seven layouts, including bool bytes and int64 words. CPU
fallback is disabled and scalar outputs remain in caller-owned GPU buffers.
The browser bridge sets `enableInt64: true`; the pinned ORT ESM patch forwards
this option to the C++ provider, matching native ModelO's `enableInt64="1"`.
Native acceptance also verifies that closing the builder preserves a borrowed
CT buffer. Shared Python thresholds logits strictly above zero, rejects NaN and
both infinities, and unions boolean patch masks. There is one output readback
per patch, with no sigmoid dispatch, probability buffer or invalid-flag buffer. These checks run inside the packaged stable/nightly desktop and
SlicerWeb backend workflow alongside the existing FP32/FP16 ORT tests.

Native `GpuSession` sets upstream `session.disable_prepacking=1` because optional
GPU weight prepacking produced intermittent bias-only ConvTranspose outputs on
Metal. Waiting after initialization alone did not prevent recurrence. Browser
acceptance uses the same policy. Initialization still completes uploads once
before exposing the session; repeated inference does not add caller completion
waits. Counters measure submissions separately from initialization. The provider's
internal cause and the performance cost of bypassing prepacking remain open.

The ray tensor contains only normalized HU and position. Rays keep their full
physical prefix up to the first volume exit, also beyond the patch, and the position
denominator is that physical length, matching v6 training. HU and features beyond
the prefix are zero. Samples beyond the prefix or outside the patch carry voxel
index -1 and never scatter. Gradient, prefix/suffix statistics, Fisher score and running-max
drop are removed, so there is no flat-profile CPU-parity exception.

`graph.py` requires exactly the seven named inputs, a two-channel feature tensor,
matching tensor dtypes and `mask_logits` output, plus ONNX metadata
`feature_channels='["hu_normalized", "position"]'` and every v6 sampling and
planner key in `ray_patch_inference.metadata.V6_METADATA`: `ray_context_policy=full_physical`,
`origin_sampling_policy=max_spacing`, `origin_hu_policy=trilinear`,
`source_grid=native`, `patch_overlap=0.5`, `context_margin_voxels=12` and
`gather_margin_voxels=1`. Missing keys are rejected. Two channels alone cannot
identify the feature semantics. Legacy seven-channel and unnamed exports fail
explicitly instead of reaching a GPU shape error.

For private trained-model acceptance, generate fixtures with:

```sh
python tests/integration/runtime/fixtures.py --output build/runtime-fixtures \
  --model-o /path/to/selected/modelo.onnx
```

The generator validates and prepares the supplied graph, stages it under ignored
build output and computes CPU ONNX references. Native acceptance uses the actual
production submission, readback and binary-mask path. Browser acceptance runs the
same model with caller-owned GPU buffers and checks its masks in the SlicerWeb
Python worker. Both run on WebGPU without CPU fallback. Trained weights are not part
of the public repository or default synthetic CI fixtures.

Model logits use `atol=0.0005`, `rtol=0.003`, with exact binary-mask agreement.
These limits are distinct from the tighter shader-input comparisons. ModelO
preparation lowers large-spatial GroupNorm to centered, axiswise FP32 standard
ONNX operations while preserving learned affine parameters, epsilon and dynamic
ray counts. The original CPU ONNX reference itself differed from the untouched
PyTorch checkpoint; this lowering reduced the five-fixture maximum error from
0.0661 to 0.000145. Native and browser stress/foreground tests then passed the
unchanged logit limits with identical binary masks. The dense phantom contains
64 foreground voxels. Reports include foreground counts and distinguish shader
inputs, model scores and final masks. Matched patient cases remain necessary for
prediction-quality acceptance.

Q16 sampling splits signed coordinates into integer floor and fraction before
float conversion and computes normalized origins relative to the integer patch
corner. Native/browser regressions cover negative borders, signed half ties and
single-unit offsets at voxel coordinates 300 and 3072.

Strict zero thresholding implements the mathematical 0.5 probability boundary.
It deliberately keeps tiny positive logits that the previous FP32 sigmoid could
round to exactly 0.5. Boundary tests cover both signed zeros, positive/negative
small values, NaN and infinities. Boolean union matches maximum-logit decisions
and uses one byte per accumulated voxel instead of four.

Local cleanup evidence belongs under ignored `build/model-o-cleanup/`, including
checkpoint/export provenance, installed native reports and the SlicerWeb report.
Shader compilation, numerical comparison, resource packaging and installed-host
execution are separate gates. Synthetic fixtures establish these interfaces;
they do not establish patient-level prediction quality or clinical equivalence.
