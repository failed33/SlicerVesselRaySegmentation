# Vessel inference

`vessel-inference` supplies shared ARG and ModelO inference. The base wheel has
no dependencies. The `numerical` extra selects only NumPy and SciPy and is tested
on Python 3.12 and 3.14. Optional extras select `arg`, `model-o`, `schemas`,
`registry`, `label` or `dawn`. Native inference and the MONAI Label environment
use Python 3.12 and ONNX Runtime 1.30.0.

ARG uses an exported ONNX graph, `plans.json` and `dataset.json`. It does not
install Torch, nnU-Net or training code. ModelO consumes a CT and ordered ZYX
polylines, generates ray inputs and executes through matched native Dawn assets.
Models and patient data are supplied separately.

ModelO uses exactly two ordered ray-feature channels, `hu_normalized` and
`position`, within its seven input tensors. Exports must declare that ordered
list as JSON in ONNX `feature_channels` metadata. The runtime validates names,
shapes and dtypes before session creation. Rays stop at their first patch or
volume exit, matching training. Output logits are checked for finite values,
thresholded strictly above zero and combined by boolean union. No final sigmoid,
probability accumulator, smoothing or morphological closing is required.

The shared numerical `build_patch_plans` keeps center placement, origin gathering
and output crop size separate. Numeric `overlap` sets the nominal voxel-arclength
stride `patch_size * (1 - overlap)`. `context_margin_voxels` reserves an inner
core for sparse center coverage, while `gather_margin_voxels` widens the same-branch
origin gather without expanding the output crop. Both default to zero. `overlap=None`
keeps one patch per origin and ignores the context margin; an explicit gather
margin also applies to that dense schedule. Core coverage may add existing centers
beyond the nominal stride, and fails if sampled origins cannot cover an endpoint.
These library controls do not change the hosted request or deployed model contract.

Numerical modules import independently of native execution and server packages.
`arg_inference.plans` is standard-library-only; importing ARG no longer imports
its execution dependencies. ModelO still needs ONNX for graph preparation, so its
native execution extra retains that dependency. The Label service retains its
upstream runtime requirements; it is not part of the desktop bundle.

## In-memory ModelO inference

`predict_model_o_image` accepts a scalar 3D SimpleITK image and returns a binary
image and execution metadata. Polylines use continuous ZYX voxel coordinates on
that image's grid. The input is not modified; the output preserves its spacing,
origin and direction. GPU resources are scoped to the call.

```python
from model_o_inference.runtime import ModelOExecution, predict_model_o_image
from model_o_inference.schemas import ModelOParameters

mask, metadata = predict_model_o_image(
    image,
    model_directory,
    ModelOParameters(polylines_zyx=polylines),
    ModelOExecution(backend="cuda"),
)
```

`predict_model_o` owns file reading and mask writing around this same operation.
Its timings include CT reading and total file processing; in-memory inference
reports computation timings without a `ct_read` measurement.

## Ray numerical library

`vessel_rays` owns fixed-point lattices, directions, physical polyline sampling
and raw volume measurements. Import it directly instead of using model modules
for shared numerics. `numerical` requires NumPy/SciPy; `torch-sampling` adds the
optional Torch CPU/CUDA sampler. Neither path imports model execution.

```python
from contextlib import closing
from vessel_rays.sampling import CpuRawProfileSampler

with closing(CpuRawProfileSampler(volume_zyx, scale=65536)) as sampler:
    profiles = sampler.sample(lattice, length=120)
```

Lattice rows are int32 `(origin_z, origin_y, origin_x, step_z, step_y, step_x)`.
Positions use int64 arithmetic and start one step beyond the origin. Results
contain raw HU, voxel indices and valid lengths; invalid suffixes use HU zero
and index -1. Callers supply scale, sample count and polyline placement policy.
Models and datasets retain ownership of normalization, labels and sample limits.

Install the optional `jit-sampling` extra and explicitly select `backend="numba"`
in `make_sampler` for fused CPU sampling. It borrows the CT, stops at the first
volume exit and preserves the SciPy reference's interpolation order, float32 HU,
integer half-even indices and suffix padding. It does not impose the ModelO
patch boundary or its fixed sample count.

```python
from vessel_rays.sampling import make_sampler

with closing(make_sampler(volume_zyx, 4096, "numba", scale=65536)) as sampler:
    profiles = sampler.sample(lattice, length=120)
```

Compilation is lazy per dtype/layout and serial/parallel signature; measure its
first call separately from warm calls. Strict math disables `fastmath`, and
`cache=False` avoids compiler artifacts on disk. The class accepts `workers`
(default four, capped by Numba's configured maximum); batches below 1,024 rays
run serially. Parallel submissions are serialized across sampler instances to
support Numba's workqueue threading layer, and the caller's thread mask is
restored on success or failure. Serial calls release the GIL. CPU and CUDA
selection remain explicit; missing optional dependencies raise at selection.

## Build and test

From the repository root, with uv 0.10.7 or newer:

```sh
uv build packages/vessel-inference --out-dir build/backend/dist
uv run --project packages/vessel-inference --frozen --group test pytest packages/vessel-inference/tests
```

The default `uv build` builds the wheel from the source distribution. Package
acceptance also installs the wheel into a fresh environment and checks its WGSL
resources. This catches missing files that source-tree tests cannot detect.

## Native assets

The Python wheel contains no native libraries. Build the separate matched asset
set using CMake 3.28+, Ninja and a C++20 compiler:

```sh
uv sync --project packages/vessel-inference --frozen --group native --group test
cmake -S packages/vessel-inference/native -B build/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/packages/vessel-inference/.venv/bin/python" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/native/assets"
cmake --build build/native --parallel 2
cmake --install build/native
python tools/packaging/bundle_native.py --build build/native --output build/backend/native
```

`native/pins.cmake` fixes the Dawn and ORT source identities. The build verifies
Dawn headers against the provider's generated headers and applies the required
ConvTranspose3D patches. The bundle contains the host bridge, provider, generated
`webgpu.py`, upstream notices, platform identity and SHA-256 inventory. Distribute
these files together. ModelO's `--assets` option accepts the extracted
bundle directory. Do not mix this provider with another ORT version.

The build selects Metal on macOS, Vulkan on Linux and D3D12 on Windows. Linux
builds Dawn from source on both architectures. macOS and Windows use pinned
upstream archives. Configured targets are not a claim of hardware acceptance. Public CI
currently compiles Linux x86-64 and checks the bundle on Mesa software Vulkan.
Physical GPU regression tests require `DAWN_ORT_NATIVE_ASSETS` and explicitly
reject software and Null adapters.

## CUDA ModelO

`model-o-support` contains preparation, graph validation and image IO without
selecting an execution provider. The service's `model-o-cuda` dependency group
adds ONNX Runtime GPU 1.30 and NVIDIA CUDA Python. See the
[service instructions](../../deployment/monai/README.md#cuda-execution) for installation.

CUDA and Dawn use the same Slang sampler, graph preparation, capacity groups,
patch schedule, strict zero-logit threshold, binary union and preview observer.
The CUDA path uses ORT-owned device tensors and a shared CUDA stream. NVRTC
compiles the packaged CUDA source for the allocated device; it needs no runtime
Slang compiler or Dawn bundle. Each inference pipeline owns its loaded CUDA
module, including Slang's global pointer/count parameter block.

The shader builder regenerates CUDA, its reflection and matching upstream prelude
alongside WGSL. `compile_shaders.py --check` checks both targets. Generated CUDA
and its prelude carry SHA-256 checks and the upstream Slang license in the wheel.

The desktop packager combines the native asset ZIP, shared Python wheel, a private
CPython installation and locked `arg`/`model-o` dependencies. It does not install
packages into Slicer's interpreter. The host acceptance launches this packaged
worker and verifies dependency origins after relocation.

SlicerWeb uses the same numerical Python code in Pyodide. A separate
[WASM build](wasm/README.md) compiles the patched ORT C++ WebGPU provider and its
matching JavaScript bindings. The browser supplies WebGPU; desktop Dawn libraries
are not loaded there. Slang supplies the ray shader; WGSL and reflection are
generated package resources. See the canonical [build and validation guide](../../docs/build-and-test.md)
for packaging commands and proof boundaries.
