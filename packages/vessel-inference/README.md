# Vessel inference

`vessel-inference` supplies shared ARG and ModelO inference. `ray_patch_inference`
holds the model-agnostic part of ray-patch inference: v6 constants and geometry,
request schema, CPU preparation and planning, the Slang patch-input kernel with its
Dawn and CUDA builders, the graph contract check, generic ONNX graph preparation,
stitching, the request driver and the automatic device policy. `model_o_inference` adds the seven-input
ModelO graph contract and its Dawn, CUDA and CPU pipelines. `model_p_inference` holds
ModelP's CT-context rule, which training imports, its bundle contract, device kernels
and Dawn, CUDA and CPU runtimes. The base wheel depends only on [`vessel-rays`](../vessel-rays/README.md),
[`vessel-gpu`](../vessel-gpu/README.md) (without its native extras), NumPy and SciPy and is
tested on Python 3.12 and 3.14. Optional extras select `arg`, `model-o`, `schemas`,
`dawn` or `cuda`. Native inference and the MONAI Label environment
use Python 3.12 and ONNX Runtime 1.30.0.

ARG uses an exported ONNX graph, `plans.json` and `dataset.json`. It does not
install Torch, nnU-Net or training code. ModelO consumes a CT and ordered ZYX
polylines, generates ray inputs and executes on Dawn, CUDA or the CPU.
Models and patient data are supplied separately.

ModelO uses exactly two ordered ray-feature channels, `hu_normalized` and
`position`, within its seven input tensors. Exports must declare that ordered
list as JSON in ONNX `feature_channels` metadata, and must declare the v6 sampling
and planner contract listed in `ray_patch_inference.metadata.V6_METADATA`. The runtime
validates that metadata and, with `ray_patch_inference.graph_contract.validate_graph`,
the ordered names, dtypes and shapes, with the ray axis named `n_rays`, and the absence
of operators the WebGPU provider lacks, before session creation.

Preparation implements the v6 training contract. Origins are placed at most 1 mm
apart along each polyline, including both endpoints, and quantized to Q16. Origins
outside the CT, rays with fewer than two samples before their first volume exit and
origins left without rays are dropped before planning. Polyline vertices outside
the CT are rejected. Rays keep their full physical length; samples outside the patch
carry voxel index -1 and do not scatter. `ray_patch_inference.inputs.reference_patch_inputs` is the
NumPy specification of the seven tensors the Slang kernel builds. Output logits are checked for finite values,
thresholded strictly above zero and combined by boolean union. No final sigmoid,
probability accumulator, smoothing or morphological closing is required.

The shared numerical `build_patch_plans` takes explicit `PatchSettings` and keeps
center placement, origin gathering and output crop size separate. Numeric `overlap`
sets the nominal voxel-arclength stride `patch_size * (1 - overlap)`.
`context_margin_voxels` reserves an inner core for sparse center coverage, while
`gather_margin_voxels` widens the same-branch origin gather without expanding the
output crop. `overlap=None` keeps one patch per origin and ignores the context
margin; the gather margin also applies to that dense schedule. Core coverage may
add existing centers beyond the nominal stride, and fails if sampled origins cannot
cover an endpoint. `V6_PATCH_SETTINGS` holds the training values 0.5, 12 and 1;
the hosted request may choose `overlap` (default 0.5, `null` for dense), while the
margins stay fixed. Dataset generation imports these same settings.

Numerical modules import independently of native execution and server packages.
`arg_inference.plans` is standard-library-only; importing ARG no longer imports
its execution dependencies. ModelO still needs ONNX for graph preparation, so its
native execution extra retains that dependency. The MONAI Label integration and
model registry access belong to the service; neither is part of the desktop bundle.

## In-memory ModelO inference

`predict_model_o_image` accepts a scalar 3D SimpleITK image and returns a binary
image and execution metadata. Polylines use continuous ZYX voxel coordinates on
that image's grid. The input is not modified; the output preserves its spacing,
origin and direction. Device resources are scoped to the call. The device policy is
`ray_patch_inference.patch_execution.DawnExecution(assets=...)`, `CudaExecution()` or
`CpuExecution()`, each with a queue depth and an optional progress observer. An
explicit policy requires its device; nothing falls back to another one.

`ray_patch_inference.device_selection.select_execution(assets)` is the automatic
policy. Run it in the process that will own the device: it returns CUDA when CUDA
Python finds a device and ONNX Runtime offers `CUDAExecutionProvider`, else Dawn when
native assets are given and `dawn_ort.hardware_adapter_available` finds a hardware
adapter, else the CPU, and logs the choice and each skipped device's reason at INFO.
A software adapter such as Lavapipe, WARP or SwiftShader is skipped because the CPU
provider is faster; explicit `DawnExecution` still runs on one. A request that fails
on the selected device is not rerun elsewhere. Result metadata names the device used
in `backend` and `provider`.

The CPU runtimes compute every kernel's NumPy specification and run the same
prepared graphs on ONNX Runtime's CPU provider (`CPUExecutionProvider`), with the
device pipelines' patch schedule, chunking and readback order. A graph that provider
cannot run fails with a `RuntimeError` naming it before any patch runs.

```python
from model_o_inference.runtime import predict_model_o_image
from ray_patch_inference.patch_execution import CudaExecution
from ray_patch_inference.schemas import RayPatchParameters

mask, metadata = predict_model_o_image(
    image,
    model_directory,
    RayPatchParameters(polylines_zyx=polylines),
    CudaExecution(),
)
```

`predict_model_o` owns file reading and mask writing around this same operation.
Its timings include CT reading and total file processing; in-memory inference
reports computation timings without a `ct_read` measurement.

## ModelP inference

A ModelP bundle is a directory holding `manifest.json` and three graphs whose
SHA-256 digests it records: `context.onnx`, `rays.onnx` and `decoder.onnx`.
`predict_model_p_image` and `predict_model_p` mirror the ModelO entry points with a
frozen `ModelPExecution`: the same device policy, the ray chunk size and the
context tile core. Both sizes are required runtime choices that bound device memory,
not model contracts; `RAY_CHUNK_SIZE` (4096) and `TILE_CORE` (64) document the
defaults the service uses.
`model_p_inference.bundle.load_bundle` validates the manifest, hashes, graph names,
dtypes, shapes and operators and fixes each session's static shapes before any
device opens; a tile core must be a multiple of the manifest's grid alignment.

Per request, on Dawn (`GpuSession` over caller-owned buffers) or CUDA (IO-bound
`OrtValue`s on the host stream), the CT is uploaded once, the shared driver prepares
rays and plans patches, and its request hook encodes every tile the rays touch:
crop kernel, context session and store kernel into the resident atlas and slot grid.
One pipeline then runs every patch, padded to whole chunks: one geometry upload, then
per chunk the shared ray kernel at `rayStart`, the context sampling kernel, the rays
session with its in-graph partial scatter and the merge kernel, and finally the
decoder session and one logits readback. Pending readbacks are closed on errors and
when the consumer stops. Results add the tile and chunk counts to ModelO's metadata.
ModelP has no capacity groups. The CPU runtime keeps this structure: `prepare` crops
and encodes one touched tile at a time with `context.crop_context` and
`atlas.build_atlas`, and each patch runs its fixed-size chunks through
`reference_patch_inputs`, `atlas.sample_atlas`, the rays session and
`accumulation.merge_partials` before the decoder session.

## Build and test

From the repository root, with the uv pinned in `mise.toml` (`mise install`):

```sh
uv build packages/vessel-inference --out-dir build/backend/dist
uv run --frozen --package vessel-inference --group test pytest packages/vessel-inference/tests
```

The default `uv build` builds the wheel from the source distribution. Package
acceptance also installs the wheel into a fresh environment and checks its WGSL
resources. This catches missing files that source-tree tests cannot detect.

## GPU hosts

Dawn and CUDA execution use the device hosts and native asset build of
[`vessel-gpu`](../vessel-gpu/README.md). The `dawn` and `cuda` extras select its
matching extras.

## CUDA ModelO

`model-o-support` contains preparation, graph validation and image IO without
selecting an execution provider. The service's `model-o-cuda` dependency group
adds ONNX Runtime GPU 1.30 and the `cuda` extra's NVIDIA CUDA Python. See the
[service instructions](../../deployment/monai/README.md#cuda-execution) for installation.

CUDA and Dawn use the same Slang sampler, graph preparation, capacity groups,
patch schedule, strict zero-logit threshold, binary union and progress observer.
The CUDA path uses ORT-owned device tensors and a shared CUDA stream. NVRTC
compiles the packaged CUDA source for the allocated device; it needs no runtime
Slang compiler or Dawn bundle. Each inference pipeline owns its loaded CUDA
module, including Slang's global pointer/count parameter block.

The shader builder regenerates CUDA, its reflection and matching upstream prelude
alongside WGSL. `compile_shaders.py --check` checks both targets. Generated CUDA
and its prelude carry SHA-256 checks and the upstream Slang license in the wheel.

The desktop packager combines the native asset ZIP, shared Python wheels, a private
CPython installation and locked `arg`/`model-o` dependencies. It does not install
packages into Slicer's interpreter. The host acceptance launches this packaged
worker and verifies dependency origins after relocation.

SlicerWeb uses the same numerical Python code in Pyodide. A separate
[WASM build](../vessel-gpu/wasm/README.md) compiles the patched ORT C++ WebGPU provider and its
matching JavaScript bindings. The browser supplies WebGPU; desktop Dawn libraries
are not loaded there. Slang supplies the ray shader; WGSL and reflection are
generated package resources. See the canonical [build and validation guide](../../docs/build-and-test.md)
for packaging commands and proof boundaries.
