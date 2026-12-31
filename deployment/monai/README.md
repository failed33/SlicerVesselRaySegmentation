# MONAI Label service

This service exposes ARG, TA36, ModelO and ModelP through native MONAI Label discovery
and inference routes. All tasks use `vessel-inference`. Direct execution is the
default; optional process, Docker and Kubernetes executors call the same workers.
Training, model publication and private deployment configuration remain outside
this repository.

## Build and install

From the repository root:

```sh
uv build --all-packages --out-dir build/backend/dist
uv venv --python 3.12 build/backend/installed
uv pip install --python build/backend/installed/bin/python \
  --find-links build/backend/dist 'monai-label-service[arg]'
```

On Linux, preinstall matching CPU Torch and torchvision from the official
PyTorch CPU index when accelerator Torch is unnecessary. MONAI Label requires
Torch; the separate ARG ONNX worker does not.

Configure the service using your own model registry:

```sh
export MONAI_SERVICE_ENABLE_ARG=true
export MONAI_SERVICE_MLFLOW_TRACKING_URI=https://your-mlflow-server
export MONAI_SERVICE_ARG_MODEL_NAME=your-registered-model
export MONAI_SERVICE_ARG_MODEL_ALIAS=champion
export MONAI_SERVICE_WORK_DIR=/absolute/writable/service-directory
build/backend/installed/bin/python -m uvicorn asgi:app --host 127.0.0.1 --port 8000
```

The wheel includes `asgi.py`, `vessel_deployment.py`, `label_app/main.py`,
`monai_service`, `label_inference` and `model_artifacts`. Standard `python -m monailabel.main start_server --app <label_app>
--studies <studies>` discovery is also supported. Keep the app directory writable
for native Label's logs and auxiliary files. Use a persistent writable work
and session directory. Configure authentication and TLS for external hosting.

ModelO needs the `model-o` extra. `MONAI_SERVICE_MODEL_O_BACKEND` is `auto`
(default), `dawn`, `cuda` or `cpu`. `auto` selects the device in the worker or
direct-execution process that runs the request: CUDA when CUDA Python finds a device
and ONNX Runtime offers its CUDA provider, else Dawn when
`MONAI_SERVICE_MODEL_O_ASSETS` points to an extracted matched native bundle whose
adapter is a hardware GPU, else ONNX Runtime's CPU provider; the worker log states
the choice and why earlier devices were skipped. A software Dawn adapter (Lavapipe,
WARP, SwiftShader) is skipped because the CPU is faster. `dawn` requires the native
bundle and also runs on a software adapter; `dawn`, `cuda` and `cpu` fail when
their device is unavailable, and a failed request is never rerun on another device.
Result metadata names the device used in `backend` and `provider`. Model weights are
supplied separately.

ModelP is the default refinement model in Slicer when advertised. For a custom
service configuration, enable its `polylines` task with `MONAI_SERVICE_ENABLE_MODEL_P`.
It uses the same request schema and environment as ModelO, with the `model-o`
extra or any backend group. Its settings are
`MONAI_SERVICE_MODEL_P_BACKEND` (`auto`, `dawn`, `cuda` or `cpu`, as for ModelO),
`MONAI_SERVICE_MODEL_P_ASSETS` for Dawn, `MONAI_SERVICE_MODEL_P_QUEUE_DEPTH` and the session sizes
`MONAI_SERVICE_MODEL_P_RAY_CHUNK_SIZE` and `MONAI_SERVICE_MODEL_P_TILE_CORE`, whose
defaults are `model_p_inference.constants.RAY_CHUNK_SIZE` and `TILE_CORE`. Its model artifact is a bundle
directory holding `manifest.json`, `context.onnx`, `rays.onnx` and `decoder.onnx`;
the worker validates it before opening a device. Process workers run
`python -m monai_service.models.model_p`. ModelO and ModelP share their workflow,
polyline check, worker CLI and progress records in `monai_service.models.ray_patch`.

## Backends

All models run on ONNX Runtime. By default each one uses the best device it finds:
CUDA, then another GPU, then the CPU. ROCm uses ONNX Runtime's MIGraphX plugin.

| | ARG | TA36 | ModelO, ModelP |
| --- | --- | --- | --- |
| CUDA | yes | yes, TensorRT on Linux | yes |
| ROCm | yes | yes | no, use WebGPU |
| WebGPU | yes | yes | yes, needs the native bundle |
| CPU | yes | yes | yes |

Each backend has one environment that runs every model, as a uv dependency group and
as a container image. Build an image with
`docker build -f deployment/monai/Dockerfile.workers --target worker --build-arg BACKEND=<backend> .`.
Kubernetes Jobs run the same images.

| Backend | uv group | `BACKEND` | GPU access |
| --- | --- | --- | --- |
| CUDA | `cuda` | `cuda` | NVIDIA container runtime, `nvidia.com/gpu` |
| ROCm | `cpu` and the [MIGraphX plugin](../../packages/vessel-gpu/native/migraphx/build.sh) | `rocm`, `linux/amd64` only | `/dev/kfd` and `/dev/dri`, `amd.com/gpu` |
| WebGPU | `webgpu` | `webgpu` | `/dev/dri`, or the NVIDIA container runtime |
| CPU | `cpu` | `cpu` | none |

For example, a local WebGPU service:

```sh
uv sync --python 3.12 --frozen --package monai-label-service --no-dev --group webgpu
export MONAI_SERVICE_TA36_ASSETS=/absolute/native-bundle
export MONAI_SERVICE_MODEL_O_ASSETS=/absolute/native-bundle
export MONAI_SERVICE_MODEL_P_ASSETS=/absolute/native-bundle
.venv/bin/slicerray-serve --root /absolute/deployment-directory
```

The [native bundle](../../packages/vessel-gpu/README.md#native-assets) is optional for
TA36, which can use ONNX Runtime's WebGPU plugin instead.

To require one device, set `MONAI_SERVICE_ARG_DEVICE` and `MONAI_SERVICE_TA36_DEVICE`
to `gpu` or `cpu`, and `MONAI_SERVICE_MODEL_O_BACKEND` and
`MONAI_SERVICE_MODEL_P_BACKEND` to `cuda`, `dawn` (WebGPU) or `cpu`.

## CUDA execution

The CUDA environment supports every model, including NVIDIA MIG devices.
It needs a CUDA 13 compatible driver, Python 3.12 and the uv pinned in `mise.toml`
(`mise install`):

```sh
uv sync --python 3.12 --frozen --package monai-label-service --no-dev --group cuda
uv run --no-sync python -m uvicorn \
  asgi:app --app-dir deployment/monai --host 127.0.0.1 --port 8000
```

Configure enabled models and their artifact sources before starting the server.
CUDA ModelO does not need `MONAI_SERVICE_MODEL_O_ASSETS`, Dawn or Vulkan. Its
sampler is generated from the same Slang source as the native/browser WebGPU
sampler. NVIDIA CUDA Python compiles it with NVRTC for the allocated GPU; ORT
owns the tensors and executes on the same CUDA stream. No training framework is
used by either inference worker. Label retains upstream's CPU Torch dependency.

## Local model files

For a deployment with `models/arg` and a ModelP bundle at `models/model_p`
beneath one root, the installed application entry point configures the process
workers and starts the service on localhost:

```sh
.venv/bin/slicerray-serve --root /absolute/deployment-directory
```

It uses `runtime` beneath that directory for work and native sessions. The
workers use the same Python environment as the entry point. `--port` defaults
to 8000 and `--host` to `127.0.0.1`. The launcher discovers ModelP through
`models/model_p/manifest.json`. When `models/model_o` also exists, clients can select
ModelO. Deployments with only ARG and ModelO can use the same command.
Environment activation and scheduler resource selection belong to the
deployment that invokes this command.

Serve downloaded MLflow artifacts without registry access on the server:

```sh
export MONAI_SERVICE_ARG_MODEL_DIR=/absolute/models/arg-onnx/1
export MONAI_SERVICE_MODEL_O_MODEL_DIR=/absolute/models/model-o/1
export MONAI_SERVICE_MODEL_P_MODEL_DIR=/absolute/models/model-p-onnx/1
```

Use `<registered-model-name>/<MLflow-version>` directories containing the ordinary
serving files. The service derives the response's model name and version from
that path. These settings take precedence over registry lookup. A symlink to the
selected version can be used for updates.

## Inference requests

The client follows the [MONAI Label Slicer extension](https://github.com/Project-MONAI/MONAILabel/blob/main/plugins/slicer/MONAILabel/MONAILabelLib/client.py):
upload the CT into a native image session, submit `POST /infer/{model}?output=all&session_id=...`,
and import the returned segmentation and metadata. MONAI Label's Slicer module
can run ARG and TA36 directly; ModelO and ModelP require centerlines from this
extension. The service retains MONAI
Label's native response and background-task cleanup. Request workspaces use
`TemporaryDirectory`; the terminal result transfers to the response owner.
[MONAIAuto3DSeg's remote server](https://github.com/lassoan/SlicerMONAIAuto3DSeg/blob/main/MONAIAuto3DSeg/MONAIAuto3DSegServer/main.py)
uses the same response-owned cleanup pattern.

ModelO and ModelP publish completed and total patch counts through a task-scoped SSE
subscription. Clients connect `GET /infer/requests/{request_id}/events` and pass
the same UUID in `X-Inference-Request-ID` on the native POST. Explicit cancellation
uses `DELETE /infer/requests/{request_id}`, which requests cancellation and returns
202. As for long-running operations, the POST's response reports the outcome: 409
once execution and request cleanup have stopped, or the cleanup error. These
routes use native Label authentication and isolate requests by owner.

Model discovery advertises `progress` and `cancellable` capabilities. Direct and
process/container ModelO and ModelP execution support counts; Kubernetes execution supports
cancellation through its existing Job lifecycle. Models without counts retain
request activity feedback. Scene closure discards the result locally. A lost
native response leaves the outcome unknown.

Request contexts live in the API process. Route SSE, inference and cancellation
to that same process; the supplied launcher runs one API process. See the
[progress design](../../docs/model-o-inference-progress-prd.md) for call traces.

Errors use FastAPI's `{"detail": ...}` body, which MONAI Label clients read.
Validation failures are 422 with a list of `{type, loc, msg}` entries, such as
`loc: ["body", "params", "polylines_zyx"]`. Polylines with a vertex outside
the submitted CT are 422 `invalid_parameters` before any worker starts. Other
statuses carry a message:

| Status | Meaning |
| --- | --- |
| 400 | Malformed multipart body or a part above `MONAI_LABEL_INFER_MAX_PART_SIZE` (Starlette) |
| 404 | Unknown model, session, datastore image or request ID |
| 409 | Inference cancelled, or request ID already used |
| 501 | Deferred feature: training, scoring, DICOM SEG output, label uploads |
| 502 / 504 | The model registry or worker executor failed / exceeded its deadline |

## Containers

The build context is the repository root, which holds the uv workspace:

```sh
docker build -f deployment/monai/Dockerfile.workers --target worker -t vessel-worker:cpu .
docker build -f deployment/monai/Dockerfile.workers --target label_cpu -t vessel-label:local .
```

`worker` runs any model on the selected [backend](#backends); the service passes the
model to run. Its WebGPU variant needs a mounted native bundle for ModelO and ModelP.
`label` is the coordinator image for isolated workers. `label_cpu` runs inference on
the CPU in the same container and includes MONAI Label's CPU Torch.

When Label launches sibling containers, uploads, model cache and outputs must be
visible at the same absolute paths in each container. Set `TMPDIR` beneath that
shared mount. No Docker socket is needed for direct inference. For local bind mounts, build
Label with `--build-arg MONAI_UID="$(id -u)" --build-arg MONAI_GID="$(id -g)"`
and run it with `--user "$(id -u):$(id -g)"`. The named account and app directory
then match the host user; container caches remain removable by that user.

## Validation

`Backend CI` builds wheels from source distributions, installs them into a clean
environment, and starts the installed server away from the checkout. It registers
a generated input-dependent ONNX fixture in a temporary local MLflow registry,
then checks discovery, direct/process HTTP inference, exact mask voxels, oblique
image geometry, runtime metadata and request cleanup. It repeats HTTP inference
in the built `label_cpu` container and runs ARG in the CPU worker container.

The standalone backend tests include authentication, validation, native response
cleanup, session lifetime and executor behavior. Client and real Slicer/SlicerWeb
acceptance tests live in this repository.
Synthetic inference proves packaging and integration. It does not establish
trained-model quality or accelerator parity.

## TA36 named presegmentation

Install the exported fold-4 bundle as `ROOT/models/ta36`. It contains
`resenc.onnx`, `plain.onnx`, `primus.onnx`, the shared `plans.json`, the original
class map in `labels.json` and the checkpoint hashes in `checkpoints.json`.
The local service discovers the installed bundle at startup. Slicer offers
**TA36 named vessels** first and **ARG stage 1** as a separate option.

The Linux CUDA service defaults to TensorRT with a 12 mm search margin. The
first request compiles the three ONNX graphs for its GPU. Later processes
reuse the serialized plans under `$XDG_CACHE_HOME/slicerray/ta36` (by default
`~/.cache/slicerray/ta36`). The model bundle stays read-only. The cache key includes
the graph hash, GPU configuration, CUDA runtime and driver API versions, TensorRT and
ONNX Runtime versions and builder settings. Result metadata records the actual graph and engine hashes.
Run `python -m ta36_inference.engines ROOT/models/ta36` on the target GPU to
prebuild the plans. Rebuilding can select different kernels and change labels.

Worker containers need a persistent volume for this cache. For Docker, set
`MONAI_SERVICE_TA36_WORKER__CACHE_VOLUME` to a volume name; Docker creates the volume on
first use. For Kubernetes, mount a persistent volume claim in the worker Job and set
`XDG_CACHE_HOME` to its path. Run all workers of one volume as the same user. Plans
contain executable code, so give only workers access to the volume. Delete it to
clear the cache.

```text
prepare CT using the exported orientation, normalization and spacing
scout = plain model on non-overlapping patches, restored on the native grid
keep voxels where any vessel probability >= 0.12; remove components of <= 10 voxels
pool occupancy in 4-voxel blocks and expand support by the 12 mm margin
select original half-patch positions whose central 52% intersects expanded occupancy
for each of resenc, plain, primus:
    run the complete selected patches on CUDA and Gaussian-blend overlapping logits
    interpolate logits within the native support, apply softmax and sum probabilities in FP16
assign the winning class inside support and background outside
remove small same-label components and write the mask on the input CT grid
```

The cutoff, block rounding and edge handling are in `ta36_inference.localized`.
An empty scout or a failed accelerator build/execution triggers full-grid ONNX
inference and records the reason. A nonempty scout can miss isolated vessels.
Set `MONAI_SERVICE_TA36_MODE=full-grid` to evaluate every original window;
use `MONAI_SERVICE_TA36_DEVICE=cpu` for the CPU path. CUDA and full-grid runs
share the model bundle and output geometry. The compact accumulator uses 74
bytes per voxel in the selected native support; full-grid uses 74 bytes per
cropped native voxel. The TensorRT worker runs one member at a time and keeps the selected FP16 scores
on the GPU. It writes only the final labels back to the host during ensemble
reduction. If the score table or a member's working buffers exhaust device memory,
it releases the table and restarts the selected ensemble with a host-backed score
file. The result records `score_storage` as `gpu` or `host`. Both paths use the
same member order, FP16 additions and final argmax.

To use native WebGPU, set `MONAI_SERVICE_TA36_ASSETS` to an extracted, compatible
Dawn/ORT native asset directory. With a GPU or automatic device preference,
`auto` uses that hardware adapter when CUDA is unavailable. Set
`MONAI_SERVICE_TA36_MODE=webgpu` to require the bound WebGPU path explicitly.
The worker binds the asset directory read-only into isolated jobs. It opens one
network at a time, binds and reuses GPU buffers for its input and 37-channel
output, and requires the complete ONNX graph to execute on WebGPU. This mode
evaluates the full grid. Each tile's FP32 logits return to the host for the
reference Gaussian blending, native-grid restoration and serial ensemble.
The metadata reports `inference_runtime=webgpu`. The two backends have different
memory and latency characteristics. To run the multi-tile parity test on hardware,
set `DAWN_ORT_NATIVE_ASSETS` and run the TA36 worker tests.

The DGX-style launcher allows two hours per TA36 request.
Existing Slicer scenes retain their saved timeout in the setup panel.
