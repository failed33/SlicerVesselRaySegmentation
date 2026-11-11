# Vessel GPU

`vessel-gpu` owns the GPU device hosts shared by ray sampling and ONNX Runtime:
`dawn_ort` (a ctypes Dawn/WebGPU host whose caller-owned buffers ORT binds) and
`cuda_ort` (a CUDA primary context and stream whose buffers are ORT-owned
`OrtValue`s). The `dawn` extra installs ONNX Runtime 1.30.0; the `cuda` extra
installs NVIDIA CUDA Python and is paired with `onnxruntime-gpu`.

Both hosts implement the device interface that `vessel_rays.gpu_sampling.GpuDevice`
declares: `empty`, `upload`, `kernel` (a generated `vessel_rays.shaders.Shader` with
buffers named as its reflection names them), `read`, `release`, `synchronize` and
`close`; a kernel dispatches a number of elements in the reflected workgroup size.
Dawn compiles the generated WGSL. CUDA compiles the generated CUDA and its packaged
Slang prelude with NVRTC and `--fmad=false`; each kernel loads its own module, so
its Slang global parameter block binds exactly one buffer set.

`dawn_ort.open_host(assets)` registers an asset set's WebGPU provider library and
opens its `DawnHost`, closing the host before it unregisters the provider;
`cuda_ort.initialize_cuda` and `CudaHost` are the CUDA counterparts.
`DawnHost.adapter_info()` reports the adapter's backend, names and whether it is a
CPU-type software adapter. `dawn_ort.hardware_adapter_available(assets)` opens and
closes a host without ORT and is False, with an INFO log of the reason, when the
library cannot load, no adapter exists or the adapter is a software one;
`cuda_ort.cuda_device_available()` is its CUDA counterpart.
`dawn_ort.GpuSession` and `cuda_ort.session.CudaSession` open an ONNX Runtime session
on a host's device and bind its input and output buffers in their constructors and
require their provider to be selected. CUDA sessions keep ONNX Runtime's default:
nodes without a CUDA kernel run on the CPU provider. Dawn sessions refuse CPU
fallback unless the caller's options state a policy, because on Metal a CPU node
reading a graph input bound to a caller-owned Dawn buffer computed on zeros (see
`dawn_ort/session.py`). A native session released after its device or Dawn provider library is gone
crashes the process, and an ORT exception's traceback keeps the failed session
alive. Rejected sessions and failed runs therefore raise plain `RuntimeError`s that
hold no native object, so callers may report them after closing the host. `tests/test_native_session_errors.py` checks
this in a subprocess on Dawn and CUDA.

## Build and test

From the repository root:

```sh
uv build packages/vessel-gpu --out-dir build/backend/dist
uv run --frozen --package vessel-gpu --group test pytest packages/vessel-gpu/tests
```

## Native assets

The Python wheel contains no native libraries. Build the separate matched asset
set using CMake 3.28+, Ninja and a C++20 compiler:

```sh
uv sync --frozen --package vessel-gpu --group native --group test
cmake -S packages/vessel-gpu/native -B build/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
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
GPU tests run when `DAWN_ORT_NATIVE_ASSETS` names an extracted asset set;
physical GPU regressions explicitly reject software and Null adapters.

`native/migraphx` builds ONNX Runtime's MIGraphX plugin for the experimental ROCm
ARG worker image. A separate [WASM build](wasm/README.md) compiles the patched ORT
C++ WebGPU provider and its matching JavaScript bindings for SlicerWeb.
