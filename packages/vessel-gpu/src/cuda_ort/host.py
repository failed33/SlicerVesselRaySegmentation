"""Own a CUDA primary context, stream and Slang kernels; ORT owns tensor allocations."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from functools import cache
from importlib import import_module
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import DTypeLike
from vessel_rays.shaders import Shader, ShaderTarget


def checked(result: tuple[Any, ...]) -> Any:
    """Unwrap NVIDIA CUDA Python's status-first return convention."""
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"CUDA operation failed: {status}")
    return values[0] if len(values) == 1 else values


class CudaHost:
    """Use logical device zero, honoring CUDA_VISIBLE_DEVICES and MIG isolation.

    Buffers are ORT-owned ``OrtValue``s; ORT frees each with its last reference.
    """

    shader_target: ShaderTarget = "cuda"

    def __init__(self) -> None:
        self.driver = import_module("cuda.bindings.driver")
        driver = self.driver
        checked(driver.cuInit(0))
        device = checked(driver.cuDeviceGet(0))
        with ExitStack() as resources:
            context = checked(driver.cuDevicePrimaryCtxRetain(device))
            resources.callback(lambda: checked(driver.cuDevicePrimaryCtxRelease(device)))
            checked(driver.cuCtxPushCurrent(context))
            resources.callback(lambda: checked(driver.cuCtxPopCurrent()))
            self.stream = checked(driver.cuStreamCreate(0))
            resources.callback(lambda: checked(driver.cuStreamDestroy(self.stream)))
            attributes = driver.CUdevice_attribute
            major = checked(
                driver.cuDeviceGetAttribute(
                    attributes.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device
                )
            )
            minor = checked(
                driver.cuDeviceGetAttribute(
                    attributes.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device
                )
            )
            self.capability = f"{major}{minor}"
            self._resources = resources.pop_all()

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike) -> ort.OrtValue:
        return ort.OrtValue.ortvalue_from_shape_and_type(shape, np.dtype(dtype), "cuda", 0)

    def upload(self, target: ort.OrtValue, source: np.ndarray) -> None:
        """Queue a copy of C-contiguous source, whose byte size equals the tensor's.

        The copy reads source in place: keep it alive and unmodified until the next
        ``synchronize`` or ``read``.
        """
        if not source.flags.c_contiguous:
            raise ValueError("Upload source must be C-contiguous")
        if source.nbytes != target.tensor_size_in_bytes():
            raise ValueError("Upload size must equal the tensor size")
        checked(
            self.driver.cuMemcpyHtoDAsync(
                target.data_ptr(), source.ctypes.data, source.nbytes, self.stream
            )
        )

    def copy(self, target: ort.OrtValue, source: ort.OrtValue, nbytes: int) -> None:
        checked(
            self.driver.cuMemcpyDtoDAsync(target.data_ptr(), source.data_ptr(), nbytes, self.stream)
        )

    def kernel(self, shader: Shader, buffers: Mapping[str, ort.OrtValue]) -> CudaKernel:
        return CudaKernel(self, shader, buffers)

    def read(self, source: ort.OrtValue, dtype: DTypeLike) -> np.ndarray:
        """Wait for submitted work and return the tensor's bytes as a flat array."""
        values = np.empty(source.tensor_size_in_bytes() // np.dtype(dtype).itemsize, dtype)
        checked(
            self.driver.cuMemcpyDtoHAsync(
                values.ctypes.data, source.data_ptr(), values.nbytes, self.stream
            )
        )
        self.synchronize()
        return values

    def release(self, buffer: ort.OrtValue) -> None:
        """ORT frees the tensor with its last reference."""

    def synchronize(self) -> None:
        checked(self.driver.cuStreamSynchronize(self.stream))

    def close(self) -> None:
        try:
            self.synchronize()
        finally:
            self._resources.close()


class CudaKernel:
    """Own one loaded module, whose Slang global parameter block binds one buffer set.

    Each kernel loads its own module, so concurrent kernels cannot overwrite
    another's parameter block.
    """

    def __init__(self, host: CudaHost, shader: Shader, buffers: Mapping[str, ort.OrtValue]) -> None:
        self.host = host
        self.shader = shader
        driver = host.driver
        record = parameter_record(
            shader,
            {name: (t.data_ptr(), t.tensor_size_in_bytes()) for name, t in buffers.items()},
        )
        cubin = _compile_cubin(
            shader.name, shader.code, tuple(shader.headers.items()), host.capability
        )
        self.module = checked(driver.cuModuleLoadData(cubin))
        try:
            self._function = checked(
                driver.cuModuleGetFunction(self.module, shader.entry_point.encode())
            )
            pointer, size = checked(driver.cuModuleGetGlobal(self.module, b"SLANG_globalParams"))
            if size != record.nbytes:
                raise ValueError("CUDA global parameter size does not match reflection")
            checked(driver.cuMemcpyHtoD(pointer, record.ctypes.data, record.nbytes))
        except BaseException:
            checked(driver.cuModuleUnload(self.module))
            raise

    def dispatch(self, elements: int) -> None:
        """Launch one thread per element on the host stream."""
        checked(
            self.host.driver.cuLaunchKernel(
                self._function,
                self.shader.workgroups(elements),
                1,
                1,
                self.shader.workgroup_size,
                1,
                1,
                0,
                self.host.stream,
                0,
                0,
            )
        )

    def close(self) -> None:
        try:
            self.host.synchronize()
        finally:
            checked(self.host.driver.cuModuleUnload(self.module))


@cache
def _compile_cubin(
    name: str, code: str, headers: tuple[tuple[str, bytes], ...], capability: str
) -> bytes:
    """NVRTC compiles generated CUDA; Slang is only needed during packaging."""
    nvrtc = import_module("cuda.bindings.nvrtc")
    program = checked(
        nvrtc.nvrtcCreateProgram(
            code.encode(),
            f"{name}.cu".encode(),
            len(headers),
            [content for _, content in headers],
            [header.encode() for header, _ in headers],
        )
    )
    try:
        options = [
            b"--std=c++17",
            b"--fmad=false",
            f"--gpu-architecture=sm_{capability}".encode(),
        ]
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"{name} CUDA compilation failed: {log.decode(errors='replace')}")
        cubin = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
        return bytes(cubin)
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))


def parameter_record(shader: Shader, storage: Mapping[str, tuple[int, int]]) -> np.ndarray:
    """Validate Slang's reflected pointer/count ABI instead of guessing offsets."""
    parameters = shader.metadata["parameters"]
    if set(storage) != {p["name"] for p in parameters}:
        raise ValueError("CUDA shader resources do not match supplied tensors")
    record = np.zeros((len(parameters), 2), np.uint64)
    for index, parameter in enumerate(parameters):
        binding = parameter["binding"]
        if binding["kind"] != "uniform" or binding["size"] != 16 or binding["offset"] != index * 16:
            raise ValueError("CUDA shader requires contiguous 64-bit pointer/count pairs")
        pointer, nbytes = storage[parameter["name"]]
        # Counts are in shader records. Reflection supplies the record stride.
        element = parameter["type"]["resultType"]
        stride = 8 if element["kind"] == "vector" else 4
        if element["kind"] == "struct":
            stride = len(element["fields"]) * 4
        if nbytes % stride:
            raise ValueError("CUDA buffer size must contain whole shader records")
        record[index] = (pointer, nbytes // stride)
    return record
