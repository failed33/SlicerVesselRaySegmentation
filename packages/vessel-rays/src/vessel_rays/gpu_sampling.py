"""Raw ray sampling with the shared Slang kernel on a caller-owned GPU device."""

from __future__ import annotations

import time
from collections.abc import Mapping
from contextlib import ExitStack
from typing import Protocol

import numpy as np
from numpy.typing import DTypeLike

from .geometry import FIXED_POINT_SCALE
from .lattice import validate_position_range, validate_scale
from .sampling import (
    DEFAULT_MAX_RAYS,
    SampledProfiles,
    SamplerInfo,
    _validate_lattice,
    _validate_volume,
)
from .shaders import Shader, ShaderTarget, raw_profile_shader


class GpuKernel(Protocol):
    """A generated kernel bound to one named buffer set."""

    def dispatch(self, elements: int, /) -> None:
        """Queue one invocation per element after previously submitted work."""
        ...

    def close(self) -> None: ...


class GpuDevice[Buffer](Protocol):
    """A GPU device that runs generated kernels in submission order.

    ``upload`` queues a copy of a C-contiguous array whose byte size equals the
    buffer's; the caller keeps the array alive and unmodified until the next
    ``synchronize`` or ``read``. ``read`` waits for submitted work and returns the
    buffer's bytes as a flat array. ``release`` frees one allocated buffer.
    """

    @property
    def shader_target(self) -> ShaderTarget: ...

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike, /) -> Buffer: ...

    def upload(self, target: Buffer, values: np.ndarray, /) -> None: ...

    def kernel(self, shader: Shader, buffers: Mapping[str, Buffer], /) -> GpuKernel: ...

    def read(self, source: Buffer, dtype: DTypeLike, /) -> np.ndarray: ...

    def release(self, buffer: Buffer, /) -> None: ...

    def synchronize(self) -> None: ...

    def close(self) -> None: ...


class GpuRawProfileSampler[Buffer]:
    """Upload one CT to a borrowed GPU device and sample raw profiles with Slang.

    Results follow ``CpuRawProfileSampler``: exact voxel indices and valid lengths,
    float32 trilinear HU. The kernel evaluates positions in int32 and output offsets
    in uint32, so it rejects trajectories and output sizes outside those ranges.
    The caller closes ``device`` after the sampler.
    """

    def __init__(
        self,
        device: GpuDevice[Buffer],
        volume: np.ndarray,
        max_rays: int = DEFAULT_MAX_RAYS,
        *,
        scale: int,
    ) -> None:
        _validate_volume(volume, max_rays)
        validate_scale(scale)
        if scale != FIXED_POINT_SCALE:
            raise ValueError("The GPU raw kernel implements the Q16 lattice")
        if volume.size > np.iinfo(np.int32).max:
            raise ValueError("GPU voxel indices require fewer than 2**31 voxels")
        self._device, self._shape, self._capacity = device, volume.shape, max_rays
        self._shader = raw_profile_shader(device.shader_target)
        self._volume: Buffer | None = device.empty(volume.shape, np.float32)
        values = np.ascontiguousarray(volume, np.float32)
        device.upload(self._volume, values)
        # The upload may read a conversion only this constructor owns.
        device.synchronize()
        # Ray-length-sized outputs and the kernel binding them, rebuilt per length.
        self._length = 0
        self._binding: tuple[GpuKernel, dict[str, Buffer]] | None = None
        self._bound = ExitStack()
        self.info = SamplerInfo("slang", 1, device.shader_target, None, "caller_device")

    def sample(self, lattice: np.ndarray, length: int) -> SampledProfiles:
        """Return validated physical prefixes with zero HU and -1 index padding."""
        volume = self._volume
        if volume is None:
            raise RuntimeError("Raw sampler is closed")
        _validate_lattice(lattice, length, self._capacity)
        validate_position_range(lattice[:, :3], lattice[:, 3:], length, np.int32)
        if self._capacity * length > 2**32:
            raise OverflowError("GPU output offsets require max_rays * length <= 2**32")
        started = time.perf_counter()
        device, rays = self._device, len(lattice)
        kernel, buffers = self._bind(length, volume)
        # Uploaded arrays stay referenced until the reads below synchronise.
        rows = np.zeros((self._capacity, 6), np.int32)
        rows[:rays] = lattice
        config = np.array([*self._shape, rays, length], np.uint32)
        device.upload(buffers["lattice"], rows)
        device.upload(buffers["config"], config)
        if rays:
            kernel.dispatch(rays)
        hu = device.read(buffers["hu"], np.float32).reshape(-1, length)[:rays]
        indices = device.read(buffers["voxel_indices"], np.int32).reshape(-1, length)[:rays]
        lengths = device.read(buffers["valid_lengths"], np.int32)[:rays]
        return SampledProfiles(
            hu,
            indices.astype(np.int64),
            lengths.astype(np.int64),
            {"sampling_wall": time.perf_counter() - started},
            self._shape,
        )

    def _bind(self, length: int, volume: Buffer) -> tuple[GpuKernel, dict[str, Buffer]]:
        if self._binding is not None and length == self._length:
            return self._binding
        self._unbind()
        device, capacity = self._device, self._capacity
        shapes = {
            "config": ((5,), np.uint32),
            "lattice": ((capacity, 6), np.int32),
            "hu": ((capacity, length), np.float32),
            "voxel_indices": ((capacity, length), np.int32),
            "valid_lengths": ((capacity,), np.int32),
        }
        buffers = {}
        for name, (shape, dtype) in shapes.items():
            buffers[name] = device.empty(shape, dtype)
            self._bound.callback(device.release, buffers[name])
        kernel = device.kernel(self._shader, {**buffers, "volume_zyx": volume})
        self._bound.callback(kernel.close)
        self._length, self._binding = length, (kernel, buffers)
        return self._binding

    def _unbind(self) -> None:
        """Close the kernel and its buffers, then drop them: CUDA frees with the last reference."""
        try:
            self._bound.close()
        finally:
            self._binding = None

    def close(self) -> None:
        """Release the kernel, its buffers and the device CT; the device stays open."""
        if self._volume is not None:
            try:
                self._unbind()
            finally:
                self._device.release(self._volume)
                self._volume = None
