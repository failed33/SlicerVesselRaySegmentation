"""GPU raw-sampler buffer ownership and result assembly on a NumPy device double."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import pytest
from numpy.typing import DTypeLike
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.gpu_sampling import GpuRawProfileSampler
from vessel_rays.sampling import CpuRawProfileSampler
from vessel_rays.shaders import Shader, ShaderTarget


class _Kernel:
    """Run the CPU reference on the bound buffers, like the raw Slang kernel."""

    def __init__(self, buffers: Mapping[str, np.ndarray]) -> None:
        self.buffers = buffers
        self.closed = False

    def dispatch(self, elements: int) -> None:
        depth, height, width, rays, length = self.buffers["config"]
        assert elements == rays
        volume = self.buffers["volume_zyx"].reshape(depth, height, width)
        lattice = self.buffers["lattice"][:rays]
        result = CpuRawProfileSampler(volume, int(rays), scale=FIXED_POINT_SCALE).sample(
            lattice, int(length)
        )
        self.buffers["hu"][:rays] = result.hu
        self.buffers["voxel_indices"][:rays] = result.voxel_indices
        self.buffers["valid_lengths"][:rays] = result.valid_lengths

    def close(self) -> None:
        self.closed = True


class _Device:
    shader_target: ShaderTarget = "wgsl"

    def __init__(self) -> None:
        self.uploads: list[np.ndarray] = []
        self.released: list[np.ndarray] = []
        self.kernels: list[_Kernel] = []

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike) -> np.ndarray:
        # Stale contents must never reach results.
        return np.full(shape, 7, dtype)

    def upload(self, target: np.ndarray, values: np.ndarray) -> None:
        assert target.nbytes == values.nbytes
        target[...] = values.reshape(target.shape)
        self.uploads.append(target)

    def kernel(self, shader: Shader, buffers: Mapping[str, np.ndarray]) -> _Kernel:
        assert shader.bindings(buffers)
        self.kernels.append(_Kernel(buffers))
        return self.kernels[-1]

    def read(self, source: np.ndarray, dtype: DTypeLike) -> np.ndarray:
        return source.view(dtype).reshape(-1).copy()

    def release(self, buffer: np.ndarray) -> None:
        self.released.append(buffer)

    def synchronize(self) -> None: ...

    def close(self) -> None:
        raise AssertionError("The sampler borrows its device")


class _StreamKernel(_Kernel):
    def __init__(self, stream: list[Callable[[], None]], buffers: Mapping[str, np.ndarray]) -> None:
        super().__init__(buffers)
        self.stream = stream

    def dispatch(self, elements: int) -> None:
        self.stream.append(partial(super().dispatch, elements))


class _CudaDevice:
    """Model CUDA: stream work, including each upload's read of its source, runs on
    synchronisation, and tensors are freed with their last reference (``release`` is a no-op).
    """

    shader_target: ShaderTarget = "cuda"

    def __init__(self) -> None:
        self.tensors: list[weakref.ref[np.ndarray]] = []
        self.peak = 0
        self.stream: list[Callable[[], None]] = []

    def live(self) -> int:
        return sum(tensor() is not None for tensor in self.tensors)

    def empty(self, shape: tuple[int, ...], dtype: DTypeLike) -> np.ndarray:
        tensor = np.zeros(shape, dtype)
        self.tensors.append(weakref.ref(tensor))
        self.peak = max(self.peak, self.live())
        return tensor

    def upload(self, target: np.ndarray, values: np.ndarray) -> None:
        source = weakref.ref(values)

        def copy() -> None:
            data = source()
            assert data is not None, "Upload source was freed before synchronisation"
            target[...] = data.reshape(target.shape)

        self.stream.append(copy)

    def kernel(self, shader: Shader, buffers: Mapping[str, np.ndarray]) -> _StreamKernel:
        return _StreamKernel(self.stream, buffers)

    def read(self, source: np.ndarray, dtype: DTypeLike) -> np.ndarray:
        self.synchronize()
        return source.view(dtype).reshape(-1).copy()

    def release(self, buffer: np.ndarray) -> None: ...

    def synchronize(self) -> None:
        while self.stream:
            self.stream.pop(0)()

    def close(self) -> None:
        raise AssertionError("The sampler borrows its device")


def _lattice(rows: int, rng: np.random.Generator) -> np.ndarray:
    origins = rng.uniform(-3, 12, (rows, 3))
    steps = rng.uniform(-0.6, 0.6, (rows, 3))
    return np.rint(np.column_stack((origins, steps)) * FIXED_POINT_SCALE).astype(np.int32)


def test_chunks_match_the_cpu_reference_and_rebind_only_for_new_lengths():
    rng = np.random.default_rng(7)
    volume = rng.normal(40, 300, (6, 9, 11)).astype(np.float32)
    device = _Device()
    sampler = GpuRawProfileSampler(device, volume, 8, scale=FIXED_POINT_SCALE)
    reference = CpuRawProfileSampler(volume, 8, scale=FIXED_POINT_SCALE)
    for rows, length in ((8, 12), (3, 12), (0, 12), (5, 30)):
        lattice = _lattice(rows, rng)
        actual, expected = sampler.sample(lattice, length), reference.sample(lattice, length)
        for field in ("hu", "voxel_indices", "valid_lengths"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert len(device.kernels) == 2 and device.kernels[0].closed
    assert len(device.released) == 5
    sampler.close()
    sampler.close()
    assert device.kernels[1].closed and len(device.released) == 11
    assert sum(upload.shape == volume.shape for upload in device.uploads) == 1
    with pytest.raises(RuntimeError, match="closed"):
        sampler.sample(_lattice(1, rng), 4)


def test_unbinding_drops_tensors_before_rebinding_and_on_close():
    rng = np.random.default_rng(3)
    volume = rng.normal(40, 300, (6, 9, 11)).astype(np.float32)
    device = _CudaDevice()
    sampler = GpuRawProfileSampler(device, volume, 8, scale=FIXED_POINT_SCALE)
    for length in (12, 30):
        sampler.sample(_lattice(8, rng), length)
    # The CT and one set of five outputs: the old set is freed before the new one exists.
    assert device.peak == 6
    sampler.close()
    assert device.live() == 0


def test_upload_sources_outlive_their_queued_copies():
    rng = np.random.default_rng(5)
    # float64 makes the sampler upload a float32 conversion that only it owns.
    volume = rng.normal(40, 300, (6, 9, 11))
    sampler = GpuRawProfileSampler(_CudaDevice(), volume, 8, scale=FIXED_POINT_SCALE)
    reference = CpuRawProfileSampler(volume.astype(np.float32), 8, scale=FIXED_POINT_SCALE)
    lattice = _lattice(5, rng)
    actual, expected = sampler.sample(lattice, 12), reference.sample(lattice, 12)
    np.testing.assert_array_equal(actual.hu, expected.hu)
    sampler.close()


def test_rejects_other_scales_and_int32_trajectory_overflow():
    volume = np.zeros((2, 2, 2), np.float32)
    with pytest.raises(ValueError, match="Q16"):
        GpuRawProfileSampler(_Device(), volume, scale=1 << 12)
    sampler = GpuRawProfileSampler(_Device(), volume, scale=FIXED_POINT_SCALE)
    lattice = np.array([[0, 0, 0, 1 << 30, 0, 0]], np.int32)
    with pytest.raises(OverflowError, match="int32"):
        sampler.sample(lattice, 2)
    sampler.close()


class _CtOnlyDevice(_CudaDevice):
    def empty(self, shape: tuple[int, ...], dtype: DTypeLike) -> np.ndarray:
        assert not self.tensors, "Only the CT may be allocated"
        return super().empty(shape, dtype)


def test_rejects_uint32_output_offset_overflow_before_allocating():
    volume = np.zeros((2, 2, 2), np.float32)
    sampler = GpuRawProfileSampler(_CtOnlyDevice(), volume, 1 << 20, scale=FIXED_POINT_SCALE)
    lattice = np.array([[0, 0, 0, 1, 0, 0]], np.int32)
    with pytest.raises(OverflowError, match=r"max_rays \* length <= 2\*\*32"):
        sampler.sample(lattice, (1 << 12) + 1)
    sampler.close()
