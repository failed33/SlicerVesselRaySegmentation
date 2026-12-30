"""Validated raw-ray sampling with explicit CPU, JIT and CUDA backend selection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Final, Literal, Protocol

import numpy as np
from scipy import ndimage

from .lattice import inside_volume, round_fixed_to_voxel, validate_position_range, validate_scale

SamplingBackend = Literal["cpu", "cuda", "numba"]
# Rays per sample call that a sampler allocates for unless told otherwise.
DEFAULT_MAX_RAYS: Final[int] = 4096


@dataclass(frozen=True)
class SamplerInfo:
    """Report raw sampler backend, CT upload ownership and selected device."""

    backend: str
    ct_uploads: int
    device: str | None = None
    device_name: str | None = None
    adapter_selection: str | None = None


@dataclass(frozen=True)
class SampledProfiles:
    """Return bounded raw HU observations, voxel indices and physical valid lengths."""

    hu: np.ndarray
    voxel_indices: np.ndarray
    valid_lengths: np.ndarray
    timing_s: dict[str, float]
    volume_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        self._validate_columns()
        self._validate_prefixes()

    def _validate_columns(self) -> None:
        if self.hu.ndim != 2 or self.hu.dtype != np.float32:
            raise ValueError("Sampled HU must be a float32 ray-by-sample array")
        if self.voxel_indices.shape != self.hu.shape or self.voxel_indices.dtype != np.int64:
            raise ValueError("Sampled voxel indices must be aligned signed int64")
        if self.valid_lengths.shape != (len(self.hu),) or self.valid_lengths.dtype != np.int64:
            raise ValueError("Each sampled ray requires one signed int64 valid length")

    def _validate_prefixes(self) -> None:
        lengths = self.valid_lengths
        if np.any((lengths < 0) | (lengths > self.hu.shape[1])):
            raise ValueError(
                "Sample lengths must describe physical prefixes within the sample grid"
            )
        valid = np.arange(self.hu.shape[1])[None, :] < lengths[:, None]
        if np.any(self.voxel_indices[~valid] != -1):
            raise ValueError("Nonphysical ray positions must use -1 voxel padding")
        indices = self.voxel_indices[valid]
        if np.any((indices < 0) | (indices >= np.prod(self.volume_shape))):
            raise ValueError("Physical sample indices must lie inside the source grid")
        if not np.isfinite(self.hu).all() or np.any(self.hu[~valid] != 0):
            raise ValueError("Sampled HU must be finite with zero nonphysical padding")


class RawProfileSampler(Protocol):
    """Define raw physical ray sampling without branch or supervision policy."""

    info: SamplerInfo

    def sample(self, lattice: np.ndarray, length: int) -> SampledProfiles: ...
    def close(self) -> None: ...


def _validate_volume(volume: np.ndarray, capacity: int) -> None:
    if volume.ndim != 3 or not all(volume.shape) or not np.isfinite(volume).all():
        raise ValueError("Raw sampling requires a finite scalar three-dimensional CT")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Raw sampler capacity must be positive")


def _validate_lattice(lattice: np.ndarray, length: int, capacity: int) -> None:
    if lattice.ndim != 2 or lattice.shape[1] != 6 or lattice.dtype != np.int32:
        raise ValueError("Raw sampling requires int32 origins/steps with shape (rays, 6)")
    if type(length) is not int or length < 1 or np.any(np.all(lattice[:, 3:] == 0, axis=1)):
        raise ValueError("Raw sampling requires nonzero steps and a positive sample count")
    if len(lattice) > capacity:
        raise ValueError("Raw ray chunk exceeds the explicit sampler capacity")
    validate_position_range(lattice[:, :3], lattice[:, 3:], length)


class CpuRawProfileSampler:
    """Borrow one validated CT and evaluate the SciPy trilinear reference."""

    def __init__(self, volume: np.ndarray, max_rays: int = DEFAULT_MAX_RAYS, *, scale: int) -> None:
        _validate_volume(volume, max_rays)
        validate_scale(scale)
        self._volume: np.ndarray | None = volume
        self._capacity = max_rays
        self._scale = scale
        self.info = SamplerInfo("cpu", 0)

    def sample(self, lattice: np.ndarray, length: int) -> SampledProfiles:
        if self._volume is None:
            raise RuntimeError("Raw sampler is closed")
        _validate_lattice(lattice, length, self._capacity)
        return sample_lattice(self._volume, lattice, length, self._scale)

    def close(self) -> None:
        self._volume = None


def _physical_prefix(
    lattice: np.ndarray, shape: tuple[int, ...], length: int, scale: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = lattice[:, None, :3].astype(np.int64) + (
        np.arange(1, length + 1, dtype=np.int64)[None, :, None] * lattice[:, None, 3:]
    )
    voxels = round_fixed_to_voxel(positions, scale)
    valid = np.logical_and.accumulate(inside_volume(voxels, shape), axis=1)
    return positions, voxels, valid


def physical_lengths(
    lattice: np.ndarray, shape: tuple[int, ...], length: int, scale: int
) -> np.ndarray:
    """Count each ray's samples, up to ``length``, before its first volume exit.

    Coordinates change monotonically, so a ray whose first sample lies inside stays inside
    until one axis passes its last coordinate that rounds, half to even, into the volume.
    """
    rows = np.asarray(lattice, dtype=np.int64)
    origins, steps = rows[:, :3], rows[:, 3:]
    extent = np.asarray(shape, dtype=np.int64)
    lowest = -(scale // 2)
    highest = (extent - 1) * scale + scale // 2 - (extent - 1) % 2
    first = origins + steps
    inside = np.all((first >= lowest) & (first <= highest), axis=1)
    distance = np.where(steps > 0, highest - origins, origins - lowest)
    counts = np.where(steps == 0, length, distance // np.maximum(np.abs(steps), 1))
    return np.where(inside, np.minimum(counts.min(axis=1), length), 0)


def sample_lattice(
    volume: np.ndarray, lattice: np.ndarray, length: int, scale: int
) -> SampledProfiles:
    """Evaluate the SciPy trilinear reference on trusted lattice rows.

    Unlike ``CpuRawProfileSampler`` this accepts stationary rays, which stay
    valid for every sample when their origin voxel lies inside the volume.
    """
    started = time.perf_counter()
    positions, voxels, valid = _physical_prefix(lattice, volume.shape, length, scale)
    lengths = valid.sum(axis=1).astype(np.int64)
    indices = np.full(valid.shape, -1, dtype=np.int64)
    indices[valid] = np.ravel_multi_index(tuple(voxels[valid].T), volume.shape)
    hu = np.zeros(valid.shape, dtype=np.float32)
    hu[valid] = ndimage.map_coordinates(
        volume,
        (positions[valid].astype(np.float64) / scale).T,
        output=np.float32,
        order=1,
        mode="nearest",
    )
    return SampledProfiles(
        hu, indices, lengths, {"sampling_wall": time.perf_counter() - started}, volume.shape
    )


def sample_origin_hu(volume: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Trilinear origin HU with float64 output, without a whole-volume cast."""
    return ndimage.map_coordinates(volume, positions.T, output=np.float64, order=1, mode="nearest")


def make_sampler(
    volume: np.ndarray, capacity: int, backend: SamplingBackend, *, scale: int
) -> RawProfileSampler:
    """Construct the requested raw sampler without silently changing its backend."""
    if backend == "cpu":
        return CpuRawProfileSampler(volume, capacity, scale=scale)
    if backend == "numba":
        from .numba_sampling import NumbaRawProfileSampler

        return NumbaRawProfileSampler(volume, capacity, scale=scale)
    if backend == "cuda":
        from .torch_sampling import TorchRawProfileSampler

        return TorchRawProfileSampler(volume, capacity, scale=scale)
    raise ValueError(f"Unsupported sampling backend {backend!r}")
