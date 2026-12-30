"""Raw-ray sampling with explicit CPU, JIT and CUDA backend selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Protocol

import numpy as np
from scipy import ndimage

from .lattice import inside_volume, round_fixed_to_voxel, validate_position_range, validate_scale

SamplingBackend = Literal["cpu", "cuda", "numba"]
# Rays per sample call that a sampler allocates for unless told otherwise.
DEFAULT_MAX_RAYS: Final[int] = 4096


@dataclass(frozen=True)
class SampledProfiles:
    """Return one row of samples per ray, padded beyond its valid length.

    ``hu`` is float32 with zero padding, ``voxel_indices`` holds flat int64 indices with -1
    padding, and ``valid_lengths`` counts the samples before the ray leaves the volume.
    """

    hu: np.ndarray
    voxel_indices: np.ndarray
    valid_lengths: np.ndarray


class RawProfileSampler(Protocol):
    """Define raw physical ray sampling without branch or supervision policy."""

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
    return SampledProfiles(hu, indices, lengths)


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
