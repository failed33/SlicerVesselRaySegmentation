"""Optional strict CPU ray sampling without dense position intermediates."""

from __future__ import annotations

import math
import time
from threading import Lock

import numba
import numpy as np
from numba import njit, prange
from numba.np.ufunc.parallel import NUM_THREADS

from .lattice import validate_scale
from .sampling import (
    DEFAULT_MAX_RAYS,
    SampledProfiles,
    SamplerInfo,
    _validate_lattice,
    _validate_volume,
)

_PARALLEL_RAYS = 1024
_PARALLEL_LOCK = Lock()


@njit(inline="always", fastmath=False, cache=False)
def _round_voxel(value: np.int64, scale: int, shift: int) -> np.int64:
    """Round the signed lattice without converting whole coordinates to floats."""
    if shift >= 0:
        quotient, remainder = value >> shift, value & (scale - 1)
    else:
        quotient, remainder = value // scale, value % scale
    half = scale // 2
    return quotient + (remainder > half or (remainder == half and (quotient & 1) != 0))


@njit(inline="always", fastmath=False, cache=False)
def _linear_hu(volume: np.ndarray, z: float, y: float, x: float) -> np.float32:
    """Preserve SciPy's corner order and successive double coefficient products."""
    z_base, y_base, x_base = math.floor(z), math.floor(y), math.floor(x)
    wz0, wy0, wx0 = 1.0 - (z - z_base), 1.0 - (y - y_base), 1.0 - (x - x_base)
    # scipy.ndimage computes the final spline weight as one minus the first.
    wz1, wy1, wx1 = 1.0 - wz0, 1.0 - wy0, 1.0 - wx0
    total = 0.0
    for iz in range(2):
        zi = min(max(z_base + iz, 0), volume.shape[0] - 1)
        wz = wz0 if iz == 0 else wz1
        for iy in range(2):
            yi = min(max(y_base + iy, 0), volume.shape[1] - 1)
            wy = wy0 if iy == 0 else wy1
            for ix in range(2):
                xi = min(max(x_base + ix, 0), volume.shape[2] - 1)
                wx = wx0 if ix == 0 else wx1
                coefficient = float(volume[zi, yi, xi])
                coefficient *= wz
                coefficient *= wy
                coefficient *= wx
                total += coefficient
    return np.float32(total)


def _sample_rows(
    volume: np.ndarray, lattice: np.ndarray, length: int, scale: int, shift: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate independent ray rows, ending each at its first volume exit."""
    hu = np.zeros((len(lattice), length), np.float32)
    indices = np.full((len(lattice), length), -1, np.int64)
    lengths = np.zeros(len(lattice), np.int64)
    for row in prange(len(lattice)):
        oz, oy, ox = (
            np.int64(lattice[row, 0]),
            np.int64(lattice[row, 1]),
            np.int64(lattice[row, 2]),
        )
        sz, sy, sx = (
            np.int64(lattice[row, 3]),
            np.int64(lattice[row, 4]),
            np.int64(lattice[row, 5]),
        )
        valid_length = 0
        for sample in range(length):
            t = sample + 1
            qz, qy, qx = oz + t * sz, oy + t * sy, ox + t * sx
            vz = _round_voxel(qz, scale, shift)
            vy = _round_voxel(qy, scale, shift)
            vx = _round_voxel(qx, scale, shift)
            if not (
                0 <= vz < volume.shape[0]
                and 0 <= vy < volume.shape[1]
                and 0 <= vx < volume.shape[2]
            ):
                break
            indices[row, sample] = (vz * volume.shape[1] + vy) * volume.shape[2] + vx
            hu[row, sample] = _linear_hu(
                volume,
                float(qz) / scale,
                float(qy) / scale,
                float(qx) / scale,
            )
            valid_length += 1
        lengths[row] = valid_length
    return hu, indices, lengths


_sample_serial = njit(nogil=True, fastmath=False, cache=False)(_sample_rows)
_sample_parallel = njit(nogil=True, parallel=True, fastmath=False, cache=False)(_sample_rows)


def _sample_arrays(
    volume: np.ndarray, lattice: np.ndarray, length: int, scale: int, workers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep small calls serial and restore the calling thread's parallel mask."""
    shift = scale.bit_length() - 1 if scale & (scale - 1) == 0 else -1
    if len(lattice) < _PARALLEL_RAYS or workers == 1:
        return _sample_serial(volume, lattice, length, scale, shift)
    # Numba's workqueue layer cannot accept concurrent parallel submissions.
    with _PARALLEL_LOCK:
        previous = numba.get_num_threads()
        try:
            numba.set_num_threads(workers)
            return _sample_parallel(volume, lattice, length, scale, shift)
        finally:
            numba.set_num_threads(previous)


class NumbaRawProfileSampler:
    """Borrow a validated CT for exact raw CPU sampling with bounded workers.

    ``workers`` defaults to four and is capped by Numba's configured maximum.
    Batches below 1,024 rays use a serial kernel. Compilation is lazy, uses
    strict floating-point arithmetic and does not write a compiler cache.
    """

    def __init__(
        self, volume: np.ndarray, max_rays: int = DEFAULT_MAX_RAYS, *, scale: int, workers: int = 4
    ) -> None:
        _validate_volume(volume, max_rays)
        validate_scale(scale)
        if type(workers) is not int or workers < 1:
            raise ValueError("Numba sampler workers must be a positive integer")
        self._volume: np.ndarray | None = volume
        self._capacity, self._scale = max_rays, scale
        # The launched thread count, i.e. numba.config.NUMBA_NUM_THREADS, which
        # Numba's configuration module only populates at runtime.
        self._workers = min(workers, NUM_THREADS)
        self.info = SamplerInfo("numba", 0, "cpu", "CPU", "explicit_numba_cpu_no_fallback")

    def sample(self, lattice: np.ndarray, length: int) -> SampledProfiles:
        """Return validated physical prefixes with zero HU and -1 index padding."""
        volume = self._volume
        if volume is None:
            raise RuntimeError("Raw sampler is closed")
        _validate_lattice(lattice, length, self._capacity)
        started = time.perf_counter()
        arrays = _sample_arrays(volume, lattice, length, self._scale, self._workers)
        return SampledProfiles(
            *arrays, {"sampling_wall": time.perf_counter() - started}, volume.shape
        )

    def close(self) -> None:
        """Release the borrowed CT reference without changing its data."""
        self._volume = None
