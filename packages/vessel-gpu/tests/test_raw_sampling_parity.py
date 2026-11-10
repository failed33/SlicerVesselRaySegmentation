"""Opt-in GPU parity of the raw-profile Slang kernel with the SciPy reference.

Dawn runs when ``DAWN_ORT_NATIVE_ASSETS`` names an extracted native asset set;
software adapters are accepted. CUDA runs when NVIDIA CUDA Python finds a device.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import closing
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.gpu_sampling import GpuRawProfileSampler
from vessel_rays.sampling import CpuRawProfileSampler

# Each trilinear stage rounds one float32 lerp of values bounded by the largest
# corner; three stages and the reference's final float32 rounding stay within a
# few float32 ulps of the volume's largest magnitude. Eight leaves a margin.
_ULPS = 8


def _cuda_available() -> bool:
    if find_spec("cuda") is None or find_spec("cuda.bindings") is None:
        return False
    driver = import_module("cuda.bindings.driver")
    try:
        (status,) = driver.cuInit(0)
    except RuntimeError:
        return False
    return int(status) == 0


@pytest.fixture(params=["dawn", "cuda"])
def device(request: pytest.FixtureRequest) -> Iterator[Any]:
    if request.param == "dawn":
        assets = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
        if assets is None:
            pytest.skip("Set DAWN_ORT_NATIVE_ASSETS to run Dawn parity")
        from dawn_ort import DawnHost

        host: Any = DawnHost(Path(assets).resolve() / "webgpu.py")
    else:
        if not _cuda_available():
            pytest.skip("No CUDA device")
        from cuda_ort.host import CudaHost

        host = CudaHost()
    with closing(host):
        yield host


def _lattice(shape: tuple[int, int, int], rays: int, rng: np.random.Generator) -> np.ndarray:
    """Mix interior, negative-border, half-voxel tie and immediately invalid rays."""
    origins = rng.uniform(-0.5, np.array(shape) - 0.5, (rays, 3))
    steps = rng.uniform(-0.6, 0.6, (rays, 3))
    border = rng.random(rays) < 0.15
    origins[border, 1] = rng.uniform(-2.0, 0.0, int(border.sum()))
    ties = rng.random(rays) < 0.25
    # Integer-plus-half origins and half-voxel steps land exactly on ties.
    origins[ties] = np.floor(origins[ties]) + 0.5
    steps[ties] = rng.integers(-2, 3, (int(ties.sum()), 3)) / 2
    outside = rng.random(rays) < 0.1
    origins[outside, 0], steps[outside, 0] = -3.0, -1.0
    steps[np.all(steps == 0, axis=1), 2] = 0.5
    return np.rint(np.column_stack((origins, steps)) * FIXED_POINT_SCALE).astype(np.int32)


@pytest.mark.parametrize("shape", [(5, 300, 7), (290, 3, 9), (4, 6, 600)])
def test_raw_kernel_matches_scipy_reference(device: Any, shape: tuple[int, int, int]):
    rng = np.random.default_rng(sum(shape))
    volume = rng.uniform(-1024, 3071, shape).astype(np.float32)
    lattice = _lattice(shape, 1500, rng)
    tolerance = _ULPS * float(np.finfo(np.float32).eps) * float(np.abs(volume).max())
    reference = CpuRawProfileSampler(volume, 1000, scale=FIXED_POINT_SCALE)
    with closing(GpuRawProfileSampler(device, volume, 1000, scale=FIXED_POINT_SCALE)) as sampler:
        for chunk, length in ((lattice[:1000], 64), (lattice[1000:], 33), (lattice[:0], 33)):
            actual, expected = sampler.sample(chunk, length), reference.sample(chunk, length)
            np.testing.assert_array_equal(actual.valid_lengths, expected.valid_lengths)
            np.testing.assert_array_equal(actual.voxel_indices, expected.voxel_indices)
            np.testing.assert_allclose(actual.hu, expected.hu, rtol=0, atol=tolerance)
            if len(chunk):
                assert (expected.valid_lengths == 0).any() and (
                    expected.valid_lengths < length
                ).any()
