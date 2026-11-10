"""Raw sampling contracts independent of model dimensions and dataset labels."""

from contextlib import closing

import numpy as np
import pytest
from vessel_rays.directions import generate_fibonacci_sphere
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.lattice import quantize_to_fixed, ray_positions_fixed, round_fixed_to_voxel
from vessel_rays.sampling import CpuRawProfileSampler, RawProfileSampler
from vessel_rays.torch_sampling import TorchRawProfileSampler


@pytest.mark.parametrize("scale", [2, 16, FIXED_POINT_SCALE])
def test_rounding_preserves_negative_and_positive_even_ties(scale):
    halves = np.arange(-7, 8, 2)
    actual = round_fixed_to_voxel(halves * (scale // 2), scale)
    np.testing.assert_array_equal(actual, np.rint(halves / 2).astype(np.int64))


@pytest.mark.parametrize("scale", [0, -2, 3, True, 2.5])
def test_invalid_scale_fails_before_sampling(scale):
    with pytest.raises(ValueError, match="scale"):
        CpuRawProfileSampler(np.zeros((2, 2, 2)), scale=scale)


def test_long_ray_with_explicit_scale_and_empty_batches():
    volume = np.broadcast_to(np.arange(256, dtype=np.float32), (2, 2, 256))
    lattice = np.array([[0, 0, 0, 0, 0, 16]], dtype=np.int32)
    with closing(CpuRawProfileSampler(volume, scale=16)) as sampler:
        result = sampler.sample(lattice, length=160)
        empty = sampler.sample(np.empty((0, 6), dtype=np.int32), length=160)
    np.testing.assert_array_equal(result.hu[0], np.arange(1, 161))
    assert result.valid_lengths.tolist() == [160]
    assert empty.hu.shape == (0, 160)
    with pytest.raises(RuntimeError, match="closed"):
        sampler.sample(lattice, length=160)


@pytest.mark.parametrize("backend", ["cpu", "torch"])
def test_boundary_rounding_interpolation_and_first_invalid_prefix(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    volume = np.broadcast_to(np.array([10, 20, 30], np.float32), (2, 2, 3))
    lattice = np.array([[0, 0, -4, 0, 0, 1], [0, 0, 8, 0, 0, 2]], np.int32)
    raw: RawProfileSampler = (
        CpuRawProfileSampler(volume, scale=4)
        if backend == "cpu"
        else TorchRawProfileSampler(volume, scale=4, device="cpu")
    )
    with closing(raw) as sampler:
        result = sampler.sample(lattice, length=6)
    # First ray starts at -.75 and terminates immediately, even though later points enter.
    assert result.valid_lengths.tolist() == [0, 1]
    np.testing.assert_array_equal(result.hu[0], np.zeros(6))
    np.testing.assert_array_equal(result.hu[1], [30, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.voxel_indices[1], [2, -1, -1, -1, -1, -1])


def test_overflow_is_rejected_before_position_allocation():
    with pytest.raises(OverflowError):
        ray_positions_fixed(np.zeros(3, np.int64), np.ones(3, np.int64), 2**63)
    with pytest.raises(OverflowError):
        quantize_to_fixed(np.array([2**32]))
    with pytest.raises(ValueError, match="finite"):
        quantize_to_fixed(np.array([np.nan]))


def test_zero_direction_count_has_a_valid_empty_shape():
    assert generate_fibonacci_sphere(0).shape == (0, 3)
    with pytest.raises(ValueError):
        generate_fibonacci_sphere(-1)
