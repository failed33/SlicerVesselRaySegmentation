"""The static ModelP context box contains training's exact per-patch context bounds."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from model_p_inference.context import (
    context_bounds,
    context_box,
    crop_context,
    ray_extent,
    required_context_halo,
)
from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH, V6_RAY_GEOMETRY
from ray_patch_inference.planning import V6_PATCH_SETTINGS, PatchSettings, build_patch_plans
from ray_patch_inference.preparation import prepare_ray_context
from vessel_rays.geometry import FIXED_POINT_SCALE as Q
from vessel_rays.sampling import physical_lengths

HALO, ALIGNMENT = 16, (4, 4, 4)


def assert_box_contains(box, corner, origin_fp, step_fp, lengths, halo, alignment):
    low, high = ray_extent(origin_fp - np.asarray(corner) * Q, step_fp, lengths)
    lower, upper = context_bounds(low, high, corner, halo, alignment)
    source_lower = box.lower(corner)
    assert np.all(source_lower % alignment == 0)
    assert np.all(source_lower <= corner + lower), (source_lower, corner + lower)
    assert np.all(source_lower + box.shape_zyx >= corner + upper), (box, corner + upper)


@pytest.mark.parametrize("seed", range(40))
def test_box_contains_bounds_of_random_gathers(seed):
    """Worst-case gathers: centers down to -0.5, extreme steps and full-length rays."""
    rng = np.random.default_rng(seed)
    settings = PatchSettings(int(rng.choice([8, 48, 49])), 0.5, 2, int(rng.integers(0, 4)))
    halo = int(rng.integers(0, 20))
    alignment = tuple(int(value) for value in rng.integers(1, 6, 3))
    largest = rng.integers(1, 3 * Q, 3)
    rays = 64
    steps = rng.integers(-largest, largest + 1, (rays, 3))
    steps[:3] = np.diag(largest) * rng.choice([-1, 1], (3, 1))
    box = context_box(steps, halo, alignment, settings)
    half = settings.gather_size * Q // 2
    for _ in range(25):
        center = rng.integers(-Q // 2, 300 * Q, 3)
        center[rng.random(3) < 0.3] = -Q // 2
        offsets = rng.integers(-half, half, (rays, 3))
        offsets[rng.random((rays, 3)) < 0.2] = -half
        offsets[rng.random((rays, 3)) < 0.2] = half - 1
        lengths = rng.integers(0, RAY_LENGTH + 1, rays)
        lengths[rng.random(rays) < 0.5] = RAY_LENGTH
        corner = np.trunc(center / Q).astype(np.int64) - settings.patch_size // 2
        assert_box_contains(box, corner, center + offsets, steps, lengths, halo, alignment)


@pytest.mark.parametrize("seed", range(6))
def test_box_contains_bounds_of_planned_patches(seed):
    """Plans from the production planner on random spacings, volumes and polylines."""
    rng = np.random.default_rng(100 + seed)
    shape = tuple(int(value) for value in rng.integers(20, 70, 3))
    z, y, x = (float(value) for value in rng.uniform(0.3, 1.6, 3))
    spacing = (z, y, x)
    volume = rng.normal(100, 200, shape).astype(np.float32)
    polylines = [rng.uniform(0, np.array(shape) - 1, (4, 3)) for _ in range(2)]
    # The first sample, always a planned center, truncates from -0.4 up to voxel 0.
    polylines[0][0, int(rng.integers(0, 3))] = -0.4
    geometry = replace(V6_RAY_GEOMETRY, num_rays=16)
    context = prepare_ray_context(polylines, volume, geometry, spacing)
    plans = build_patch_plans(context, V6_PATCH_SETTINGS, polylines_zyx=polylines)
    assert plans
    lattice = context.ray_lattice_fp
    box = context_box(lattice[:, 3:], HALO, ALIGNMENT, V6_PATCH_SETTINGS)
    for plan in plans:
        rows = lattice[plan.ray_indices]
        lengths = physical_lengths(rows, shape, RAY_LENGTH, Q)
        corner = plan.center_zyx - PATCH_SIZE // 2
        assert_box_contains(box, corner, rows[:, :3], rows[:, 3:], lengths, HALO, ALIGNMENT)


def test_box_shape_at_half_millimetre_spacing():
    steps = np.array([[32768, 0, 0], [0, -32768, 0], [0, 0, 32768]])
    box = context_box(steps, HALO, ALIGNMENT, V6_PATCH_SETTINGS)
    assert box.shape_zyx == (208, 208, 208)
    assert box.margin_zyx == (78, 78, 78)
    np.testing.assert_array_equal(box.lower([100, 101, 103]), [20, 20, 24])


def test_exact_bounds_follow_q16_floor_ceiling_halo_and_source_alignment():
    origins = np.array([[-16384, 3 * Q, Q], [Q, Q, Q]])
    steps = np.array([[-3000, Q // 2, 0], [Q, Q, Q]])
    low, high = ray_extent(origins, steps, np.array([4, 0]))
    np.testing.assert_array_equal(low, [-1, 3, 1])
    np.testing.assert_array_equal(high, [0, 5, 1])
    lower, upper = context_bounds(low, high, (5, 6, 7), 2, (4, 4, 4))
    np.testing.assert_array_equal(lower, [-5, -2, -3])
    np.testing.assert_array_equal(upper, [3, 10, 5])
    with pytest.raises(ValueError, match="valid physical ray"):
        ray_extent(origins, steps, np.zeros(2))


def test_halo_covers_convolution_support_and_trilinear_reads_per_axis():
    assert required_context_halo(((2, 2, 2), (2, 2, 2))) == (15, 15, 15)
    assert required_context_halo(((1, 2, 2), (2, 2, 2))) == (9, 15, 15)
    assert required_context_halo(((1, 1, 1), (1, 1, 3))) == (7, 7, 11)


def test_crop_repeats_edge_voxels_and_scales_hu():
    volume = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6) * 250
    context = crop_context(volume, (-2, 3, 4), (3, 4, 3))
    assert context.dtype == np.float32 and context.shape == (3, 4, 3)
    expected = volume[np.ix_([0, 0, 0], [3, 4, 4, 4], [4, 5, 5])] / np.float32(1000)
    np.testing.assert_array_equal(context, expected)
