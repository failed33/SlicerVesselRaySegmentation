"""Training's exact per-patch context rules shared with serving's tiles."""

from __future__ import annotations

import numpy as np
import pytest
from model_p_inference.context import (
    context_bounds,
    crop_context,
    ray_boxes,
    ray_extent,
    required_context_halo,
)
from vessel_rays.geometry import FIXED_POINT_SCALE as Q


def test_exact_bounds_follow_q16_floor_ceiling_halo_and_source_alignment():
    origins = np.array([[-16384, 3 * Q, Q], [Q, Q, Q]])
    steps = np.array([[-3000, Q // 2, 0], [Q, Q, Q]])
    low, high = ray_extent(origins, steps, np.array([4, 0]))
    np.testing.assert_array_equal(low, [-1, 3, 1])
    np.testing.assert_array_equal(high, [0, 5, 1])
    # Per-ray boxes drop rays without a valid sample; the extent is their union.
    lows, highs = ray_boxes(np.tile(origins[:1], (2, 1)), steps[[0, 0]], np.array([4, 1]))
    np.testing.assert_array_equal(lows, [[-1, 3, 1], [-1, 3, 1]])
    np.testing.assert_array_equal(highs, [[0, 5, 1], [0, 4, 1]])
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
