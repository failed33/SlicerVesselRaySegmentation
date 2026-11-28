"""ModelP's tile planner and the NumPy specifications of the atlas kernels."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from model_p_inference.atlas import build_atlas, sample_atlas
from model_p_inference.tiles import TileLayout, grid_strides, plan_tiles
from ray_patch_inference.constants import RAY_LENGTH
from vessel_rays.geometry import FIXED_POINT_SCALE as Q

STRIDES = ((2, 2, 2), (2, 2, 2))


def _rays(rng: np.random.Generator, rays: int, extent: int) -> tuple[np.ndarray, np.ndarray]:
    """Random Q16 rays around the origin, with steps up to 0.4 voxels and some empty rays."""
    origins = rng.integers(-4 * Q, extent * Q, (rays, 3))
    steps = rng.integers(-Q * 2 // 5, Q * 2 // 5, (rays, 3))
    lengths = rng.integers(0, RAY_LENGTH + 1, rays)
    lengths[rng.random(rays) < 0.2] = 0
    lengths[0] = RAY_LENGTH
    return np.column_stack([origins, steps]), lengths


def _plan(lattice, lengths, core, halo, strides=STRIDES, channels=2) -> TileLayout:
    return plan_tiles(
        lattice[:, :3],
        lattice[:, 3:],
        lengths,
        core=core,
        halo=halo,
        spatial_strides=strides,
        channels=channels,
    )


@pytest.mark.parametrize("seed", range(8))
def test_touched_tiles_are_exactly_those_meeting_a_widened_ray_box(seed):
    rng = np.random.default_rng(seed)
    strides = [STRIDES, ((1, 2, 2), (2, 2, 2)), ((1, 1, 1), (1, 1, 3))][seed % 3]
    coarsest = np.asarray(grid_strides(strides)[-1])
    core = int(np.lcm.reduce(coarsest)) * int(rng.integers(1, 4))
    lattice, lengths = _rays(rng, 40, 30)
    layout = _plan(lattice, lengths, core, 0, strides)
    expected = set()
    for row, length in zip(lattice, lengths, strict=True):
        if length:
            ends = np.stack([row[:3], row[:3] + length * row[3:]])
            first = (ends.min(axis=0) // Q - coarsest) // core
            last = (-(-ends.max(axis=0) // Q) + coarsest) // core
            expected |= set(product(*(range(a, b + 1) for a, b in zip(first, last, strict=True))))
    lower = np.asarray(layout.region_lower) // core
    actual = {tuple(int(v) for v in tile + lower) for tile in layout.tiles}
    assert actual == expected
    assert np.array_equal(np.sort(layout.slot_grid()[layout.slot_grid() >= 0]), range(len(actual)))


@pytest.mark.parametrize("seed", range(4))
def test_every_trilinear_corner_of_a_valid_sample_lies_in_a_touched_tile(seed):
    rng = np.random.default_rng(10 + seed)
    lattice, lengths = _rays(rng, 30, 20)
    layout = _plan(lattice, lengths, 4, 4)
    slots = layout.slot_grid()
    rows = np.repeat(np.arange(len(lattice)), lengths)
    samples = np.concatenate([np.arange(length) for length in lengths])
    positions = lattice[rows, :3] + (samples[:, None] + 1) * lattice[rows, 3:]
    offset = (positions >> 16) - layout.region_lower
    for stride, core in zip(layout.grid_strides, layout.core_shapes, strict=True):
        base = offset // np.asarray(stride)
        for corner in product((0, 1), repeat=3):
            tile = (base + corner) // np.asarray(core)
            assert np.all((tile >= 0) & (tile < layout.region_tiles))
            assert np.all(slots[tuple(tile.T)] >= 0)


def test_layout_geometry_and_buffer_shapes():
    lattice = np.array([[-Q // 2, 9 * Q, 2 * Q, 0, Q // 4, 0]])
    layout = _plan(lattice, np.array([4]), 8, 16, channels=3)
    assert layout.region_lower == (-8, 0, -8) and layout.region_tiles == (2, 2, 2)
    assert layout.input_shape == (40, 40, 40)
    assert layout.level_shapes == ((40,) * 3, (20,) * 3, (10,) * 3)
    assert layout.core_shapes == ((8,) * 3, (4,) * 3, (2,) * 3)
    assert layout.core_window(1) == (slice(8, 12),) * 3
    assert layout.atlas_shape(2) == (layout.slots, 3, 2, 2, 2)
    np.testing.assert_array_equal(layout.input_lower(0), [-24, -16, -24])
    grid = layout.slot_grid()
    assert grid.dtype == np.int32 and grid[tuple(layout.tiles[-1])] == layout.slots - 1


def test_planner_rejects_unaligned_tiles_and_unaddressable_sizes_before_allocation():
    lattice, lengths = np.array([[0, 0, 0, Q, 0, 0]]), np.array([4])
    for core, halo in ((6, 4), (8, 6)):
        with pytest.raises(ValueError, match="multiples of the cumulative stride"):
            _plan(lattice, lengths, core, halo)
    far = np.array(
        [[-30000 * Q, -30000 * Q, -30000 * Q, 0, 0, 0], [30000 * Q, 30000 * Q, 0, 0, 0, 0]]
    )
    with pytest.raises(OverflowError, match="fewer than 2\\*\\*31 tiles"):
        _plan(far, np.array([1, 1]), 4, 4)
    with pytest.raises(OverflowError, match="fewer than 2\\*\\*31 values"):
        _plan(lattice, lengths, 64, 16, channels=2**14)


def _layout_with_one_tile(core: int) -> TileLayout:
    return TileLayout(
        core, 0, grid_strides(STRIDES), 1, (0, 0, 0), (1, 1, 1), np.zeros((1, 3), int)
    )


def test_atlas_keeps_each_level_core_in_slot_order():
    rng = np.random.default_rng(3)
    lattice, lengths = _rays(rng, 5, 8)
    layout = _plan(lattice, lengths, 4, 8)
    encoded = [
        [rng.standard_normal((1, 2, *shape)).astype(np.float32) for shape in layout.level_shapes]
        for _ in range(layout.slots)
    ]
    atlas = build_atlas(layout, encoded)
    for level, cells in enumerate(atlas):
        assert cells.shape == layout.atlas_shape(level) and cells.dtype == np.float32
        for slot, levels in enumerate(encoded):
            np.testing.assert_array_equal(
                cells[slot], levels[level][0][(slice(None), *layout.core_window(level))]
            )
    with pytest.raises(ValueError, match="do not match"):
        build_atlas(replace(layout, tiles=layout.tiles[1:]), encoded)


def test_sampling_reproduces_affine_features_wherever_every_corner_is_encoded():
    """Trilinear interpolation is exact on affine fields, at any tile border and level."""
    rng = np.random.default_rng(4)
    lattice, lengths = _rays(rng, 20, 12)
    layout = _plan(lattice, lengths, 4, 4, channels=2)
    slope = np.array([[0.5, -0.25, 0.125], [-0.375, 0.75, 0.0625]])
    intercept = np.array([1.0, -2.0])

    def field(position: np.ndarray) -> np.ndarray:
        """Channels-first affine features of [..., 3] source positions."""
        return np.moveaxis(position @ slope.T + intercept, -1, 0)

    atlas = []
    for stride, core in zip(layout.grid_strides, layout.core_shapes, strict=True):
        cell = np.moveaxis(np.indices(core), 0, -1)
        origin = np.asarray(layout.region_lower) + layout.tiles[:, None, None, None] * layout.core
        atlas.append(
            np.moveaxis(field(origin + cell * np.asarray(stride)), 0, 1).astype(np.float32)
        )
    mask = np.arange(RAY_LENGTH) < lengths[:, None]
    features = sample_atlas(atlas, layout, lattice, mask).reshape(len(lattice), 3, 2, RAY_LENGTH)
    rows, samples = np.nonzero(mask)
    position = (lattice[rows, :3] + (samples[:, None] + 1) * lattice[rows, 3:]) / Q
    for level in range(3):
        np.testing.assert_allclose(
            features[rows, level, :, samples], field(position).T, rtol=0, atol=1e-4
        )
    assert not features[np.broadcast_to(~mask[:, None, None], features.shape)].any()


@pytest.mark.parametrize(
    ("position", "expected"),
    # Ones on the single tile [0, 4), whose levels keep cells at 0..3, at 0 and 2, and
    # at 0. Along X, the weights of the corners beyond the tile drop out.
    [((0.0, 0.0, -0.5), (0.5, 0.75, 0.875)), ((0.0, 0.0, 3.25), (0.75, 0.375, 0.1875))],
)
def test_corners_outside_the_region_or_without_a_tile_read_zero(position, expected):
    layout = _layout_with_one_tile(4)
    atlas = [np.ones(layout.atlas_shape(level), np.float32) for level in range(3)]
    origin = np.rint(np.asarray(position) * Q).astype(np.int64) - [0, 0, Q]
    lattice = np.array([[*origin, 0, 0, Q]])
    mask = np.arange(RAY_LENGTH)[None] < 1
    features = sample_atlas(atlas, layout, lattice, mask)
    np.testing.assert_array_equal(features[0, :, 0], expected)
    absent = replace(layout, tiles=np.empty((0, 3), int))
    empty = [np.ones(absent.atlas_shape(level), np.float32) for level in range(3)]
    assert not sample_atlas(empty, absent, lattice, mask).any()
