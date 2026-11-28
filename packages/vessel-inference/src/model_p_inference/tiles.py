"""The request's tile lattice of ModelP's encode-once context pyramid.

Tiles partition the source grid into cubes of ``core`` voxels from voxel 0. A
tile's encoder input is its core extended by ``halo`` voxels on every side,
cropped with ``context.crop_context``. Core and halo are multiples of every
level's cumulative stride ``s``, so encoder level ``l`` places its feature ``g`` at
source voxel ``g * s`` in every tile, as in training's aligned crops, and a tile
keeps ``core / s`` features per axis starting ``halo / s`` in from each face.

The region is the box of touched tiles; its slot grid holds the atlas slot of each
touched tile and -1 elsewhere. Atlas level ``l`` stores the kept cores as
``[slots, channels, *core_shapes[l]]`` float32.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
from ray_patch_inference.constants import RAY_LENGTH
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.sampling import physical_lengths

from .context import Triple, ray_boxes

# Signed 32-bit offsets address the slot grid and every atlas level on the device.
_INDEX_LIMIT = 2**31
# Rays per physical-prefix batch, bounding its int64 sample positions to about 3 MB.
_PREFIX_BATCH = 1024


def grid_strides(spatial_strides: Sequence[Sequence[int]]) -> tuple[Triple, ...]:
    """Return each encoder level's cumulative ZYX stride; the native level has stride 1."""
    strides, cumulative = [], (1, 1, 1)
    for stride in [(1, 1, 1), *spatial_strides]:
        z, y, x = (a * b for a, b in zip(cumulative, stride, strict=True))
        cumulative = (z, y, x)
        strides.append(cumulative)
    return tuple(strides)


@dataclass(frozen=True, eq=False)
class TileLayout:
    """Touched tiles in slot order, their region and the atlas geometry they imply."""

    core: int
    halo: int
    grid_strides: tuple[Triple, ...]
    channels: int
    region_lower: Triple
    region_tiles: Triple
    tiles: np.ndarray

    @property
    def slots(self) -> int:
        return len(self.tiles)

    @property
    def input_shape(self) -> Triple:
        side = self.core + 2 * self.halo
        return side, side, side

    @property
    def level_shapes(self) -> tuple[Triple, ...]:
        """Each encoder level's grid over one tile input."""
        return tuple(_divide(self.input_shape, stride) for stride in self.grid_strides)

    @property
    def core_shapes(self) -> tuple[Triple, ...]:
        return tuple(_divide((self.core,) * 3, stride) for stride in self.grid_strides)

    def atlas_shape(self, level: int) -> tuple[int, ...]:
        return self.slots, self.channels, *self.core_shapes[level]

    def core_window(self, level: int) -> tuple[slice, slice, slice]:
        """Return the kept core within one tile's level grid."""
        z, y, x = (
            slice(offset, offset + size)
            for offset, size in zip(
                _divide((self.halo,) * 3, self.grid_strides[level]),
                self.core_shapes[level],
                strict=True,
            )
        )
        return z, y, x

    def input_lower(self, slot: int) -> np.ndarray:
        """Return the source voxel of a tile's encoder input."""
        return np.asarray(self.region_lower) + self.tiles[slot] * self.core - self.halo

    def slot_grid(self) -> np.ndarray:
        """Return the int32 slot of every region tile, -1 where no tile is encoded."""
        grid = np.full(self.region_tiles, -1, np.int32)
        grid[tuple(self.tiles.T)] = np.arange(self.slots, dtype=np.int32)
        return grid


def plan_tiles(
    origin_fp: np.ndarray,
    step_fp: np.ndarray,
    lengths: np.ndarray,
    *,
    core: int,
    halo: int,
    spatial_strides: Sequence[Sequence[int]],
    channels: int,
) -> TileLayout:
    """Return the tiles whose cores intersect a valid ray's box widened by the coarsest stride.

    Every trilinear corner a valid sample reads, at every level, lies within one
    coarsest stride of the sample and so inside a touched core. Sizes the device
    addresses with signed 32-bit offsets are rejected before any allocation.
    """
    strides = grid_strides(spatial_strides)
    coarsest = np.asarray(strides[-1])
    if np.any(core % coarsest) or np.any(halo % coarsest) or core < 1 or halo < 0:
        raise ValueError("ModelP tile core and halo must be multiples of the cumulative stride")
    low, high = ray_boxes(origin_fp, step_fp, lengths)
    first, last = (low - coarsest) // core, (high + coarsest) // core
    lower = first.min(axis=0)
    shape = last.max(axis=0) - lower + 1
    if prod(int(size) + 1 for size in shape) >= _INDEX_LIMIT:
        raise OverflowError("GPU context tiles require a region of fewer than 2**31 tiles")
    # Count the boxes covering each tile with a 3D difference array.
    cover = np.zeros(shape + 1, np.int64)
    for corner in product((0, 1), repeat=3):
        index = np.where(corner, last + 1, first) - lower
        np.add.at(cover, tuple(index.T), (-1) ** sum(corner))
    for axis in range(3):
        np.cumsum(cover, axis=axis, out=cover)
    tiles = np.argwhere(cover[:-1, :-1, :-1] > 0)
    if len(tiles) * channels * core**3 >= _INDEX_LIMIT:
        raise OverflowError("GPU context atlas requires fewer than 2**31 values per level")
    region_lower = _triple(lower * core)
    return TileLayout(core, halo, strides, channels, region_lower, _triple(shape), tiles)


def request_tiles(
    lattice_fp: np.ndarray,
    volume_shape: Sequence[int],
    *,
    core: int,
    halo: int,
    spatial_strides: Sequence[Sequence[int]],
    channels: int,
) -> TileLayout:
    """Plan the tiles of a request's Q16 rays, each valid up to its first volume exit."""
    shape = _triple(volume_shape)
    lengths = np.concatenate(
        [
            physical_lengths(
                lattice_fp[start : start + _PREFIX_BATCH], shape, RAY_LENGTH, FIXED_POINT_SCALE
            )
            for start in range(0, len(lattice_fp), _PREFIX_BATCH)
        ]
    )
    return plan_tiles(
        lattice_fp[:, :3],
        lattice_fp[:, 3:],
        lengths,
        core=core,
        halo=halo,
        spatial_strides=spatial_strides,
        channels=channels,
    )


def _divide(shape: Sequence[int], stride: Sequence[int]) -> Triple:
    return _triple(np.asarray(shape) // np.asarray(stride))


def _triple(values: Sequence[int] | np.ndarray) -> Triple:
    z, y, x = (int(value) for value in values)
    return z, y, x
