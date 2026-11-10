"""NumPy specifications of the atlas store and context sampling kernels.

``build_atlas`` keeps each encoded tile's level cores in slot order.
``sample_atlas`` evaluates ``grid_sample(mode="bilinear", align_corners=False,
padding_mode="zeros")`` of every level at the rays' unrounded sample positions,
which training applies to its per-patch crop. Positions split into integer voxels
and Q16 fractions, and integer division by the stride separates the lattice cell
from the trilinear weight, so large coordinates keep every fraction bit. Corners
in absent tiles or outside the region contribute nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import product

import numpy as np
from ray_patch_inference.constants import RAY_LENGTH
from vessel_rays.geometry import FIXED_POINT_SCALE

from .tiles import TileLayout


def build_atlas(
    layout: TileLayout, encoded: Iterable[Sequence[np.ndarray]]
) -> tuple[np.ndarray, ...]:
    """Stack the kept cores of each tile's ``[1, channels, *level_shape]`` levels by slot.

    Cores are copied as they arrive, so no encoded tile outlives its iteration.
    """
    cores: list[list[np.ndarray]] = [[] for _ in layout.grid_strides]
    for levels in encoded:
        for level, (grid, kept) in enumerate(zip(levels, cores, strict=True)):
            kept.append(np.array(grid[0][(slice(None), *layout.core_window(level))], np.float32))
    atlas = tuple(np.stack(kept) for kept in cores)
    if any(cells.shape != layout.atlas_shape(level) for level, cells in enumerate(atlas)):
        raise ValueError("Encoded tiles do not match the tile layout")
    return atlas


def sample_atlas(
    atlas: Sequence[np.ndarray], layout: TileLayout, lattice_fp: np.ndarray, ray_mask: np.ndarray
) -> np.ndarray:
    """Return ``context_features`` [rays, levels * channels, RAY_LENGTH], zero where masked.

    ``lattice_fp`` holds each ray's source-frame Q16 origin and step; sample ``k``
    lies at ``origin + (k + 1) * step``. Corner weights multiply in Z, Y, X order
    and accumulate over corners in ZYX bit order, as the kernel does.
    """
    lattice = np.asarray(lattice_fp, dtype=np.int64)
    rays, samples = np.nonzero(ray_mask)
    position = lattice[rays, :3] + (samples[:, None] + 1) * lattice[rays, 3:]
    offset = (position >> 16) - np.asarray(layout.region_lower)
    fraction = (position & 65535).astype(np.float32) / np.float32(FIXED_POINT_SCALE)
    slots = layout.slot_grid()
    features = np.zeros((len(ray_mask), len(atlas), layout.channels, RAY_LENGTH), np.float32)
    for level, (cells, stride, core) in enumerate(
        zip(atlas, layout.grid_strides, layout.core_shapes, strict=True)
    ):
        base = offset // np.asarray(stride)
        upper = ((offset - base * stride).astype(np.float32) + fraction) / np.asarray(
            stride, np.float32
        )
        total = np.zeros((len(rays), layout.channels), np.float32)
        for corner in product((0, 1), repeat=3):
            tile, local = np.divmod(base + corner, np.asarray(core))
            inside = np.all((tile >= 0) & (tile < layout.region_tiles), axis=1)
            slot = np.full(len(rays), -1)
            slot[inside] = slots[tuple(tile[inside].T)]
            present = slot >= 0
            weights = np.where(corner, upper, np.float32(1) - upper)
            weight = weights[:, 0] * weights[:, 1] * weights[:, 2]
            z, y, x = local[present].T
            total[present] += weight[present, None] * cells[slot[present], :, z, y, x]
        features[rays, level, :, samples] = total
    return features.reshape(len(ray_mask), -1, RAY_LENGTH)
