"""Robust native-cell statistics used by distribution transport."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import ndimage

BIN_EDGES = np.arange(-200.0, 1220.0, 20.0)


def cell_of(indices: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Group voxels into ``stride^3`` blocks; return a cell id per voxel and the blocks.

    One cell per *occupied* block, so a vessel one voxel across still gets its own
    cells rather than being averaged into whatever shares its bounding box.
    """
    blocks = indices // stride
    if not len(blocks):
        return np.empty(0, np.intp), blocks
    lower = blocks.min(axis=0)
    shape = tuple(int(size) for size in blocks.max(axis=0) - lower + 1)
    keys = np.ravel_multi_index((blocks - lower).T, shape)
    # A compact local lattice can be indexed directly without sorting voxels.
    # Keep storage proportional to the observed input on sparse wide lattices.
    if math.prod(shape) <= 4 * len(keys):
        occupied = np.flatnonzero(np.bincount(keys))
        lookup = np.empty(math.prod(shape), np.intp)
        lookup[occupied] = np.arange(len(occupied))
        return lookup[keys], np.column_stack(np.unravel_index(occupied, shape)) + lower
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return inverse.astype(np.intp, copy=False), blocks[first]


def caliber_mm(mask: np.ndarray, spacing: Sequence[float] | np.ndarray) -> np.ndarray:
    """Distance to the nearest non-mask voxel — local vessel radius, in mm."""
    return np.asarray(ndimage.distance_transform_edt(mask, sampling=spacing), dtype=np.float32)


def relative_depth(
    mask: np.ndarray, spacing: Sequence[float] | np.ndarray, window: int
) -> np.ndarray:
    """Position across the vessel: 0 at the wall, 1 on the centreline.

    Absolute millimetres cannot express "at the wall", because 1.5 mm deep is the
    wall of an aorta and the centre of a carotid — and plaque concentrates in the
    large vessels where that conflation is worst. Dividing by the local radius,
    taken as the largest depth within ``window`` voxels, makes the number mean the
    same thing at every calibre.
    """
    bounds = ndimage.find_objects(mask, max_label=1)[0]
    if bounds is None:
        return np.zeros(mask.shape, np.float32)
    # Include existing background, but never invent zeros beyond a context edge.
    bounds = tuple(
        slice(max(0, part.start - 1), min(size, part.stop + 1))
        for part, size in zip(bounds, mask.shape, strict=True)
    )
    depth = caliber_mm(mask[bounds], spacing)
    radius = ndimage.maximum_filter(depth, size=window)
    relative = np.divide(depth, radius, out=np.zeros_like(depth), where=radius > 0)
    if relative.shape == mask.shape:
        return relative
    result = np.zeros(mask.shape, np.float32)
    result[bounds] = relative
    return result
