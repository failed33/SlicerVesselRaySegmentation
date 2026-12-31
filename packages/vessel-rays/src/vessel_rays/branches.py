"""Assign segmentation voxels to their nearest centerline branch."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from .lattice import inside_volume


def bounding_box(mask: np.ndarray) -> tuple[slice, ...]:
    """Bound the true voxels of a ZYX mask; an empty mask gives empty slices."""
    planes = np.flatnonzero(mask.any(axis=(1, 2)))
    if not len(planes):
        return (slice(0, 0),) * 3
    slab = slice(int(planes[0]), int(planes[-1]) + 1)
    footprint = mask[slab].any(axis=0)
    rows, columns = (np.flatnonzero(footprint.any(axis=axis)) for axis in (1, 0))
    return (
        slab,
        slice(int(rows[0]), int(rows[-1]) + 1),
        slice(int(columns[0]), int(columns[-1]) + 1),
    )


def compute_branch_volume(
    foreground: np.ndarray, paths: Sequence[ArrayLike], spacing_zyx: ArrayLike
) -> np.ndarray:
    """Assign each voxel of a Boolean mask to its physically nearest ordered ZYX path.

    The int16 result holds zero-based path indices, and -1 outside the mask.
    """
    if len(paths) > np.iinfo(np.int16).max:
        raise ValueError("Branch count exceeds the signed int16 ownership format")
    owners = np.full(foreground.shape, -1, dtype=np.int16)
    drawn = [_path_voxels(np.asarray(path, dtype=np.float64)) for path in paths]
    drawn = [voxels[inside_volume(voxels, foreground.shape)] for voxels in drawn]
    box = bounding_box(foreground)
    if not any(map(len, drawn)) or not box[0].stop:
        return owners

    # The nearest path voxel of any mask voxel lies in the box of both.
    corners = [[axis.start for axis in box], [axis.stop - 1 for axis in box]]
    points = np.vstack([*drawn, corners])
    lower = points.min(axis=0)
    box = tuple(map(slice, lower, points.max(axis=0) + 1))
    inside = foreground[box]
    branches = np.full(inside.shape, -1, dtype=np.int16)
    for branch, voxels in enumerate(drawn):  # Later paths win shared voxels.
        branches[tuple((voxels - lower).T)] = branch
    nearest = ndimage.distance_transform_edt(
        branches < 0, sampling=np.asarray(spacing_zyx), return_distances=False, return_indices=True
    )
    owners[box][inside] = branches[tuple(np.asarray(nearest)[:, inside])]
    return owners


def _path_voxels(path: np.ndarray) -> np.ndarray:
    """Round ordered ZYX vertices, filling segments longer than one voxel at half-voxel steps.

    Voxel-adjacent paths keep exactly their vertices; sparse paths are rasterized so that
    every traversed voxel seeds the path's ownership.
    """
    deltas = np.diff(path, axis=0)
    spans = np.abs(deltas).max(axis=1, initial=0.0)
    counts = np.where(spans > 1, np.ceil(2 * spans), 1).astype(np.intp)
    segment = np.repeat(np.arange(len(deltas)), counts)
    step = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + 1
    fraction = step / np.repeat(counts, counts)
    points = np.vstack([path[:1], path[segment] + fraction[:, None] * deltas[segment]])
    return np.rint(points).astype(np.intp)
