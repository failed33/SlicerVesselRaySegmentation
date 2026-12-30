"""Assign segmentation voxels to their nearest centerline branch."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage


def bounding_box(mask: np.ndarray) -> tuple[slice, ...]:
    """Bound the true voxels of a ZYX mask; an empty mask gives empty slices."""
    occupied = (np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
    return tuple(
        slice(int(axis[0]), int(axis[-1]) + 1) if len(axis) else slice(0, 0) for axis in occupied
    )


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


def _path_labels(shape: tuple[int, ...], paths: Sequence[ArrayLike]) -> np.ndarray:
    """Draw each path with its one-based index; later paths win shared voxels."""
    labels = np.zeros(shape, dtype=np.int32)
    for index, path in enumerate(paths, start=1):
        voxels = _path_voxels(np.asarray(path, dtype=np.float64))
        voxels = voxels[((voxels >= 0) & (voxels < shape)).all(axis=1)]
        labels[tuple(voxels.T)] = index
    return labels


def compute_branch_volume(
    foreground: np.ndarray,
    paths: Sequence[ArrayLike],
    spacing_zyx: Sequence[float] | None = None,
) -> np.ndarray:
    """Assign each foreground voxel to its nearest ordered ZYX path.

    Distances are physical with ``spacing_zyx`` and count voxels without it. The int16
    result holds zero-based path indices, and -1 outside the foreground.
    """
    if len(paths) > np.iinfo(np.int16).max:
        raise ValueError("Branch count exceeds the signed int16 ownership format")
    owners = np.full(foreground.shape, -1, dtype=np.int16)
    labels, inside = _path_labels(foreground.shape, paths), foreground > 0
    if not labels.any():
        return owners

    # The nearest path voxel of any foreground voxel lies in the box of both.
    box = bounding_box(inside | (labels > 0))
    labels, inside = labels[box], inside[box]
    nearest = ndimage.distance_transform_edt(
        labels == 0, sampling=spacing_zyx, return_distances=False, return_indices=True
    )
    owners[box][inside] = (labels[tuple(np.asarray(nearest))][inside] - 1).astype(np.int16)
    return owners
