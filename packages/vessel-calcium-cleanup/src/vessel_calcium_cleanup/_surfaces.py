"""Tell solid calcium and curved plaque surfaces from noise by their shape."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ._voxels import FACES, NEIGHBORS, piece_boxes

_PLANE_NEIGHBORS, _PLANE_RADIUS_MM = 32, 1.5
_MINIMUM_PATCH_VOXELS = 9
_QUERY_CHUNK = 2048
_EDGES = np.array([p for p in product((-1, 0, 1), repeat=3) if any(p)], dtype=np.int64)
_U, _V = np.triu_indices(len(_EDGES), 1)
# Two edges span a filled cell only if no lattice point lies inside it.
_PRIMITIVE = np.gcd.reduce(np.abs(np.cross(_EDGES[_U], _EDGES[_V])), axis=1) == 1
_U, _V = _U[_PRIMITIVE], _V[_PRIMITIVE]
_DIAGONALS = _EDGES[_U] + _EDGES[_V]
_CENTROID_OFFSETS, _CENTROID_GROUP = np.unique(_DIAGONALS, axis=0, return_inverse=True)
_CENTROID_ORDER = np.argsort(_CENTROID_GROUP, kind="stable")
_CENTROID_STARTS = np.r_[0, np.flatnonzero(np.diff(_CENTROID_GROUP[_CENTROID_ORDER])) + 1]
_OFFSETS = np.unique(np.concatenate((_EDGES, _DIAGONALS)), axis=0)
_OFFSET_IDS = {tuple(offset): i for i, offset in enumerate(_OFFSETS)}
_QUAD_OFFSETS = tuple(
    np.array([_OFFSET_IDS[tuple(offset)] for offset in vectors])
    for vectors in (_EDGES[_U], _EDGES[_V], _DIAGONALS)
)


def body_support(
    mask: np.ndarray, normal: np.ndarray, spacing: np.ndarray, minimum_bulk_voxels: int
) -> np.ndarray:
    """Keep the parts of a mask that have the shape of calcium and touch normal lumen.

    Pieces of at least ``minimum_bulk_voxels`` keep their solid parts. Every piece keeps its
    surfaces.
    """
    supported = np.zeros_like(mask)
    pieces, _ = ndimage.label(mask, NEIGHBORS)
    for piece, box in enumerate(piece_boxes(pieces, 1), 1):
        body = pieces[box] == piece
        size = np.count_nonzero(body)
        if size < min(minimum_bulk_voxels, _MINIMUM_PATCH_VOXELS):
            continue
        if not np.any(ndimage.binary_dilation(normal[box], NEIGHBORS) & body):
            continue
        kept = np.zeros_like(body)
        if size >= minimum_bulk_voxels:
            kept = body & ndimage.binary_dilation(ndimage.binary_erosion(body, FACES), NEIGHBORS)
        if np.count_nonzero(kept) < size:
            kept[body] |= surface_support(np.argwhere(body), spacing)
        supported[box] |= kept
    return supported


def surface_support(voxels: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Keep the voxels that form filled surface patches.

    A voxel starts a patch if its neighbors spread in a plane, not along a wire, and filled
    lattice cells surround it in that plane. Patches need nine connected voxels.
    """
    if len(voxels) < _MINIMUM_PATCH_VOXELS:
        return np.zeros(len(voxels), dtype=bool)
    counts, flatness, axes = _fit_planes((voxels - voxels[0]) * spacing)
    eligible = (counts >= 6) & (flatness >= 0.2)
    witnesses = _surrounded_cells(voxels, spacing, axes, eligible)
    return _patch_sizes(voxels, witnesses) >= _MINIMUM_PATCH_VOXELS


def _fit_planes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a plane to the neighbors of each point.

    Returns the neighbor counts, the ratio of the two largest variances and the plane axes.
    """
    tree = cKDTree(points)
    parts = [
        _fit_plane_chunk(tree, points, points[start : start + _QUERY_CHUNK])
        for start in range(0, len(points), _QUERY_CHUNK)
    ]
    counts, flatness, axes = map(np.concatenate, zip(*parts, strict=True))
    return counts, flatness, axes


def _fit_plane_chunk(
    tree: cKDTree, points: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances, indices = tree.query(
        centers,
        k=min(_PLANE_NEIGHBORS, len(points)),
        distance_upper_bound=np.nextafter(_PLANE_RADIUS_MM, np.inf),
    )
    valid = np.isfinite(distances)
    count = valid.sum(1)
    neighbors = points[np.where(valid, indices, 0)]
    center = (neighbors * valid[:, :, None]).sum(1) / count[:, None]
    centered = (neighbors - center[:, None]) * valid[:, :, None]
    covariance = np.einsum("nki,nkj->nij", centered, centered) / count[:, None, None]
    variance, eigenvectors = np.linalg.eigh(covariance)
    variance = variance.clip(0)
    largest = np.where(variance[:, 2] > 0, variance[:, 2], 1)
    return count, variance[:, 1] / largest, eigenvectors[:, :, [2, 1]]


def _surrounds_center(valid: np.ndarray, centroids: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Test whether the centroids of filled cells leave no half plane free around a voxel."""
    projected = centroids @ axes
    valid = valid & (np.linalg.norm(projected, axis=2) > 1e-12)
    angles = np.sort(
        np.where(valid, np.arctan2(projected[:, :, 1], projected[:, :, 0]), 100.0), axis=1
    )
    count = valid.sum(1)
    internal = np.where(np.arange(angles.shape[1] - 1) < count[:, None] - 1, np.diff(angles), 0)
    last = angles[np.arange(len(angles)), np.maximum(count - 1, 0)]
    cyclic = angles[:, 0] + 2 * np.pi - last
    return (count >= 3) & (np.maximum(internal.max(1), cyclic) < np.pi - 1e-8)


def _surrounded_cells(
    voxels: np.ndarray, spacing: np.ndarray, axes: np.ndarray, eligible: np.ndarray
) -> np.ndarray:
    """Mark the corners of all filled cells around each eligible voxel that they surround."""
    lower = voxels.min(0) - 2
    shape = voxels.max(0) - lower + 3
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    keys = (voxels - lower) @ strides
    index = np.full(int(np.prod(shape)), -1, dtype=np.int32)
    index[keys] = np.arange(len(keys))
    centroids = _CENTROID_OFFSETS * spacing / 2
    centers = np.flatnonzero(eligible)
    support = np.zeros(len(voxels), dtype=bool)
    for start in range(0, len(centers), _QUERY_CHUNK):
        selected = centers[start : start + _QUERY_CHUNK]
        neighbors = index[keys[selected, None] + _OFFSETS @ strides]
        filled = np.logical_and.reduce([neighbors[:, corner] >= 0 for corner in _QUAD_OFFSETS])
        filled_centroids = np.logical_or.reduceat(
            filled[:, _CENTROID_ORDER], _CENTROID_STARTS, axis=1
        )
        surrounded = _surrounds_center(filled_centroids, centroids, axes[selected])
        support[selected[surrounded]] = True
        for corner in _QUAD_OFFSETS:
            support[neighbors[surrounded][:, corner][filled[surrounded]]] = True
    return support


def _patch_sizes(voxels: np.ndarray, marked: np.ndarray) -> np.ndarray:
    """Give each marked voxel the size of its connected patch, and all others zero."""
    lower = voxels.min(0)
    volume = np.zeros(voxels.max(0) - lower + 1, dtype=bool)
    volume[tuple((voxels[marked] - lower).T)] = True
    patches, _ = ndimage.label(volume, NEIGHBORS)
    sizes = np.bincount(patches.ravel())
    sizes[0] = 0
    return sizes[patches[tuple((voxels - lower).T)]]
