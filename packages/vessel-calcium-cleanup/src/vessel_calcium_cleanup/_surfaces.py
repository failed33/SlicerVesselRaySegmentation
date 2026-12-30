"""Local physical surface support for bulk, thin sheets and curved candidate rims."""

from __future__ import annotations

from itertools import product
from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from ._geometry import label_coordinates
from ._types import BoolArray

_NEIGHBORS = 32
_QUERY_CHUNK = 2048
_EDGES = np.array([p for p in product((-1, 0, 1), repeat=3) if any(p)], dtype=np.int64)
_U, _V = np.triu_indices(len(_EDGES), 1)
# Primitive cells have no missing interior lattice point, unlike hollow diamonds.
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


def _local_covariance(
    points: np.ndarray, radius_mm: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bound query/moment storage by chunk size times the fixed neighbor cap."""
    tree = cKDTree(points)
    counts = np.zeros(len(points), dtype=np.int16)
    ratios = np.zeros(len(points))
    axes = np.zeros((len(points), 3, 2))
    for start in range(0, len(points), _QUERY_CHUNK):
        stop = min(start + _QUERY_CHUNK, len(points))
        distances, indices = cast(
            tuple[np.ndarray, np.ndarray],
            tree.query(
                points[start:stop],
                k=min(_NEIGHBORS, len(points)),
                distance_upper_bound=np.nextafter(radius_mm, np.inf),
                workers=4 if stop - start >= _QUERY_CHUNK else 1,
            ),
        )
        if distances.ndim == 1:
            distances, indices = distances[:, None], indices[:, None]
        valid = np.isfinite(distances)
        count = valid.sum(1)
        neighbors = points[np.where(valid, indices, 0)]
        center = (neighbors * valid[:, :, None]).sum(1) / count[:, None]
        centered = (neighbors - center[:, None]) * valid[:, :, None]
        covariance = np.einsum("nki,nkj->nij", centered, centered) / count[:, None, None]
        variance, eigenvectors = np.linalg.eigh(covariance)
        variance = variance.clip(0)
        scale = np.where(variance[:, 2] > 0, variance[:, 2], 1)
        counts[start:stop] = count
        ratios[start:stop] = variance[:, 1] / scale
        axes[start:stop] = eigenvectors[:, :, [2, 1]]
    return counts, ratios, axes


def _surrounds_center(valid: np.ndarray, centroids: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Require incident cell centroids to surround zero in the physical tangent plane."""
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


def _plaquette_support(
    coordinates: np.ndarray, spacing: np.ndarray, axes: np.ndarray, eligible: np.ndarray
) -> np.ndarray:
    """Retain actual vertices of surrounding filled cells, never reconstructing wires."""
    lower = coordinates.min(0) - 2
    shape = coordinates.max(0) - lower + 3
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    keys = (coordinates - lower) @ strides
    # Dense local lattice lookup mirrors the GPU's direct buffer addressing.
    # Bound scratch to 8 MiB; sparse or very wide bodies keep sorted lookup.
    index: np.ndarray | tuple[np.ndarray, np.ndarray]
    if int(np.prod(shape)) <= min(8 * len(keys), 1_048_576):
        index = np.full(int(np.prod(shape)), -1, dtype=np.int64)
        index[keys] = np.arange(len(keys))
    else:
        order = np.argsort(keys)
        index = (keys[order], order)
    offsets = _OFFSETS @ strides
    centroids = _CENTROID_OFFSETS * spacing / 2
    centers = np.flatnonzero(eligible)
    support = np.zeros(len(coordinates), bool)
    for start in range(0, len(centers), _QUERY_CHUNK):
        selected = centers[start : start + _QUERY_CHUNK]
        queries = keys[selected, None] + offsets
        if isinstance(index, tuple):
            sorted_keys, order = index
            positions = np.searchsorted(sorted_keys, queries).clip(max=len(keys) - 1)
            present = sorted_keys[positions] == queries
            neighbors = order[positions]
        else:
            neighbors = index[queries]
            present = neighbors >= 0
        valid = (
            present[:, _QUAD_OFFSETS[0]]
            & present[:, _QUAD_OFFSETS[1]]
            & present[:, _QUAD_OFFSETS[2]]
        )
        centroid_valid = np.logical_or.reduceat(valid[:, _CENTROID_ORDER], _CENTROID_STARTS, axis=1)
        surrounded = _surrounds_center(centroid_valid, centroids, axes[selected])
        support[selected[surrounded]] = True
        neighbors = neighbors[surrounded]
        for offset_ids in _QUAD_OFFSETS:
            support[neighbors[:, offset_ids][valid[surrounded]]] = True
    return support


def _connected_patch_sizes(coordinates: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Count witness patches with native 26-connectivity and sparse, bounded-degree edges."""
    sizes = np.zeros(len(coordinates), dtype=np.int64)
    selected = np.flatnonzero(support)
    if selected.size:
        labels = label_coordinates(coordinates[selected])
        sizes[selected] = np.bincount(labels)[labels]
    return sizes


def coherent_surface_support(coordinates: np.ndarray, spacing: np.ndarray) -> BoolArray:
    """Keep filled connected patches using the reviewed fixed geometric settings.

    At most 32 candidate centers within 1.5 mm define a local tangent plane.
    Six neighbors, middle/maximum variance of at least 0.2, surrounding primitive
    lattice cells and nine connected witness vertices are required. Only actual
    vertices are retained; wires are never reconstructed into a surface.
    """
    if len(coordinates) < 9:
        return np.zeros(len(coordinates), bool)
    coordinates = coordinates.astype(np.int64, copy=False)
    points = (coordinates - coordinates[0]) * spacing
    counts, ratios, axes = _local_covariance(points, 1.5)
    eligible = (counts >= 6) & (ratios >= 0.2)
    witnesses = _plaquette_support(coordinates, spacing, axes, eligible)
    return _connected_patch_sizes(coordinates, witnesses) >= 9
