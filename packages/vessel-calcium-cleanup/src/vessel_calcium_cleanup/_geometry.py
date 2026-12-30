"""Topology needed for bulk and normal-lumen contact qualification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._types import BoolArray, IntArray, SparseROI


@dataclass(frozen=True, slots=True, eq=False)
class ComponentGeometry:
    labels: IntArray
    interior: BoolArray
    bulk: BoolArray
    normal_contact: BoolArray


def component_boxes(labels: IntArray) -> list[tuple[slice, ...]]:
    """Bound the voxels of every component numbered by ``ndimage.label``."""
    return cast(list[tuple[slice, ...]], ndimage.find_objects(labels))


def padded(bounds: tuple[slice, ...], margin: int | np.ndarray) -> tuple[slice, ...]:
    """Grow a bounding box by ``margin`` voxels per side, from the start of the grid."""
    return tuple(
        slice(max(axis.start - pad, 0), axis.stop + pad)
        for axis, pad in zip(bounds, np.broadcast_to(margin, len(bounds)), strict=True)
    )


def component_groups(labels: np.ndarray) -> list[np.ndarray]:
    """Group input positions once, preserving their original order within each label."""
    if not len(labels):
        return []
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def component_geometry(roi: SparseROI, *, candidate_bounds: bool = False) -> ComponentGeometry:
    """Measure topology and contact; candidate bounds restrict meaningful outputs to candidates."""
    coordinates = roi.coordinates_zyx
    active = roi.candidate if candidate_bounds else roi.candidate | roi.lumen
    if not active.any():
        zero = np.zeros(len(coordinates), bool)
        return ComponentGeometry(np.zeros(len(coordinates), np.int32), zero, zero, zero)
    occupied = coordinates if active.all() else coordinates[active]
    lower, upper = occupied.min(0) - 1, occupied.max(0) + 2
    in_box = (
        slice(None)
        if len(occupied) == len(coordinates)
        else np.all((coordinates >= lower) & (coordinates < upper), axis=1)
    )
    key = tuple((coordinates[in_box] - lower).T)
    shape = tuple(upper - lower)
    candidate, lumen = np.zeros(shape, bool), np.zeros(shape, bool)
    candidate[key], lumen[key] = roi.candidate[in_box], roi.lumen[in_box]
    faces = ndimage.generate_binary_structure(3, 1)
    full = ndimage.generate_binary_structure(3, 3)
    labels, _ = ndimage.label(candidate, full)
    interior = ndimage.binary_erosion(candidate, structure=faces, border_value=0)
    bulk = ndimage.binary_dilation(interior, structure=full, border_value=0) & candidate
    contact = ndimage.binary_dilation(lumen, structure=full)
    if isinstance(in_box, slice):
        return ComponentGeometry(labels[key], interior[key], bulk[key], contact[key])
    return ComponentGeometry(
        _scatter(labels[key], in_box),
        _scatter(interior[key], in_box),
        _scatter(bulk[key], in_box),
        _scatter(contact[key], in_box),
    )


def _scatter[T: np.generic](values: NDArray[T], positions: BoolArray) -> NDArray[T]:
    """Place bounding-box values at their ROI positions; all other positions stay zero."""
    sparse = np.zeros(len(positions), dtype=values.dtype)
    sparse[positions] = values
    return sparse


def label_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Label native 26-connectivity using bounded local storage.

    Compact bodies use SciPy's lattice labeler. Wide sparse bodies use its
    bounded-degree spatial graph, without allocating their bounding volume.
    """
    if not len(coordinates):
        return np.empty(0, np.int32)
    lower = coordinates.min(axis=0)
    shape = coordinates.max(axis=0) - lower + 1
    volume = int(np.prod(shape))
    if volume <= min(4 * len(coordinates), 1_048_576):
        key = tuple((coordinates - lower).T)
        mask = np.zeros(tuple(shape), bool)
        mask[key] = True
        labels, _ = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 3))
        return labels[key] - 1
    pairs = cKDTree(coordinates).query_pairs(
        np.nextafter(np.sqrt(3), np.inf), output_type="ndarray"
    )
    graph = coo_array(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])),
        shape=(len(coordinates), len(coordinates)),
    ).tocsr()
    return connected_components(graph, directed=False)[1]
