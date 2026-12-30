"""Connected bulk and filled-surface qualification on the native grid."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from ._geometry import component_geometry, component_groups, label_coordinates
from ._surfaces import coherent_surface_support
from ._types import BoolArray, SparseROI

DENSE_RATIO = 1.1


def local_lumen_hu(roi: SparseROI) -> np.ndarray:
    """Median of up to 16 nearby GT lumen voxels; require four within 3 mm."""
    reference = np.full(len(roi.hu), np.nan)
    lumen_count = int(np.count_nonzero(roi.lumen))
    if lumen_count < 4 or not roi.candidate.any():
        return reference
    tree = cKDTree(roi.coordinates_zyx[roi.lumen] * roi.spacing_zyx)
    distance, index = tree.query(
        roi.coordinates_zyx[roi.candidate] * roi.spacing_zyx,
        k=min(16, lumen_count),
        distance_upper_bound=3.0,
        workers=4 if np.count_nonzero(roi.candidate) >= 2048 else 1,
    )
    values = roi.hu[roi.lumen][np.minimum(index, lumen_count - 1)].astype(float)
    values[~np.isfinite(distance)] = np.nan
    enough = np.isfinite(values).sum(1) >= 4
    chosen = np.flatnonzero(roi.candidate)[enough]
    reference[chosen] = np.nanmedian(values[enough], axis=1)
    return reference


def sparse_components(indices: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """26-connected labels on sorted unique source indices, without a source-sized mask."""
    if not len(indices):
        return np.empty(0, np.int32)
    coordinates = np.column_stack(np.unravel_index(indices, shape))
    return label_coordinates(coordinates)


def body_support(
    roi: SparseROI,
    *,
    dense: BoolArray,
    min_bulk_voxels: int,
) -> BoolArray:
    """Qualify dense connected bodies that contain a candidate and contact normal lumen."""
    active = np.zeros(len(dense), bool)
    if not dense.any():
        return active
    geometry = component_geometry(replace(roi, candidate=dense), candidate_bounds=True)
    indices = np.flatnonzero(dense)
    for group in component_groups(geometry.labels[indices]):
        selected = indices[group]
        if not roi.candidate[selected].any() or not geometry.normal_contact[selected].any():
            continue
        bulk = geometry.bulk[selected]
        if len(selected) >= min_bulk_voxels:
            active[selected] = bulk
            if bulk.all():
                continue
        active[selected] |= coherent_surface_support(roi.coordinates_zyx[selected], roi.spacing_zyx)
    return active
