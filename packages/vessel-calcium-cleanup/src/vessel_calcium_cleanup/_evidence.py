"""Judge the voxels of one branch by the HU of its lumen, their shape and the rays."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from vessel_rays.lattice import inside_volume

from ._graph import build_cell_graph, spread
from ._rays import RaySamples, find_rise
from ._settings import CalciumSettings
from ._surfaces import body_support

_DENSE_RATIO = 1.1
_DEPTH_WINDOW = 9
_LUMEN_NEIGHBORS, _MINIMUM_NEIGHBORS, _LUMEN_REACH_MM = 16, 4, 3.0


@dataclass(frozen=True)
class Region:
    """The voxels of one branch inside a box. Values per voxel follow the ZYX order of ``mask``."""

    mask: np.ndarray
    hu: np.ndarray
    voxels: np.ndarray
    """Coordinates on a grid whose origin is a corner of the HU cells."""
    spacing: np.ndarray

    def volume(self, values: np.ndarray) -> np.ndarray:
        """Put Boolean values back into the box."""
        volume = np.zeros(self.mask.shape, dtype=bool)
        volume[self.mask] = values
        return volume

    def rows_at(self, voxels: np.ndarray) -> np.ndarray:
        """Number the given box voxels in the order of ``mask``, with -1 outside it."""
        numbers = np.full(self.mask.shape, -1, dtype=np.int32)
        numbers[self.mask] = np.arange(len(self.hu))
        rows = np.full(len(voxels), -1, dtype=np.int32)
        inside = inside_volume(voxels, self.mask.shape)
        rows[inside] = numbers[tuple(voxels[inside].T)]
        return rows


@dataclass(frozen=True)
class Evidence:
    """Classify voxels as certain calcium, probable calcium or normal lumen."""

    seed: np.ndarray
    growth: np.ndarray
    normal: np.ndarray

    def at(self, rows: np.ndarray) -> Evidence:
        return Evidence(self.seed[rows], self.growth[rows], self.normal[rows])


def gather_evidence(
    region: Region, samples: RaySamples, sample_rows: np.ndarray, settings: CalciumSettings
) -> Evidence:
    """Classify the voxels of a region.

    ``sample_rows`` holds the region voxel of every ray sample, and -1 outside the region.
    """
    anchors = _certain_lumen(region, sample_rows[samples.stable], settings)
    if np.count_nonzero(anchors) < settings.graph_anchor_voxels:
        nothing = np.zeros_like(anchors)
        return Evidence(nothing, nothing, anchors)
    levels = _compare_with_lumen(region, anchors, settings)

    reference = levels.lumen_hu.copy()
    unknown = np.flatnonzero(np.isnan(reference))
    reference[unknown] = _nearby_lumen_hu(region, anchors, unknown)
    dense = ~anchors & (reference > 0) & (region.hu > _DENSE_RATIO * reference)
    normal = ((levels.certified & ~levels.weak) | anchors) & ~dense
    solid = body_support(
        region.volume(dense), region.volume(normal), region.spacing, settings.minimum_bulk_voxels
    )[region.mask]
    votes = _count_rises(samples, sample_rows, normal, solid, reference, settings)
    return Evidence(
        seed=solid & levels.strong & levels.certified,
        growth=dense & (levels.weak | (votes >= settings.ray_min_origins)),
        normal=normal,
    )


def _certain_lumen(
    region: Region, stable_rows: np.ndarray, settings: CalciumSettings
) -> np.ndarray:
    """Mark deep voxels with stable ray samples, and deep voxels of similar HU near them."""
    deep = _relative_depth(region) >= settings.anchor_min_depth
    anchors = np.zeros(len(deep), dtype=bool)
    anchors[stable_rows[stable_rows >= 0]] = True
    anchors &= deep
    anchors &= ~_bright_outliers(region, anchors, settings)
    others = np.flatnonzero(deep & ~anchors)
    reference = _nearby_lumen_hu(region, anchors, others)
    tolerance = np.maximum(
        np.abs(reference) * settings.rays.stable_max_deviation_fraction,
        settings.rays.stable_min_tolerance_hu,
    )
    anchors[others[np.abs(region.hu[others] - reference) < tolerance]] = True
    return anchors


def _relative_depth(region: Region) -> np.ndarray:
    """Scale each voxel's depth from 0 at the vessel wall to 1 at the center nearby.

    Unlike millimetres, this means the same in wide and narrow vessels.
    """
    depth = np.asarray(
        ndimage.distance_transform_edt(region.mask, sampling=region.spacing), dtype=np.float32
    )
    radius = ndimage.maximum_filter(depth, size=_DEPTH_WINDOW)
    return depth[region.mask] / radius[region.mask]


def _bright_outliers(region: Region, anchors: np.ndarray, settings: CalciumSettings) -> np.ndarray:
    """Mark anchors that a wide HU gap separates from the others of their vessel piece.

    Rays that start inside plaque are stable too; without this, plaque would define its own
    normal HU. A continuous range of contrast has no such gap.
    """
    outliers = np.zeros_like(anchors)
    pieces = ndimage.label(region.mask)[0][region.mask]
    for piece in np.unique(pieces[anchors]):
        rows = np.flatnonzero(anchors & (pieces == piece))
        if len(rows) < settings.graph_anchor_voxels:
            continue
        values = region.hu[rows]
        median = np.median(values)
        mad = max(float(np.median(np.abs(values - median))), settings.graph.min_mad)
        margin = max(settings.graph.calcium_mad * mad, settings.graph.calcium_floor_hu)
        ordered = np.sort(values)
        widths = np.diff(ordered)
        gaps = np.flatnonzero((widths > margin) & (ordered[1:] > median + margin))
        if len(gaps):
            outliers[rows[values > ordered[gaps[np.argmax(widths[gaps])]]]] = True
    return outliers


def _nearby_lumen_hu(region: Region, lumen: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Take the median HU of the lumen voxels nearest to each row, NaN if there are too few."""
    result = np.full(len(rows), np.nan)
    count = int(np.count_nonzero(lumen))
    if count < _MINIMUM_NEIGHBORS or not len(rows):
        return result
    distance, index = cKDTree(region.voxels[lumen] * region.spacing).query(
        region.voxels[rows] * region.spacing,
        k=min(_LUMEN_NEIGHBORS, count),
        distance_upper_bound=_LUMEN_REACH_MM,
    )
    enough = np.isfinite(distance[:, _MINIMUM_NEIGHBORS - 1])
    values = np.append(region.hu[lumen].astype(float), np.nan)[index[enough]]
    result[enough] = np.nanmedian(values, axis=1)
    return result


@dataclass(frozen=True)
class _Levels:
    """Compare every voxel with the lumen HU that reaches it along the branch."""

    lumen_hu: np.ndarray
    """NaN where no lumen HU arrives."""
    certified: np.ndarray
    strong: np.ndarray
    weak: np.ndarray


def _compare_with_lumen(region: Region, anchors: np.ndarray, settings: CalciumSettings) -> _Levels:
    limits = settings.graph
    graph = build_cell_graph(region.mask, region.voxels, region.hu, anchors, limits)
    support = np.bincount(graph.cells[anchors], minlength=len(graph.median))
    sources = np.flatnonzero(support >= settings.graph_anchor_voxels)
    reference, certified = spread(graph, sources, settings.graph_budget_hu)
    median, mad = graph.median[reference], graph.mad[reference]
    strong = median + np.maximum(limits.calcium_mad * mad, limits.calcium_floor_hu)
    weak = median + np.maximum(settings.growth_calcium_mad * mad, settings.growth_calcium_floor_hu)
    cells = graph.cells
    reached = reference[cells] >= 0
    comparable = reached & ~anchors
    return _Levels(
        lumen_hu=np.where(reached, median[cells], np.nan).astype(float),
        certified=certified[cells],
        strong=comparable & (region.hu > strong[cells]),
        weak=comparable & (region.hu > weak[cells]),
    )


def _count_rises(
    samples: RaySamples,
    rows: np.ndarray,
    normal: np.ndarray,
    solid: np.ndarray,
    reference: np.ndarray,
    settings: CalciumSettings,
) -> np.ndarray:
    """Count for each voxel the ray origins that see the HU rise there."""
    known = rows >= 0
    lumen, material = known & normal[rows], known & solid[rows]
    rising = np.zeros(len(rows), dtype=bool)
    for start, stop in pairwise(np.r_[0, np.cumsum(samples.lengths)]):
        ray = slice(start, stop)
        rise = find_rise(
            samples.hu[ray], lumen[ray], material[ray], reference[rows[ray]], settings.rays
        )
        rising[ray][rise] = True
    rising &= known
    origins = np.repeat(samples.origins, samples.lengths)
    seen = np.unique(np.column_stack((rows[rising], origins[rising])), axis=0)
    return np.bincount(seen[:, 0], minlength=len(normal))
