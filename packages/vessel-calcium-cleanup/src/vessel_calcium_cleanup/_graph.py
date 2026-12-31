"""Spread lumen HU along a branch, between neighboring cells of voxels.

An edge between two cells costs the earth mover's distance of their HU histograms. Slowly
fading contrast is therefore cheap to follow, while a step onto tissue or calcium is not.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from ._settings import GraphSettings

_BIN_HU = 20.0
_BIN_EDGES = np.arange(-200.0, 1220.0, _BIN_HU)


@dataclass(frozen=True)
class CellGraph:
    """Cells of voxels, linked where they touch inside the branch."""

    cells: np.ndarray
    """Cell of each voxel."""
    median: np.ndarray
    mad: np.ndarray
    edges: np.ndarray
    costs: np.ndarray


def build_cell_graph(
    mask: np.ndarray,
    voxels: np.ndarray,
    hu: np.ndarray,
    trusted: np.ndarray,
    settings: GraphSettings,
) -> CellGraph:
    """Group the voxels of ``mask`` into cubic cells and compare the neighboring ones.

    The median and deviation of a cell use only its ``trusted`` voxels if it has any, so
    that plaque in a cell does not raise its lumen HU. Edge costs use all voxels, because
    that contamination is what should stop the spread.
    """
    values = hu.astype(np.float32)
    cells, size = _assign_cells(voxels, settings.cell_stride)
    volume = np.full(mask.shape, -1, dtype=np.int32)
    volume[mask] = cells
    edges = _touching_cells(volume, size)
    body = _trimmed_cdf(_histograms(values, cells, size), settings.trim_keep)
    costs = (np.abs(body[edges[:, 0]] - body[edges[:, 1]]).sum(axis=1) * _BIN_HU).astype(np.float32)
    median, mad = _robust_statistics(values, cells, trusted, size)
    return CellGraph(cells, median, np.maximum(mad, settings.min_mad), edges, costs)


def spread(graph: CellGraph, sources: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray]:
    """Follow the cheapest routes from the source cells to all others.

    Returns the cell whose lumen HU applies to each cell, and whether it was reached within
    ``budget``. A cell beyond the budget takes the last cell on its route within it. Cells
    without any route get -1.
    """
    neighbors: list[list[tuple[int, float]]] = [[] for _ in graph.median]
    for (left, right), cost in zip(graph.edges.tolist(), graph.costs.tolist(), strict=True):
        neighbors[left].append((right, cost))
        neighbors[right].append((left, cost))

    distance = np.full(len(neighbors), np.inf)
    reference = np.full(len(neighbors), -1, dtype=np.int64)
    distance[sources] = 0.0
    reference[sources] = sources
    queue = [(0.0, int(cell)) for cell in sources]
    while queue:
        reached, cell = heapq.heappop(queue)
        if reached > distance[cell]:
            continue
        for other, cost in neighbors[cell]:
            total = reached + cost
            if total < distance[other]:
                distance[other] = total
                reference[other] = other if total <= budget else reference[cell]
                heapq.heappush(queue, (total, other))
    return reference, distance <= budget


def _assign_cells(voxels: np.ndarray, stride: int) -> tuple[np.ndarray, int]:
    """Number the occupied cells in ZYX order; return the cell of each voxel and the count."""
    blocks = voxels // stride
    shape = tuple(blocks.max(axis=0) + 1)
    occupied, cells = np.unique(np.ravel_multi_index(tuple(blocks.T), shape), return_inverse=True)
    return cells, len(occupied)


def _touching_cells(volume: np.ndarray, size: int) -> np.ndarray:
    """List each pair of cells that share a voxel face inside the branch once."""
    pairs = []
    for axis in range(3):
        size_along = volume.shape[axis]
        left = volume.take(range(size_along - 1), axis)
        right = volume.take(range(1, size_along), axis)
        touching = (left >= 0) & (right >= 0) & (left != right)
        pairs.append(np.stack([left[touching], right[touching]], axis=1))
    ordered = np.sort(np.concatenate(pairs).astype(np.int64), axis=1)
    keys = np.unique(ordered[:, 0] * size + ordered[:, 1])
    return np.column_stack((keys // size, keys % size))


def _histograms(values: np.ndarray, cells: np.ndarray, size: int) -> np.ndarray:
    """Count the HU of each cell in fixed bins; HU outside of them is ignored."""
    bins = len(_BIN_EDGES) - 1
    inside = (values >= _BIN_EDGES[0]) & (values <= _BIN_EDGES[-1])
    bin_of = np.minimum(np.searchsorted(_BIN_EDGES, values[inside], side="right") - 1, bins - 1)
    return np.bincount(cells[inside] * bins + bin_of, minlength=size * bins).reshape(size, bins)


def _trimmed_cdf(histogram: np.ndarray, keep: float) -> np.ndarray:
    """Accumulate the central ``keep`` fraction of each histogram.

    A bin belongs to the center if the quantiles it spans overlap it. A narrow histogram
    therefore keeps its only bin instead of becoming empty and equal to every other.
    """
    total = np.maximum(histogram.sum(axis=1, keepdims=True), 1.0)
    cumulative = np.cumsum(histogram, axis=1) / total
    before = cumulative - histogram / total
    margin = (1.0 - keep) / 2.0
    body = histogram * ((cumulative > margin) & (before < 1.0 - margin))
    return np.cumsum(body / np.maximum(body.sum(axis=1, keepdims=True), 1.0), axis=1)


def _robust_statistics(
    values: np.ndarray, cells: np.ndarray, trusted: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the median HU of each cell and the median absolute deviation from it."""
    has_trusted = np.bincount(cells[trusted], minlength=size) > 0
    selected = trusted | ~has_trusted[cells]
    values, cells = values[selected], cells[selected]
    median = _median_per_cell(values, cells, size)
    return median, _median_per_cell(np.abs(values - median[cells]), cells, size)


def _median_per_cell(values: np.ndarray, cells: np.ndarray, size: int) -> np.ndarray:
    ordered = values[np.lexsort((values, cells))]
    counts = np.bincount(cells, minlength=size)
    starts = np.cumsum(counts) - counts
    return (ordered[starts + (counts - 1) // 2] + ordered[starts + counts // 2]) / 2
