"""Vessel-connected HU-distribution transport for numerical evidence.

Edges measure earth-mover distance between trimmed histograms. Dijkstra tracks
accumulated distribution drift and the last reference within its budget.

Reference existence includes over-budget inheritance. Consumers must distinguish
it from certification and provide their own anchor and material-selection policy.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from ._config import GraphConfig
from ._hu import BIN_EDGES, cell_of
from ._types import IntArray

BIN_WIDTH = float(BIN_EDGES[1] - BIN_EDGES[0])


@dataclass(frozen=True, slots=True, eq=False)
class CellGraph:
    """Cells over the claimed mask, linked where they touch through vessel."""

    cell_of_voxel: np.ndarray
    """int32 volume: cell index per voxel, -1 outside the claimed mask."""
    median: np.ndarray
    mad: np.ndarray
    edges: np.ndarray
    """(m, 2) cell index pairs, face-adjacent through claimed voxels."""
    edge_cost: np.ndarray
    """Earth-mover distance in HU between the two cells' trimmed bodies."""

    @property
    def size(self) -> int:
        return len(self.median)

    def neighbours(self) -> list[list[tuple[int, float]]]:
        adjacency: list[list[tuple[int, float]]] = [[] for _ in range(self.size)]
        for (left, right), cost in zip(self.edges, self.edge_cost):
            adjacency[int(left)].append((int(right), float(cost)))
            adjacency[int(right)].append((int(left), float(cost)))
        return adjacency


@dataclass(frozen=True, slots=True, eq=False)
class Propagation:
    origin: np.ndarray
    """Seed each cell was reached from; -1 if unreachable."""
    reference: np.ndarray
    """Cell index whose distribution a cell should be judged against."""
    certified: np.ndarray
    """Reached without spending more than the drift budget."""


def _trimmed_cdf(histogram: np.ndarray, keep: float) -> np.ndarray:
    """Normalised CDF of each row's central ``keep`` fraction.

    Trimming happens *before* anything is compared or propagated: a cell whose
    claim includes a lump of soft tissue still carries a lumen body, and it is the
    body that should travel.
    """
    total = histogram.sum(axis=1, keepdims=True)
    safe = np.maximum(total, 1.0)
    cumulative = np.cumsum(histogram, axis=1) / safe
    before = cumulative - histogram / safe
    margin = (1.0 - keep) / 2.0
    # A bin is inside the body if the quantile interval it *spans* overlaps
    # [margin, 1 - margin]. Testing the cumulative alone drops every bin of a
    # narrow distribution — its cumulative leaps 0 -> 1 in one step, so nothing
    # satisfies both ends, the body trims to nothing, and each such cell gets an
    # all-zero CDF. Every edge between two of them then costs 0, propagation
    # crosses soft tissue for free, and the blob ends up certifying itself.
    inside = (cumulative > margin) & (before < 1.0 - margin)
    body = histogram * inside
    body_total = body.sum(axis=1, keepdims=True)
    # Degenerate rows (an empty cell) keep their untrimmed shape rather than
    # collapsing to zeros, which would again read as "identical to everything".
    fallback = body_total <= 0
    body = np.where(fallback, histogram, body)
    body_total = np.maximum(np.where(fallback, total, body_total), 1.0)
    return np.cumsum(body / body_total, axis=1)


def _adjacency(cell_volume: IntArray) -> np.ndarray:
    """Face-adjacent cell pairs, found through the mask rather than in block space.

    Two cells that sit in neighbouring blocks but are separated by tissue must not
    become neighbours — that is the whole reason this is a vessel graph and not a
    lattice.
    """
    pairs = []
    for axis in range(3):
        rolled: IntArray = np.moveaxis(cell_volume, axis, 0)
        left, right = rolled[:-1], rolled[1:]
        touching = (left >= 0) & (right >= 0) & (left != right)
        if touching.any():
            pairs.append(np.stack([left[touching], right[touching]], axis=1))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    stacked = np.concatenate(pairs, axis=0)
    left = np.minimum(stacked[:, 0], stacked[:, 1]).astype(np.int64)
    right = np.maximum(stacked[:, 0], stacked[:, 1])
    size = int(cell_volume.max()) + 1
    keys = np.unique(left * size + right)
    return np.column_stack((keys // size, keys % size))


def _cell_statistics(
    values: np.ndarray,
    assignment: np.ndarray,
    trusted: np.ndarray,
    size: int,
    config: GraphConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = len(BIN_EDGES) - 1
    if not size:
        return np.zeros((0, bins), np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32)
    bin_ids = np.searchsorted(BIN_EDGES, values, side="right") - 1
    bin_ids[values == BIN_EDGES[-1]] = bins - 1
    valid = (values >= BIN_EDGES[0]) & (values <= BIN_EDGES[-1])
    histogram = np.bincount(
        assignment[valid] * bins + bin_ids[valid], minlength=size * bins
    ).reshape(size, bins)
    trusted_counts = np.bincount(assignment[trusted], minlength=size)
    selected = trusted | (trusted_counts[assignment] == 0)
    rows = assignment[selected]
    order = np.argsort(rows)
    rows, values = rows[order], values[selected][order]
    counts = np.bincount(rows, minlength=size)
    # Each cell contains at most cell_stride**3 voxels. Pad only this bounded
    # cell axis, then perform both order statistics in compiled NumPy loops.
    width = int(counts.max(initial=0))
    if not width:
        return histogram, np.zeros(size, np.float32), np.zeros(size, np.float32)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    columns = np.arange(len(values)) - starts
    padded = np.full((size, width), np.inf, dtype=values.dtype)
    padded[rows, columns] = values
    ordered = np.sort(padded, axis=1)
    left, right = np.maximum(counts - 1, 0) // 2, counts // 2
    row = np.arange(size)
    even = counts % 2 == 0
    median = ordered[row, right].astype(np.float32)
    median[even] = ((ordered[row[even], left[even]] + ordered[row[even], right[even]]) / 2).astype(
        np.float32
    )
    median[np.isnan(padded).any(axis=1)] = np.nan
    median[counts == 0] = 0
    deviations = np.full_like(padded, np.inf)
    deviations[rows, columns] = np.abs(values - median[rows])
    deviations.sort(axis=1)
    mad = deviations[row, right].astype(np.float32)
    mad[even] = (
        (deviations[row[even], left[even]] + deviations[row[even], right[even]]) / 2
    ).astype(np.float32)
    mad[np.isnan(padded).any(axis=1)] = np.nan
    mad = np.maximum(mad, config.min_mad)
    mad[counts == 0] = 0
    return histogram, median, mad


def build_cell_graph(
    ct: np.ndarray,
    claimed: np.ndarray,
    config: GraphConfig,
    *,
    trusted: np.ndarray,
) -> CellGraph:
    """Cells over every claimed voxel, linked by vessel adjacency.

    ``trusted`` (normally the calcium-stripped core) selects which voxels define a
    cell's *reference* statistics. The distinction is load-bearing: a cell
    straddling the lumen/plaque boundary contains both, so measuring its median
    and MAD over everything it claims yields 610 HU +- 290 — and if such a cell is
    allowed to speak for its neighbours the bracket opens to 2060 HU and the
    plaque it sits on walks straight through. Edge costs still use the full
    distribution, because the contamination is exactly the discontinuity that
    should stop propagation.
    """
    indices = np.argwhere(claimed)
    assignment, blocks = cell_of(indices, config.cell_stride)
    size = len(blocks)
    values = ct[claimed].astype(np.float32)

    cell_volume = np.full(claimed.shape, -1, dtype=np.int32)
    cell_volume[tuple(indices.T)] = assignment

    histogram, median, mad = _cell_statistics(values, assignment, trusted[claimed], size, config)

    trimmed = _trimmed_cdf(histogram, config.trim_keep)
    edges = _adjacency(cell_volume)
    cost = (
        np.abs(trimmed[edges[:, 0]] - trimmed[edges[:, 1]]).sum(axis=1) * BIN_WIDTH
        if len(edges)
        else np.zeros(0, dtype=np.float32)
    )

    return CellGraph(
        cell_of_voxel=cell_volume,
        median=median,
        mad=mad,
        edges=edges,
        edge_cost=cost.astype(np.float32),
    )


def propagate(graph: CellGraph, seeds: np.ndarray, budget: float) -> Propagation:
    """Dijkstra over distributional distance, starting from the seeds.

    The cost of an edge is how much the distribution changes across it, so a
    gradual bolus falloff is cheap to follow for a long way while a step onto
    soft tissue is expensive immediately. A cell that cannot be reached inside
    ``budget`` is not certified, and is judged against the last cell that was —
    which is what turns "unreachable" into "rejected" rather than "ignored".
    """
    infinity = float("inf")
    drift = np.full(graph.size, infinity, dtype=np.float64)
    origin = np.full(graph.size, -1, dtype=np.int64)
    reference = np.full(graph.size, -1, dtype=np.int64)

    adjacency = graph.neighbours()
    queue: list[tuple[float, int]] = []
    for seed in seeds:
        seed = int(seed)
        drift[seed] = 0.0
        origin[seed] = seed
        reference[seed] = seed
        heapq.heappush(queue, (0.0, seed))

    while queue:
        cost, cell = heapq.heappop(queue)
        if cost > drift[cell]:
            continue
        for other, weight in adjacency[cell]:
            candidate = cost + weight
            if candidate >= drift[other]:
                continue
            drift[other] = candidate
            origin[other] = origin[cell]
            # A certified cell speaks for itself; an over-budget one keeps
            # pointing at the last cell that was still trusted.
            reference[other] = other if candidate <= budget else reference[cell]
            heapq.heappush(queue, (candidate, other))

    return Propagation(
        origin=origin,
        reference=reference,
        certified=(drift <= budget),
    )
