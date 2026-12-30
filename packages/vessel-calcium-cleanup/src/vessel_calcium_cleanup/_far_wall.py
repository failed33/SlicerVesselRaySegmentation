"""Remove thin label behind wall calcium: first along the grid axes, then diagonally."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from vessel_rays.branches import bounding_box

from ._config import FarWallRecipe
from ._geometry import component_boxes, padded
from ._types import BoolArray, IntArray

_FACES = ndimage.generate_binary_structure(3, 1)
_CONNECTED = ndimage.generate_binary_structure(3, 3)
# All 27 offsets including zero, and the six face offsets, in lexicographic ZYX order.
_STEPS = np.argwhere(_CONNECTED) - 1
_AXIAL = _STEPS[np.abs(_STEPS).sum(axis=1) == 1]


def _trace_voxels(paths: Sequence[np.ndarray]) -> set[tuple[int, ...]]:
    """Rasterize retained paths at the original half-voxel sampling interval."""
    protected = set()
    for path in paths:
        protected.update(map(tuple, np.rint(path).astype(int)))
        for start, end in pairwise(path):
            steps = int(np.ceil(2 * np.abs(end - start).max()))
            if steps > 1:
                interior = np.linspace(start, end, steps + 1)[1:-1]
                protected.update(map(tuple, np.rint(interior).astype(int)))
    return protected


def _trace_distance_sq(point: np.ndarray, path: np.ndarray, spacing: np.ndarray) -> float:
    offset = (point - path[:-1]) * spacing
    edges = np.diff(path, axis=0) * spacing
    if len(edges) == 0:
        return float(np.sum(((point - path[0]) * spacing) ** 2))
    lengths = np.einsum("ij,ij->i", edges, edges)
    fractions = np.divide(
        np.einsum("ij,ij->i", offset, edges),
        lengths,
        out=np.zeros_like(lengths),
        where=lengths > 0,
    ).clip(0, 1)
    residual = offset - fractions[:, None] * edges
    return float(np.einsum("ij,ij->i", residual, residual).min())


def _axial_remnants(
    lumen: BoolArray,
    sites: IntArray,
    foreground: BoolArray,
    owners: IntArray,
    spacing: np.ndarray,
    source_paths: Sequence[np.ndarray],
) -> set[tuple[int, ...]]:
    """Find one-voxel lumen between calcium and the vessel exterior, away from the centerline."""
    bounds = bounding_box(foreground)
    filled = ndimage.binary_fill_holes(foreground[bounds], structure=_FACES)
    origin = np.array([axis.start for axis in bounds])
    candidates = set()
    for step in _AXIAL:
        outward = sites + 2 * step
        inside = ((outward >= 0) & (outward < lumen.shape)).all(1)
        calcium = sites[inside]
        points = calcium + step
        owner = owners[tuple(calcium.T)]
        interior = ((points > 0) & (points < np.asarray(lumen.shape) - 1)).all(1)
        selected = lumen[tuple(points.T)] & (owner >= 0) & (owners[tuple(points.T)] == owner)
        selected &= interior
        for point, inner, outer, branch in zip(
            points[selected],
            calcium[selected],
            outward[inside][selected],
            owner[selected],
            strict=True,
        ):
            local = outer - origin
            if ((local >= 0) & (local < filled.shape)).all() and filled[tuple(local)]:
                continue
            path = source_paths[branch]
            if (
                _trace_distance_sq(point, path, spacing)
                > _trace_distance_sq(inner, path, spacing) + 1e-9
            ):
                candidates.add(tuple(point))
    return candidates


def axial_edits(
    lumen: BoolArray,
    sites: IntArray,
    foreground: BoolArray,
    owners: IntArray,
    spacing: np.ndarray,
    source_paths: Sequence[np.ndarray],
    lumen_paths: Sequence[np.ndarray],
) -> tuple[BoolArray, IntArray]:
    """Remove outward-facing axial remnants in deterministic native ZYX order."""
    remnants = _axial_remnants(lumen, sites, foreground, owners, spacing, source_paths)
    corrected = lumen.copy()
    deleted = []
    for point in sorted(remnants - _trace_voxels(lumen_paths)):
        local_lumen = corrected[tuple(slice(i - 1, i + 2) for i in point)].copy()
        local_lumen[1, 1, 1] = False
        if local_lumen.sum() > 1 and ndimage.label(local_lumen, _CONNECTED)[1] == 1:
            corrected[point] = False
            deleted.append(point)
    return corrected, np.asarray(deleted, dtype=np.intp).reshape(-1, 3)


def _contact_graph(points: IntArray, parts: IntArray, terminals: IntArray) -> dict[int, list[int]]:
    """Link touching edit voxels, numbered from 1, and surviving components, numbered below 0."""
    nodes = -parts
    nodes[tuple(points.T)] = np.arange(1, len(points) + 1)
    edges = {-int(t): [] for t in terminals}
    for index, point in enumerate(points, 1):
        neighbors = np.unique(nodes[tuple((point + _STEPS).T)])
        edges[index] = [int(n) for n in neighbors if n and n != index]
        for neighbor in neighbors[neighbors < 0]:
            edges[int(neighbor)].append(index)
    return edges


def _shortest_path_tree(edges: dict[int, list[int]], start: int) -> dict[int, int]:
    """Map every reachable node to its predecessor on a shortest path from ``start``."""
    parent = {start: start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in edges[node]:
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    return parent


def _protect_paths(
    points: IntArray, retained: BoolArray, group: BoolArray, removal: BoolArray
) -> None:
    """Clear ``removal`` along shortest paths joining surviving components touching one group."""
    parts, _ = ndimage.label(retained, _CONNECTED)
    shell = ndimage.binary_dilation(group, _CONNECTED) & retained
    terminals, counts = np.unique(parts[shell], return_counts=True)
    if len(terminals) < 2:
        return
    start = -int(terminals[counts.argmax()])
    parent = _shortest_path_tree(_contact_graph(points, parts, terminals), start)
    visited = {start}
    for terminal in terminals:
        node = -int(terminal)
        while node not in visited:
            visited.add(node)
            if node > 0:
                removal[tuple(points[node - 1])] = False
            node = parent[node]


def _connected_removal(lumen: BoolArray, owners: IntArray, proposed: BoolArray) -> BoolArray:
    """Drop proposals touching other branches, then keep each group's contacts connected."""
    proposed = proposed.copy()
    points = np.argwhere(proposed)
    branches = owners[tuple(points.T)]
    for step in _STEPS:
        neighbor = tuple((points + step).T)
        contact = lumen[neighbor] & (owners[neighbor] != branches)
        proposed[tuple(points[contact].T)] = False

    groups, _ = ndimage.label(proposed, _CONNECTED)
    removal = proposed.copy()
    for group, bounds in enumerate(component_boxes(groups), 1):
        box = padded(bounds, 2)
        component = groups[box] == group
        points = np.argwhere(component)
        owner = owners[box][tuple(points[0])]
        retained = lumen[box] & ~proposed[box] & (owners[box] == owner)
        _protect_paths(points, retained, component, removal[box])
    return removal


def _near_seeds(
    points: IntArray,
    branches: IntArray,
    trees: Mapping[int, cKDTree],
    spacing: np.ndarray,
    radius_mm: float,
) -> BoolArray:
    """Select the points within ``radius_mm`` of a seed of their own branch."""
    near = np.zeros(len(points), bool)
    for branch in np.unique(branches):
        if branch in trees:
            same = branches == branch
            near[same] = trees[branch].query(points[same] * spacing)[0] <= radius_mm
    return near


def _beyond_plaque(
    points: IntArray,
    branches: IntArray,
    step: IntArray,
    core: BoolArray,
    calcium: BoolArray,
    owners: IntArray,
) -> IntArray:
    """Select the points whose line against ``step`` crosses plaque into their branch's core."""
    second = tuple((points - 2 * step).T)
    spans_plaque = calcium[second] & (owners[second] == branches)
    points, branches = points[spans_plaque], branches[spans_plaque]
    probe = points - 3 * step
    reached = [points[:0]]
    while len(probe):
        inside = ((probe >= 0) & (probe < core.shape)).all(1)
        probe, points, branches = probe[inside], points[inside], branches[inside]
        key = tuple(probe.T)
        same = owners[key] == branches
        reached.append(points[same & core[key]])
        more = same & calcium[key]
        points, branches, probe = points[more], branches[more], probe[more] - step
    return np.concatenate(reached)


def diagonal_edits(
    lumen: BoolArray,
    calcium: BoolArray,
    foreground: BoolArray,
    owners: IntArray,
    spacing: np.ndarray,
    seed: IntArray,
    recipe: FarWallRecipe,
) -> tuple[IntArray, int]:
    """Find far-side fragments using physical distances and branch-local evidence."""
    box = padded(bounding_box(foreground), 3)
    origin = np.array([axis.start for axis in box])
    lumen, calcium, foreground, owners = lumen[box], calcium[box], foreground[box], owners[box]
    exterior = ~ndimage.binary_fill_holes(foreground, structure=_FACES)
    core = ndimage.binary_opening(lumen, structure=_FACES)
    sites = np.argwhere(calcium & (owners >= 0))
    seed = seed - origin
    seed_owners = owners[tuple(seed.T)]
    trees = {b: cKDTree(seed[seed_owners == b] * spacing) for b in np.unique(seed_owners)}
    diagonal = float(np.linalg.norm(spacing))
    seed_mm = min(recipe.seed_mm, 2 * diagonal) + 1e-6
    proposed = np.zeros_like(lumen)

    for step in _STEPS:
        length = np.linalg.norm(step * spacing)
        if length == 0 or length > min(recipe.neighbor_mm, diagonal) + 1e-6:
            continue
        points = sites + step
        points = points[((points >= 2) & (points < np.asarray(lumen.shape) - 2)).all(1)]
        key = tuple(points.T)
        branches = owners[key]
        keep = lumen[key] & ~core[key] & (branches == owners[tuple((points - step).T)])
        first = tuple((points + step).T)
        outside = exterior[first].copy()
        if 2 * length <= recipe.exterior_mm:
            outside |= (
                (owners[first] == branches)
                & ~calcium[first]
                & exterior[tuple((points + 2 * step).T)]
            )
        points, branches = points[keep & outside], branches[keep & outside]

        near_wall = _near_seeds(points, branches, trees, spacing, seed_mm)
        proposed[tuple(points[near_wall].T)] = True
        points, branches = points[~near_wall], branches[~near_wall]
        beyond = _beyond_plaque(points, branches, step, core, calcium, owners)
        proposed[tuple(beyond.T)] = True

    candidates = np.count_nonzero(proposed)
    removal = _connected_removal(lumen, owners, proposed)
    return np.argwhere(removal) + origin, int(candidates - removal.sum())
