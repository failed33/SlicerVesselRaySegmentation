"""Remove thin label behind wall calcium: first along the grid axes, then diagonally."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from vessel_rays.lattice import inside_volume

from ._settings import FarWallSettings
from ._voxels import FACES, NEIGHBORS, piece_boxes

# All 27 offsets including zero, and the six face offsets, in ZYX order.
_STEPS = np.argwhere(NEIGHBORS) - 1
_AXIAL = _STEPS[np.abs(_STEPS).sum(axis=1) == 1]


def remove_far_wall(
    lumen: np.ndarray,
    calcium: np.ndarray,
    branches: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing: np.ndarray,
    settings: FarWallSettings,
) -> np.ndarray:
    """Remove the thin label left behind wall calcium.

    ``calcium`` holds everything already removed from the vessel, and ``branches`` the
    centerline index of every voxel of both masks. The first pass finds single voxels between
    calcium and the outside along the grid axes. The second one starts from them and from
    calcium that hides lumen, in all directions. Neither disconnects the lumen.
    """
    if not calcium.any():
        return lumen
    exterior = ~ndimage.binary_fill_holes(lumen | calcium, structure=FACES)
    remnants = _axial_remnants(lumen, calcium, exterior, branches, centerlines, spacing)
    corrected, removed = _remove_unneeded(lumen, remnants, _trace(centerlines, lumen.shape))
    proposed = _diagonal_remnants(
        corrected, calcium, exterior, branches, removed, spacing, settings
    )
    return corrected & ~_connected_removal(corrected, branches, proposed)


def _axial_remnants(
    lumen: np.ndarray,
    calcium: np.ndarray,
    exterior: np.ndarray,
    branches: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing: np.ndarray,
) -> np.ndarray:
    """List lumen between calcium and the exterior that is further from the centerline."""
    sites = np.argwhere(calcium)
    found = []
    for step in _AXIAL:
        points = sites + step
        inside = np.all((points > 0) & (points < np.array(lumen.shape) - 1), axis=1)
        points, inner = points[inside], sites[inside]
        owners = branches[tuple(inner.T)]
        thin = lumen[tuple(points.T)] & (branches[tuple(points.T)] == owners)
        thin &= exterior[tuple((points + step).T)]
        points, inner, owners = points[thin], inner[thin], owners[thin]
        for branch in np.unique(owners):
            own = owners == branch
            outer_mm, inner_mm = (
                _squared_distances(voxels[own], centerlines[branch], spacing)
                for voxels in (points, inner)
            )
            found.append(points[own][outer_mm > inner_mm + 1e-9])
    return np.unique(np.concatenate([np.empty((0, 3), np.intp), *found]), axis=0)


def _squared_distances(
    points: np.ndarray, line: np.ndarray, spacing: np.ndarray, chunk: int = 256
) -> np.ndarray:
    """Return the squared physical distance from each point to a polyline."""
    starts = line[:-1] if len(line) > 1 else line
    edges = np.diff(line, axis=0) * spacing if len(line) > 1 else np.zeros((1, 3))
    lengths = np.einsum("ej,ej->e", edges, edges)
    nearest = []
    for first in range(0, len(points), chunk):
        offsets = (points[first : first + chunk, None] - starts) * spacing
        along = np.einsum("nej,ej->ne", offsets, edges)
        along = np.divide(along, lengths, out=np.zeros_like(along), where=lengths > 0).clip(0, 1)
        residual = offsets - along[:, :, None] * edges
        nearest.append(np.einsum("nej,nej->ne", residual, residual).min(axis=1))
    return np.concatenate(nearest)


def _trace(centerlines: Sequence[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """Mark the voxels along the centerlines, sampled at half-voxel steps."""
    points = list(centerlines)
    for line in centerlines:
        steps = np.ceil(2 * np.abs(np.diff(line, axis=0)).max(axis=1, initial=0)).astype(int)
        points += [
            np.linspace(line[index], line[index + 1], steps[index] + 1)[1:-1]
            for index in np.flatnonzero(steps > 1)
        ]
    voxels = np.rint(np.concatenate(points)).astype(int)
    traced = np.zeros(shape, dtype=bool)
    traced[tuple(voxels[inside_volume(voxels, shape)].T)] = True
    return traced


def _remove_unneeded(
    lumen: np.ndarray, points: np.ndarray, protected: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the points one by one unless their lumen neighbors would lose contact.

    Returns the remaining lumen and the removed points.
    """
    remaining = lumen.copy()
    removed = []
    for point in points[~protected[tuple(points.T)]]:
        neighbors = remaining[tuple(slice(i - 1, i + 2) for i in point)].copy()
        neighbors[1, 1, 1] = False
        if np.count_nonzero(neighbors) > 1 and ndimage.label(neighbors, NEIGHBORS)[1] == 1:
            remaining[tuple(point)] = False
            removed.append(point)
    return remaining, np.array(removed, dtype=np.intp).reshape(-1, 3)


def _diagonal_remnants(
    lumen: np.ndarray,
    calcium: np.ndarray,
    exterior: np.ndarray,
    branches: np.ndarray,
    seeds: np.ndarray,
    spacing: np.ndarray,
    settings: FarWallSettings,
) -> np.ndarray:
    """Mark thin lumen behind calcium that is close to a seed or hides the vessel's core."""
    core = ndimage.binary_opening(lumen, structure=FACES)
    sites = np.argwhere(calcium)
    seed_branches = branches[tuple(seeds.T)]
    trees = {
        branch: cKDTree(seeds[seed_branches == branch] * spacing)
        for branch in np.unique(seed_branches)
    }
    diagonal = float(np.linalg.norm(spacing))
    seed_mm = min(settings.seed_mm, 2 * diagonal) + 1e-6
    proposed = np.zeros_like(lumen)
    for step in _STEPS:
        length = np.linalg.norm(step * spacing)
        if length == 0 or length > min(settings.neighbor_mm, diagonal) + 1e-6:
            continue
        points = sites + step
        points = points[np.all((points >= 2) & (points < np.array(lumen.shape) - 2), axis=1)]
        key = tuple(points.T)
        owners = branches[key]
        thin = lumen[key] & ~core[key] & (owners == branches[tuple((points - step).T)])
        first = tuple((points + step).T)
        outside = exterior[first]
        if 2 * length <= settings.exterior_mm:
            outside = outside | (
                (branches[first] == owners)
                & ~calcium[first]
                & exterior[tuple((points + 2 * step).T)]
            )
        points, owners = points[thin & outside], owners[thin & outside]
        near = _near_seeds(points, owners, trees, spacing, seed_mm)
        hiding = _beyond_plaque(points[~near], owners[~near], step, core, calcium, branches)
        for remnants in (points[near], hiding):
            proposed[tuple(remnants.T)] = True
    return proposed


def _near_seeds(
    points: np.ndarray,
    owners: np.ndarray,
    trees: Mapping[int, cKDTree],
    spacing: np.ndarray,
    radius_mm: float,
) -> np.ndarray:
    """Select the points within ``radius_mm`` of a seed of their own branch."""
    near = np.zeros(len(points), bool)
    for branch in np.unique(owners):
        if branch in trees:
            same = owners == branch
            near[same] = trees[branch].query(points[same] * spacing)[0] <= radius_mm
    return near


def _beyond_plaque(
    points: np.ndarray,
    owners: np.ndarray,
    step: np.ndarray,
    core: np.ndarray,
    calcium: np.ndarray,
    branches: np.ndarray,
) -> np.ndarray:
    """Select the points whose line against ``step`` crosses plaque into their branch's core."""
    second = tuple((points - 2 * step).T)
    crosses = calcium[second] & (branches[second] == owners)
    points, owners = points[crosses], owners[crosses]
    probe = points - 3 * step
    reached = [points[:0]]
    while len(probe):
        inside = inside_volume(probe, core.shape)
        probe, points, owners = probe[inside], points[inside], owners[inside]
        key = tuple(probe.T)
        same = branches[key] == owners
        reached.append(points[same & core[key]])
        more = same & calcium[key]
        points, owners, probe = points[more], owners[more], probe[more] - step
    return np.concatenate(reached)


def _connected_removal(lumen: np.ndarray, branches: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    """Drop proposals that touch other branches or that the lumen needs to stay connected."""
    points = np.argwhere(proposed)
    owners = branches[tuple(points.T)]
    touches = np.zeros(len(points), dtype=bool)
    for step in _STEPS:
        neighbor = tuple((points + step).T)
        touches |= lumen[neighbor] & (branches[neighbor] != owners)
    removal = proposed.copy()
    removal[tuple(points[touches].T)] = False

    needed = []
    groups, _ = ndimage.label(removal, NEIGHBORS)
    for index, box in enumerate(piece_boxes(groups, 2), 1):
        group = groups[box] == index
        branch = branches[box][group][0]
        retained = lumen[box] & ~removal[box] & (branches[box] == branch)
        needed.append(_connecting_voxels(group, retained) + [axis.start for axis in box])
    for voxels in needed:
        removal[tuple(voxels.T)] = False
    return removal


def _connecting_voxels(group: np.ndarray, retained: np.ndarray) -> np.ndarray:
    """List the group voxels on the shortest paths between the lumen parts it touches."""
    points = np.argwhere(group)
    parts, _ = ndimage.label(retained, NEIGHBORS)
    shell = ndimage.binary_dilation(group, NEIGHBORS) & retained
    terminals, counts = np.unique(parts[shell], return_counts=True)
    if len(terminals) < 2:
        return points[:0]
    start = -int(terminals[counts.argmax()])
    parent = _shortest_path_tree(_contact_graph(points, parts, terminals), start)
    visited = {start}
    for terminal in terminals:
        node = -int(terminal)
        while node not in visited:
            visited.add(node)
            node = parent[node]
    return points[[node - 1 for node in sorted(visited) if node > 0]]


def _contact_graph(
    points: np.ndarray, parts: np.ndarray, terminals: np.ndarray
) -> dict[int, list[int]]:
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
