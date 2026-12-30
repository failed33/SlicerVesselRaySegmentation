"""Shape a vessel label into its contrast-filled lumen, one function per step.

Vessel contrast runs from 0 at the surrounding tissue to 1 at the 95th HU percentile of the
calcium-free label. All thresholds are fractions of it, so they hold for every contrast scan.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from vessel_rays.branches import bounding_box

from ._scan import TISSUE_SHELL
from ._settings import FarWallSettings, LumenSettings
from ._voxels import FACES, NEIGHBORS, padded, piece_boxes

_SOLID_RADIUS_MM = 0.5
_STEPS = np.argwhere(NEIGHBORS) - 1


def vessel_contrast(ct: np.ndarray, label: np.ndarray, settings: LumenSettings) -> np.ndarray:
    """Scale the HU around the label to vessel contrast.

    The float32 result is zero, the contrast of tissue, further away from the label.
    """
    box = padded(bounding_box(label), TISSUE_SHELL[1])
    contrast = np.zeros(label.shape, np.float32)
    contrast[box] = _scale_hu(ct[box], label[box], settings.plaque_seed)
    return contrast


def peel_edge(
    label: np.ndarray, contrast: np.ndarray, spacing: np.ndarray, settings: LumenSettings
) -> np.ndarray:
    """Move the label edge to the lumen without splitting a label component."""
    brightness = np.minimum(contrast, 1)
    peak = _brightest_nearby(_smooth_inside(brightness, label), label, settings, spacing)
    dark = np.zeros_like(label)
    dark[label] = brightness[label] < settings.edge * peak
    lumen = _peel(label, dark)
    return _rejoin(lumen, label, contrast, spacing, settings)


def remove_plaque(
    vessel: np.ndarray, calcium: np.ndarray, contrast: np.ndarray, settings: LumenSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Grow bright CT and the detected calcium into their blur and peel both from the vessel.

    Returns the remaining lumen and all plaque in and around the vessel. Bright noise that
    lumen encloses stays in the lumen.
    """
    plaque = calcium | ndimage.binary_propagation(
        contrast > settings.plaque_seed, NEIGHBORS, mask=contrast > settings.plaque_growth
    )
    return _peel(vessel & ~calcium, plaque), plaque


def remove_fragments(
    lumen: np.ndarray, plaque: np.ndarray, spacing: np.ndarray, settings: LumenSettings
) -> np.ndarray:
    """Remove blurred plaque shells and every piece too small to be a vessel."""
    reach = settings.blooming_mm
    voxels = np.argwhere(lumen)
    distance = np.full(len(voxels), np.inf)
    if plaque.any():
        distance = np.linalg.norm(_offsets_to_background(~plaque, voxels, spacing), axis=1)
    core = ndimage.binary_opening(lumen, _ball(_SOLID_RADIUS_MM, spacing))
    kept = core[lumen] | (distance > reach)
    voxels, distance = voxels[kept], distance[kept]

    # Shell remnants touch the vessel only at voxel edges and corners.
    pieces, count = _label_voxels(voxels, lumen.shape, FACES)
    extent = np.zeros(count)
    np.maximum.at(extent, pieces, distance)
    remnants = _small(pieces, spacing, settings) & (extent <= 3 * reach)
    voxels = voxels[~remnants[pieces]]
    pieces, _ = _label_voxels(voxels, lumen.shape, NEIGHBORS)
    voxels = voxels[~_small(pieces, spacing, settings)[pieces]]
    return _mask_of(voxels, lumen.shape)


def remove_far_layer(
    lumen: np.ndarray,
    calcium: np.ndarray,
    branches: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing: np.ndarray,
    settings: FarWallSettings,
) -> np.ndarray:
    """Remove lumen that wall calcium hides from its own centerline.

    ``remove_far_wall`` expects a layer one voxel thick. This step accepts any layer between
    calcium and the vessel border that fits within the same distance, and never disconnects
    the lumen.
    """
    if not calcium.any():
        return lumen
    voxels = _between(lumen, calcium, spacing, settings.exterior_mm)
    owners = branches[tuple(voxels.T)]
    layer = np.zeros_like(lumen)
    for branch in np.unique(owners):
        own = voxels[owners == branch]
        hidden = own[_hidden(own, lumen, calcium, centerlines[branch], spacing)]
        layer[tuple(hidden.T)] = True
    return lumen & ~_expendable(layer, lumen)


def _scale_hu(hu: np.ndarray, label: np.ndarray, plaque: float) -> np.ndarray:
    """Scale HU to vessel contrast, excluding plaque from the bright reference."""
    inner, outer = TISSUE_SHELL
    shell = ndimage.binary_dilation(label, NEIGHBORS, outer)
    shell &= ~ndimage.binary_dilation(label, NEIGHBORS, inner)
    if not shell.any():
        raise ValueError("The label has no tissue around it")
    tissue, values = np.median(hu[shell]), hu[label]
    # Approach the reference from the 75th percentile: plaque fills less than a quarter of a
    # label, and overdrawn thin vessels are mostly dark border.
    lumen, reference = tissue, np.percentile(values, 75)
    if reference <= tissue:
        raise ValueError("The labelled vessels are not brighter than their surroundings")
    while reference - lumen >= 1:
        lumen = reference
        reference = np.percentile(values[values <= tissue + plaque * (lumen - tissue)], 95)
    return ((hu - tissue) / (reference - tissue)).astype(np.float32)


def _smooth_inside(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average each mask voxel over the mask voxels in its 3×3×3 neighborhood."""
    support = ndimage.uniform_filter(mask.astype(np.float32), 3, mode="constant")
    total = ndimage.uniform_filter(np.where(mask, values, 0), 3, mode="constant")
    return np.where(mask, total / np.maximum(support, 1 / 27), -np.inf)


def _brightest_nearby(
    values: np.ndarray, mask: np.ndarray, settings: LumenSettings, spacing: np.ndarray
) -> np.ndarray:
    """Return the largest value within the peak radius of every mask voxel."""
    ball = _ball(settings.peak_radius_mm, spacing)
    radius = np.array(ball.shape) // 2
    bordered = np.pad(values, [(size, size) for size in radius], constant_values=-np.inf)
    corners = np.argwhere(mask)
    return np.maximum.reduce([bordered[tuple((corners + at).T)] for at in np.argwhere(ball)])


def _ball(radius_mm: float, spacing: np.ndarray) -> np.ndarray:
    """Build a physical ball that at least reaches the neighbors along the finest axis."""
    radius = max(radius_mm, spacing.min())
    axes = [np.arange(-(radius // step), radius // step + 1) * step for step in spacing]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    return z**2 + y**2 + x**2 <= radius**2


def _peel(mask: np.ndarray, removable: np.ndarray) -> np.ndarray:
    """Remove the removable voxels that connect to the background through each other."""
    removable = removable & mask
    exposed = removable & ndimage.binary_dilation(~mask, FACES)
    return mask & ~ndimage.binary_propagation(exposed, FACES, mask=removable)


def _rejoin(
    lumen: np.ndarray,
    label: np.ndarray,
    contrast: np.ndarray,
    spacing: np.ndarray,
    settings: LumenSettings,
) -> np.ndarray:
    """Connect the pieces of every label component, smallest first."""
    components, _ = ndimage.label(label, NEIGHBORS)
    pieces, _ = ndimage.label(lumen, NEIGHBORS)
    boxes = piece_boxes(pieces, np.ceil(settings.maximum_gap_mm / spacing).astype(int) + 1)
    lumen = lumen.copy()
    for piece in np.argsort(np.bincount(pieces[lumen])[1:]) + 1:
        box = boxes[piece - 1]
        start = pieces[box] == piece
        component = components[box] == components[box][start][0]
        present = lumen[box] & component
        joined, _ = ndimage.label(present, NEIGHBORS)
        own = np.isin(joined, np.unique(joined[start]))
        cost = np.where(component, 1 / np.clip(contrast[box], 0.1, 1), -1.0)
        route = _cheapest_route(own, present & ~own, cost, spacing)
        length = np.linalg.norm(np.diff(route, axis=0) * spacing, axis=1).sum()
        if length <= settings.maximum_gap_mm:
            bridge = np.zeros_like(present)
            bridge[tuple(route.T)] = True
            bridge = ndimage.binary_dilation(bridge & ~present, FACES)
            lumen[box] |= bridge & component & (contrast[box] <= settings.plaque_seed)
    return lumen


def _cheapest_route(
    start: np.ndarray, target: np.ndarray, cost: np.ndarray, spacing: np.ndarray
) -> np.ndarray:
    """Follow the cheapest voxels to the nearest target; empty if none can be reached."""
    ends = np.argwhere(target)
    if not len(ends):
        return ends
    router = MCP_Geometric(cost, sampling=tuple(spacing))
    distances, _ = router.find_costs(np.argwhere(start))
    end = ends[np.argmin(distances[tuple(ends.T)])]
    return np.asarray(router.traceback(end)) if np.isfinite(distances[tuple(end)]) else ends[:0]


def _small(pieces: np.ndarray, spacing: np.ndarray, settings: LumenSettings) -> np.ndarray:
    """Select the numbered pieces below the minimum volume."""
    return np.bincount(pieces) * spacing.prod() < settings.minimum_volume_mm3


def _label_voxels(
    voxels: np.ndarray, shape: tuple[int, ...], structure: np.ndarray
) -> tuple[np.ndarray, int]:
    """Number the connected pieces of a voxel list from zero; return the numbers and count."""
    pieces, count = ndimage.label(_mask_of(voxels, shape), structure)
    return pieces[tuple(voxels.T)] - 1, count


def _mask_of(voxels: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(voxels.T)] = True
    return mask


def _between(
    lumen: np.ndarray, calcium: np.ndarray, spacing: np.ndarray, maximum_mm: float
) -> np.ndarray:
    """List the voxels of thin lumen with calcium and the vessel border on opposite sides."""
    # Background around the grid keeps its boundary outside the vessel.
    inside, wall = np.pad(lumen, 1), np.pad(calcium, 1)
    filled = ndimage.binary_fill_holes(inside | wall, FACES)
    voxels = np.argwhere(inside)
    to_border, to_calcium = (
        _offsets_to_background(mask, voxels, spacing) for mask in (filled, ~wall)
    )
    gap = np.linalg.norm(to_border, axis=1) + np.linalg.norm(to_calcium, axis=1)
    opposite = np.einsum("ij,ij->i", to_border, to_calcium) <= 0
    return voxels[opposite & (gap <= maximum_mm)] - 1


def _offsets_to_background(mask: np.ndarray, voxels: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Return the physical offset from each voxel to the nearest one outside the mask."""
    nearest = np.asarray(
        ndimage.distance_transform_edt(
            mask, sampling=spacing, return_distances=False, return_indices=True
        )
    )
    return (nearest[(slice(None), *voxels.T)].T - voxels) * spacing


def _hidden(
    voxels: np.ndarray,
    lumen: np.ndarray,
    calcium: np.ndarray,
    path: np.ndarray,
    spacing: np.ndarray,
) -> np.ndarray:
    """Select the voxels whose line to the nearest lumen centerline point crosses calcium."""
    _, nearest = cKDTree(path * spacing).query(voxels * spacing)
    centers = path[nearest]
    return lumen[_grid(centers)] & _crosses(calcium, centers, voxels)


def _crosses(mask: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Test each straight segment for a mask voxel at half-voxel steps."""
    steps = int(np.ceil(2 * np.abs(ends - starts).max())) + 1
    fractions = np.linspace(0, 1, steps)[:, None, None]
    return mask[_grid(starts + fractions * (ends - starts))].any(axis=0)


def _grid(points: np.ndarray) -> tuple[np.ndarray, ...]:
    """Index the voxels nearest to ZYX points."""
    return tuple(np.moveaxis(np.rint(points).astype(int), -1, 0))


def _expendable(removal: np.ndarray, lumen: np.ndarray) -> np.ndarray:
    """Drop every connected removal that joins separate parts of the remaining lumen."""
    parts, count = ndimage.label(np.pad(lumen & ~removal, 1), NEIGHBORS)
    groups, group_count = ndimage.label(removal, NEIGHBORS)
    voxels, group = np.argwhere(removal) + 1, groups[removal].astype(np.int64)
    contacts = np.concatenate(
        [group * (count + 1) + parts[tuple((voxels + step).T)] for step in _STEPS]
    )
    group, part = np.divmod(np.unique(contacts), count + 1)
    joins = np.bincount(group[part > 0], minlength=group_count + 1) > 1
    return removal & ~joins[groups]
