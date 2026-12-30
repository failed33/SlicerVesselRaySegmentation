"""Shape a vessel label into its contrast-filled lumen, one function per step.

Vessel contrast runs from 0 at the surrounding tissue to 1 at the 95th HU percentile of the
calcium-free label. All thresholds are fractions of it, so they hold for every CTA.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from vessel_rays.branches import bounding_box

from ._config import LumenRecipe
from ._geometry import component_boxes, padded
from ._types import BoolArray, FloatArray, IntArray

_FACES = ndimage.generate_binary_structure(3, 1)
_NEIGHBORS = ndimage.generate_binary_structure(3, 3)
_TISSUE_SHELL = (2, 4)  # Tissue lies between these label dilations, in voxels.
_SOLID_RADIUS_MM = 0.5


@dataclass(frozen=True)
class PlaqueRemoval:
    """Return the lumen without calcium, and the two masks that later steps need.

    Attributes
    ----------
    lumen
        Vessel without the detected calcium and the plaque that reaches its border.
    calcium
        Vessel voxels that this step and the detector removed.
    plaque
        All bright CT around the vessel, including noise enclosed by the kept lumen.
    """

    lumen: np.ndarray
    calcium: np.ndarray
    plaque: np.ndarray


def vessel_contrast(volume: np.ndarray, label: np.ndarray, recipe: LumenRecipe) -> np.ndarray:
    """Scale the HU around the label to vessel contrast.

    The float32 result is zero, the contrast of tissue, beyond the label's neighborhood.
    """
    if not label.any():
        raise ValueError("Lumen edits require a nonempty label")
    box = _neighborhood(label)
    contrast = np.zeros(label.shape, np.float32)
    contrast[box] = _scale_hu(volume[box], label[box], recipe.plaque_seed)
    return contrast


def peel_edge(
    label: np.ndarray, contrast: np.ndarray, spacing_zyx: Sequence[float], recipe: LumenRecipe
) -> np.ndarray:
    """Move the label edge to the lumen without splitting a label component."""
    box, spacing = _neighborhood(label), np.asarray(spacing_zyx, dtype=float)
    vessel, contrast = label[box], contrast[box]
    brightness = np.minimum(contrast, 1)
    peak = ndimage.maximum_filter(
        _smooth_inside(brightness, vessel),
        footprint=_ball(recipe.peak_radius_mm, spacing),
        mode="constant",
        cval=-np.inf,
    )
    lumen = _peel(vessel, brightness < recipe.edge * peak)
    result = np.zeros_like(label)
    result[box] = _rejoin(lumen, vessel, contrast, spacing, recipe)
    return result


def remove_plaque(
    vessel: np.ndarray, detected: np.ndarray, contrast: np.ndarray, recipe: LumenRecipe
) -> PlaqueRemoval:
    """Grow bright CT and the detected calcium into their blur and peel both from the vessel.

    Bright noise enclosed by lumen remains.
    """
    box = bounding_box(contrast)
    plaque = detected.copy()
    plaque[box] |= ndimage.binary_propagation(
        contrast[box] > recipe.plaque_seed, _NEIGHBORS, mask=contrast[box] > recipe.plaque_growth
    )
    box = padded(bounding_box(vessel), 1)
    lumen = np.zeros_like(vessel)
    lumen[box] = _peel(vessel[box] & ~detected[box], plaque[box])
    return PlaqueRemoval(lumen, vessel & ~lumen, plaque)


def remove_fragments(
    lumen: np.ndarray, plaque: np.ndarray, spacing_zyx: Sequence[float], recipe: LumenRecipe
) -> np.ndarray:
    """Remove blurred plaque shells and every piece too small to be a vessel."""
    box, spacing = padded(bounding_box(lumen | plaque), 1), np.asarray(spacing_zyx, dtype=float)
    kept, blur, reach = lumen[box], plaque[box], recipe.blooming_mm
    distance = np.full(kept.shape, np.inf)
    if blur.any():
        distance = np.asarray(ndimage.distance_transform_edt(~blur, sampling=spacing))
    core = ndimage.binary_opening(kept, _ball(_SOLID_RADIUS_MM, spacing))
    kept = kept & (core | (distance > reach))

    # Shell remnants touch the vessel only at voxel edges and corners.
    pieces, count = ndimage.label(kept, _FACES)
    extent = np.asarray(ndimage.maximum(distance, pieces, range(count + 1)))
    remnants = _small(pieces, spacing, recipe) & (extent <= 3 * reach)
    kept &= ~remnants[pieces]
    pieces, _ = ndimage.label(kept, _NEIGHBORS)
    result = np.zeros_like(lumen)
    result[box] = kept & ~_small(pieces, spacing, recipe)[pieces]
    return result


def remove_far_layer(
    lumen: np.ndarray,
    calcium: np.ndarray,
    owners: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: Sequence[float],
    recipe: LumenRecipe,
) -> np.ndarray:
    """Remove lumen that wall calcium hides from its own centerline.

    ``remove_far_wall`` expects a layer one voxel thick. This step accepts any layer between
    calcium and the vessel border that fits within the same distance, and never disconnects
    the lumen. ``owners`` holds indices into ``paths``.
    """
    spacing = np.asarray(spacing_zyx, dtype=float)
    layer = _between(lumen, calcium, spacing, recipe.far_wall.exterior_mm) & (owners >= 0)
    voxels = np.argwhere(layer)
    branches = owners[layer]
    for branch in np.unique(branches):
        own = voxels[branches == branch]
        visible = own[~_hidden(own, lumen, calcium, paths[branch], spacing)]
        layer[_grid(visible)] = False
    return lumen & ~_expendable(layer, lumen)


def _neighborhood(label: BoolArray) -> tuple[slice, ...]:
    """Bound the label and the tissue shell around it."""
    return padded(bounding_box(label), _TISSUE_SHELL[1])


def _scale_hu(hu: np.ndarray, label: BoolArray, plaque: float) -> FloatArray:
    """Scale HU to vessel contrast, excluding plaque from the bright reference."""
    inner, outer = _TISSUE_SHELL
    shell = ndimage.binary_dilation(label, _NEIGHBORS, outer)
    shell &= ~ndimage.binary_dilation(label, _NEIGHBORS, inner)
    if not shell.any():
        raise ValueError("Lumen edits require background around the label")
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


def _smooth_inside(values: FloatArray, mask: BoolArray) -> FloatArray:
    """Average each mask voxel over the mask voxels in its 3×3×3 neighborhood."""
    support = ndimage.uniform_filter(mask.astype(np.float32), 3, mode="constant")
    total = ndimage.uniform_filter(np.where(mask, values, 0), 3, mode="constant")
    return np.where(mask, total / np.maximum(support, 1 / 27), -np.inf)


def _ball(radius_mm: float, spacing: np.ndarray) -> BoolArray:
    """Build a physical ball that at least reaches the neighbors along the finest axis."""
    radius = max(radius_mm, spacing.min())
    axes = [np.arange(-(radius // step), radius // step + 1) * step for step in spacing]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    return z**2 + y**2 + x**2 <= radius**2


def _peel(mask: BoolArray, removable: BoolArray) -> BoolArray:
    """Remove the removable voxels that connect to the background through each other."""
    removable = removable & mask
    exposed = removable & ndimage.binary_dilation(~mask, _FACES)
    return mask & ~ndimage.binary_propagation(exposed, _FACES, mask=removable)


def _rejoin(
    lumen: BoolArray,
    label: BoolArray,
    contrast: FloatArray,
    spacing: np.ndarray,
    recipe: LumenRecipe,
) -> BoolArray:
    """Connect the pieces of every label component, smallest first."""
    components, _ = ndimage.label(label, _NEIGHBORS)
    pieces, count = ndimage.label(lumen, _NEIGHBORS)
    boxes = component_boxes(pieces)
    margin = np.ceil(recipe.maximum_gap_mm / spacing).astype(int) + 1
    lumen = lumen.copy()
    for piece in np.argsort(np.bincount(pieces.ravel(), minlength=count + 1)[1:]) + 1:
        box = padded(boxes[piece - 1], margin)
        start = pieces[box] == piece
        component = components[box] == components[box][start][0]
        present = lumen[box] & component
        joined, _ = ndimage.label(present, _NEIGHBORS)
        own = np.isin(joined, np.unique(joined[start]))
        cost = np.where(component, 1 / np.clip(contrast[box], 0.1, 1), -1.0)
        route = _cheapest_route(own, present & ~own, cost, spacing)
        length = np.linalg.norm(np.diff(route, axis=0) * spacing, axis=1).sum()
        if length <= recipe.maximum_gap_mm:
            bridge = np.zeros_like(present)
            bridge[tuple(route.T)] = True
            bridge = ndimage.binary_dilation(bridge & ~present, _FACES)
            lumen[box] |= bridge & component & (contrast[box] <= recipe.plaque_seed)
    return lumen


def _cheapest_route(
    start: BoolArray, target: BoolArray, cost: FloatArray, spacing: np.ndarray
) -> IntArray:
    """Follow the cheapest voxels to the nearest target; empty if none can be reached."""
    ends = np.argwhere(target)
    if not len(ends):
        return ends
    router = MCP_Geometric(cost, sampling=tuple(spacing))
    distances, _ = router.find_costs(np.argwhere(start))
    end = ends[np.argmin(distances[tuple(ends.T)])]
    return np.asarray(router.traceback(end)) if np.isfinite(distances[tuple(end)]) else ends[:0]


def _small(pieces: IntArray, spacing: np.ndarray, recipe: LumenRecipe) -> BoolArray:
    """Select the pieces below the minimum volume, never the background."""
    small = np.bincount(pieces.ravel()) * spacing.prod() < recipe.minimum_volume_mm3
    small[0] = False
    return small


def _between(
    lumen: BoolArray, calcium: BoolArray, spacing: np.ndarray, maximum_mm: float
) -> BoolArray:
    """Select thin lumen with calcium and the vessel border on opposite sides."""
    between = np.zeros_like(lumen)
    if not calcium.any():
        return between
    box = bounding_box(lumen | calcium)
    # Background around the crop keeps the image boundary outside the vessel.
    inside, wall = (np.pad(mask[box], 1) for mask in (lumen, calcium))
    filled = ndimage.binary_fill_holes(inside | wall, _FACES)
    voxels = np.argwhere(inside)
    to_border, to_calcium = (
        _offsets_to_background(mask, voxels, spacing) for mask in (filled, ~wall)
    )
    gap = np.linalg.norm(to_border, axis=1) + np.linalg.norm(to_calcium, axis=1)
    opposite = np.einsum("ij,ij->i", to_border, to_calcium) <= 0
    thin = np.zeros_like(inside)
    thin[_grid(voxels[opposite & (gap <= maximum_mm)])] = True
    between[box] = thin[1:-1, 1:-1, 1:-1]
    return between


def _offsets_to_background(mask: BoolArray, voxels: IntArray, spacing: np.ndarray) -> np.ndarray:
    """Return the physical offset from each voxel to the nearest one outside the mask."""
    nearest = np.asarray(
        ndimage.distance_transform_edt(
            mask, sampling=spacing, return_distances=False, return_indices=True
        )
    )
    return (nearest[(slice(None), *voxels.T)].T - voxels) * spacing


def _hidden(
    voxels: IntArray, lumen: BoolArray, calcium: BoolArray, path: np.ndarray, spacing: np.ndarray
) -> BoolArray:
    """Select the voxels whose line to the nearest lumen centerline point crosses calcium."""
    _, nearest = cKDTree(path * spacing).query(voxels * spacing)
    centers = path[nearest]
    return lumen[_grid(centers)] & _crosses(calcium, centers, voxels)


def _crosses(mask: BoolArray, starts: np.ndarray, ends: np.ndarray) -> BoolArray:
    """Test each straight segment for a mask voxel at half-voxel steps."""
    steps = int(np.ceil(2 * np.abs(ends - starts).max())) + 1
    fractions = np.linspace(0, 1, steps)[:, None, None]
    return mask[_grid(starts + fractions * (ends - starts))].any(axis=0)


def _grid(points: np.ndarray) -> tuple[np.ndarray, ...]:
    """Index the voxels nearest to ZYX points."""
    return tuple(np.moveaxis(np.rint(points).astype(int), -1, 0))


def _expendable(removal: BoolArray, lumen: BoolArray) -> BoolArray:
    """Drop every connected removal that joins separate parts of the remaining lumen."""
    removal = removal.copy()
    parts, _ = ndimage.label(lumen & ~removal, _NEIGHBORS)
    groups, _ = ndimage.label(removal, _NEIGHBORS)
    for index, bounds in enumerate(component_boxes(groups), 1):
        box = padded(bounds, 1)
        group = groups[box] == index
        touched = parts[box][ndimage.binary_dilation(group, _NEIGHBORS)]
        if len(np.unique(touched[touched > 0])) > 1:
            removal[box] &= ~group
    return removal
