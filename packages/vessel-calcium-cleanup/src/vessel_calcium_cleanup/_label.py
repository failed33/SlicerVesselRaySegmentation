"""Compose the approved cleanup of one vessel label from its steps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from vessel_rays.branches import compute_branch_volume
from vessel_rays.sampling import SamplingBackend

from ._api import cleanup, cleanup_far_wall
from ._casting import cast_rays, restrict_rays
from ._config import CleanupRecipe, LabelRecipe, LumenRecipe
from ._lumen import (
    peel_edge,
    remove_far_layer,
    remove_fragments,
    remove_plaque,
    vessel_contrast,
)
from ._types import CleanupResult, RaySamples, SourceVolume


@dataclass(frozen=True)
class CleanedLabel:
    """Return the cleaned label and what each step removed from it.

    Attributes
    ----------
    mask
        Boolean cleaned label on the native ZYX grid.
    removed
        Boolean masks of the voxels removed by ``edge``, ``calcium``, ``plaque``,
        ``far_wall``, ``fragments`` and ``far_layer``, in this order. They are disjoint and,
        together with ``mask``, make up the original label.
    """

    mask: np.ndarray
    removed: dict[str, np.ndarray]


def clean_label(
    volume: np.ndarray,
    label: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: tuple[float, float, float],
    *,
    backend: SamplingBackend,
    recipe: LabelRecipe | None = None,
) -> CleanedLabel:
    """Reduce a vessel label to its contrast-filled lumen without wall calcium.

    Parameters
    ----------
    volume
        CT intensities in HU on the native ZYX grid.
    label
        Boolean vessel label on the same grid.
    paths
        Centerline polylines of the label in voxel ZYX, one per vessel branch.
    spacing_zyx
        Voxel spacing in millimetres.
    backend
        Sampler that casts the evidence rays: ``"cpu"``, ``"numba"`` or ``"cuda"``.
    recipe
        Settings of every step; the approved ``LabelRecipe()`` by default.

    Notes
    -----
    Inputs are borrowed and stay unchanged. The steps are public functions; calling them in
    the order below gives the same masks.
    """
    recipe = recipe or LabelRecipe()
    contrast = vessel_contrast(volume, label, recipe.lumen)
    vessel = peel_edge(label, contrast, spacing_zyx, recipe.lumen)

    owners = compute_branch_volume(label, paths, spacing_zyx)
    rays = cast_rays(volume, label, owners, paths, spacing_zyx, recipe.casting, backend=backend)
    detection = remove_calcium(volume, vessel, owners, rays, spacing_zyx, recipe.calcium)

    opened = remove_plaque(vessel, detection.removal, contrast, recipe.lumen)
    calcium = opened.calcium
    wall = remove_far_wall(opened.lumen, calcium, owners, paths, spacing_zyx, recipe.lumen)
    solid = remove_fragments(wall, opened.plaque, spacing_zyx, recipe.lumen)
    final = remove_far_layer(solid, calcium, owners, paths, spacing_zyx, recipe.lumen)

    names = ("edge", "calcium", "plaque", "far_wall", "fragments", "far_layer")
    masks = (label, vessel, detection.corrected, opened.lumen, wall, solid, final)
    removed = {
        name: before & ~after for name, (before, after) in zip(names, pairwise(masks), strict=True)
    }
    return CleanedLabel(final, removed)


def remove_calcium(
    volume: np.ndarray,
    vessel: np.ndarray,
    owners: np.ndarray,
    rays: RaySamples,
    spacing_zyx: Sequence[float],
    recipe: CleanupRecipe,
) -> CleanupResult:
    """Run ``cleanup`` on the evidence inside ``vessel``.

    ``owners`` and ``rays`` may come from a larger label that contains the vessel, such as
    the one before ``peel_edge``.
    """
    owners = np.where(vessel, owners, -1)
    source = SourceVolume(volume, vessel, owners, np.asarray(spacing_zyx))
    return cleanup(source, restrict_rays(rays, owners), recipe=recipe)


def remove_far_wall(
    lumen: np.ndarray,
    calcium: np.ndarray,
    owners: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: Sequence[float],
    recipe: LumenRecipe,
) -> np.ndarray:
    """Run both passes of ``cleanup_far_wall`` on a lumen and the calcium removed from it."""
    vessel = lumen | calcium
    return cleanup_far_wall(
        lumen,
        calcium,
        foreground=vessel,
        owners=np.where(vessel, owners, -1),
        spacing_zyx=np.asarray(spacing_zyx),
        source_paths=paths,
        lumen_paths=paths,
        recipe=recipe.far_wall,
    ).corrected
