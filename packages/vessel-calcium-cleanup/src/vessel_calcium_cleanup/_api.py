"""Whole-source cleanup, independent of storage, training and scheduling."""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np

from ._config import CleanupRecipe, FarWallRecipe
from ._far_wall import axial_edits, diagonal_edits
from ._fusion import fuse_source_evidence
from ._sampling import SourceRays
from ._source import collect_source_evidence
from ._types import (
    CleanupEvidence,
    CleanupResult,
    FarWallResult,
    RaySamples,
    SourceVolume,
    _validate_spacing,
)


def cleanup(
    source: SourceVolume,
    rays: RaySamples,
    *,
    recipe: CleanupRecipe,
) -> CleanupResult:
    """Remove supported calcium proposals while preserving the native grid.

    Owner-local evidence is collected in bounded, aligned tiles. Final seed
    qualification and 26-connected growth operate across the complete source,
    including owner/tile seams. Unowned foreground is retained. A complete,
    explicit recipe is required for every execution.

    Parameters
    ----------
    source
        CT, original foreground, ownership and spacing on one native ZYX grid.
    rays
        Already sampled physical HU rays on the same absolute fixed-point grid.
    recipe
        Typed configuration; start with ``load_recipe()`` and use
        ``dataclasses.replace`` to change settings. ``from_record`` validates
        complete external records.

    Notes
    -----
    The returned masks have the source shape and Boolean dtype. Corrected
    foreground is the original foreground minus removal. Output arrays belong
    to the caller. Inputs are borrowed and must remain unchanged during the
    call; cleanup performs no file I/O and retains no invocation state.
    Raw ray casting and backend selection belong to the upstream producer;
    cleanup reuses the supplied HU samples.
    """
    indexed = SourceRays(rays, source.spacing_zyx)
    local = collect_source_evidence(source, indexed, recipe)
    result = fuse_source_evidence(source, local, recipe.algorithm)
    removal = result.removal
    settings = recipe.to_dict()
    foreground_count = int(source.foreground.sum())
    evidence = CleanupEvidence(
        recipe_document=json.dumps(settings, sort_keys=True, allow_nan=False),
        coverage=local.coverage,
        fusion=result.counts,
        original_foreground=foreground_count,
        removed_voxels=result.counts["combined_remove"],
        unowned_foreground_preserved=foreground_count - local.coverage["owned_foreground"],
    )
    return CleanupResult(corrected=source.foreground & ~removal, removal=removal, evidence=evidence)


def cleanup_far_wall(
    lumen: np.ndarray,
    calcium: np.ndarray,
    *,
    foreground: np.ndarray,
    owners: np.ndarray,
    spacing_zyx: np.ndarray,
    source_paths: Sequence[np.ndarray],
    lumen_paths: Sequence[np.ndarray],
    recipe: FarWallRecipe,
) -> FarWallResult:
    """Remove the thin label left behind wall calcium, in two passes on the native grid.

    Parameters
    ----------
    lumen
        Boolean lumen without calcium.
    calcium
        Boolean calcium-only mask returned by ``cleanup(...).removal``.
    foreground
        Boolean vessel foreground supplied to the detector, after any erosion.
    owners
        Pre-cleanup branch IDs, indexing source_paths; negative IDs are unowned.
    spacing_zyx
        Native voxel spacing in millimetres.
    source_paths
        Pre-cleanup branch polylines in voxel ZYX, ordered by owner ID.
    lumen_paths
        Centerline polylines cast on the retained lumen before either wall pass.
        The first pass protects their rasterized voxels.
    recipe
        Physical limits; ``FarWallRecipe()`` holds the approved ones.

    Notes
    -----
    This separate label stage borrows its inputs and performs no I/O. Persist
    both edit sets alongside the detector evidence and source geometry identities.
    """
    _validate_wall_grids(lumen, calcium, foreground, owners)
    spacing = np.asarray(spacing_zyx, dtype=float)
    _validate_spacing(spacing, "spacing_zyx must contain three finite positive millimetre lengths")
    record = json.dumps(recipe.to_dict(), sort_keys=True, allow_nan=False)
    sites = np.argwhere(calcium)
    if not len(sites):
        return FarWallResult(lumen.copy(), sites, sites.copy(), 0, record)
    if np.any(lumen[tuple(sites.T)]) or not np.all(foreground[tuple(sites.T)]):
        raise ValueError("Calcium must be removed from lumen and present in pre-calcium foreground")
    corrected, axial = axial_edits(
        lumen, sites, foreground, owners, spacing, source_paths, lumen_paths
    )
    additional, protected = diagonal_edits(
        corrected, calcium, foreground, owners, spacing, axial, recipe
    )
    corrected[tuple(additional.T)] = False
    return FarWallResult(corrected, axial, additional, protected, record)


def _validate_wall_grids(
    lumen: np.ndarray, calcium: np.ndarray, foreground: np.ndarray, owners: np.ndarray
) -> None:
    if lumen.ndim != 3 or any(grid.shape != lumen.shape for grid in (calcium, foreground, owners)):
        raise ValueError("Lumen, calcium, foreground and owners must share the native ZYX grid")
    if any(mask.dtype != bool for mask in (lumen, calcium, foreground)):
        raise ValueError("Supply binary Boolean masks for lumen, calcium and foreground")
