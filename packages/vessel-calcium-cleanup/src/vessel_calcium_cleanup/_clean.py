"""Clean one vessel label, or only detect the calcium inside it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from vessel_rays.sampling import SamplingBackend

from ._calcium import find_calcium
from ._far_wall import remove_far_wall
from ._lumen import peel_edge, remove_far_layer, remove_fragments, remove_plaque, vessel_contrast
from ._rays import cast_rays
from ._scan import Scan, crop_scan
from ._settings import LabelSettings

_STEPS = ("edge", "calcium", "plaque", "far_wall", "fragments", "far_layer")


@dataclass(frozen=True)
class CleanedLabel:
    """Return the cleaned label and what each step removed from it.

    Attributes
    ----------
    mask
        Boolean cleaned label on the grid of the CT.
    removed
        Boolean masks of the voxels removed by ``edge``, ``calcium``, ``plaque``,
        ``far_wall``, ``fragments`` and ``far_layer``, in this order. They are disjoint and,
        together with ``mask``, make up the original label.
    """

    mask: np.ndarray
    removed: dict[str, np.ndarray]


def clean_label(
    ct: np.ndarray,
    label: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing_zyx: Sequence[float],
    settings: LabelSettings = LabelSettings(),
    *,
    backend: SamplingBackend,
) -> CleanedLabel:
    """Reduce a vessel label to its contrast-filled lumen without wall calcium.

    Parameters
    ----------
    ct
        CT intensities in HU, in ZYX order.
    label
        Boolean vessel label on the same grid.
    centerlines
        One polyline per vessel branch, in ZYX voxel coordinates.
    spacing_zyx
        Voxel spacing in millimetres.
    settings
        Settings of every step.
    backend
        Sampler that casts the rays: ``"cpu"``, ``"numba"`` or ``"cuda"``.

    Raises
    ------
    ValueError
        If the label is empty, has no tissue around it, is not brighter than that tissue, or
        contains no centerline point.
    """
    scan = crop_scan(ct, label, centerlines, spacing_zyx, settings)
    spacing, lumen_settings = scan.spacing, settings.lumen
    contrast = vessel_contrast(scan.ct, scan.label, lumen_settings)
    vessel = peel_edge(scan.label, contrast, spacing, lumen_settings)
    branches = np.where(vessel, scan.branches, -1)
    calcium = _detect(scan, branches, settings, backend)

    lumen, plaque = remove_plaque(vessel, calcium, contrast, lumen_settings)
    removed = vessel & ~lumen
    walled = remove_far_wall(
        lumen, removed, branches, scan.centerlines, spacing, lumen_settings.far_wall
    )
    solid = remove_fragments(walled, plaque, spacing, lumen_settings)
    final = remove_far_layer(
        solid, removed, branches, scan.centerlines, spacing, lumen_settings.far_wall
    )

    masks = (scan.label, vessel, vessel & ~calcium, lumen, walled, solid, final)
    return CleanedLabel(
        mask=scan.restore(final),
        removed={
            step: scan.restore(before & ~after)
            for step, (before, after) in zip(_STEPS, pairwise(masks), strict=True)
        },
    )


def detect_calcium(
    ct: np.ndarray,
    label: np.ndarray,
    centerlines: Sequence[np.ndarray],
    spacing_zyx: Sequence[float],
    settings: LabelSettings = LabelSettings(),
    *,
    backend: SamplingBackend,
) -> np.ndarray:
    """Mark the calcium inside a vessel label, without moving the label's edge first.

    Takes the arguments of ``clean_label`` but does not use ``settings.lumen``. The result is
    a Boolean mask on the grid of the CT.
    """
    scan = crop_scan(ct, label, centerlines, spacing_zyx, settings)
    return scan.restore(_detect(scan, scan.branches, settings, backend))


def _detect(
    scan: Scan, branches: np.ndarray, settings: LabelSettings, backend: SamplingBackend
) -> np.ndarray:
    rays = cast_rays(scan, branches, settings, backend)
    return find_calcium(scan, branches, rays, settings.calcium)
