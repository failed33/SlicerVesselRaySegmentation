"""Model-specific uint16 encoding of tangent-selected ray directions."""

from __future__ import annotations

import numpy as np
from vessel_rays.directions import select_top_by_tangent_weight
from vessel_rays.geometry import MIN_TANGENT_WEIGHT

_MAX_UINT16_INDEX_COUNT = int(np.iinfo(np.uint16).max) + 1


def compute_survivor_indices(
    base_dirs: np.ndarray,
    tangent: np.ndarray,
    num_rays: int,
    min_weight: float = MIN_TANGENT_WEIGHT,
) -> np.ndarray:
    """Compute survivor indices for tangent-weighted ray selection.

    Returns (num_rays,) uint16 array of indices into base_dirs.
    """
    if num_rays < 0:
        raise ValueError(f"num_rays must be non-negative, got {num_rays}")
    if num_rays > _MAX_UINT16_INDEX_COUNT:
        raise ValueError(f"num_rays exceeds uint16 capacity ({_MAX_UINT16_INDEX_COUNT})")
    if len(base_dirs) > _MAX_UINT16_INDEX_COUNT:
        raise ValueError(
            f"rays_oversample exceeds uint16 survivor-index capacity ({_MAX_UINT16_INDEX_COUNT})"
        )
    if len(base_dirs) < num_rays:
        raise ValueError(f"rays_oversample must be >= num_rays, got {len(base_dirs)} < {num_rays}")
    indices, _ = select_top_by_tangent_weight(base_dirs, tangent, num_rays, min_weight)
    return indices.astype(np.uint16)
