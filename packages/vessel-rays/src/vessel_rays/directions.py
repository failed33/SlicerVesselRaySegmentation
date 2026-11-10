"""Deterministic sphere directions and tangent-based selection in physical ZYX."""

from __future__ import annotations

import numpy as np

from .geometry import MIN_TANGENT_WEIGHT

_NEAR_ZERO = 1e-12


def generate_fibonacci_sphere(n: int) -> np.ndarray:
    """Generate n approximately uniform directions on the unit sphere.

    Uses the Fibonacci spiral method. Deterministic for a given n.

    Returns:
        (n, 3) float64 array of unit vectors in ZYX order.
    """
    if type(n) is not int or n < 0:
        raise ValueError("direction count must be a non-negative integer")
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    golden_ratio = (1 + np.sqrt(5)) / 2
    indices = np.arange(n)
    # Latitude: evenly spaced in [-1, 1]
    z = 1 - 2 * indices / (n - 1) if n > 1 else np.array([0.0])
    radius = np.sqrt(1 - z * z)
    # Longitude: golden angle increments
    theta = 2 * np.pi * indices / golden_ratio
    y = radius * np.sin(theta)
    x = radius * np.cos(theta)
    # Return in ZYX order to match volume indexing convention
    return np.column_stack([z, y, x])


def select_top_by_tangent_weight(
    directions: np.ndarray,
    tangent: np.ndarray,
    num_rays: int,
    min_weight: float = MIN_TANGENT_WEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top num_rays directions weighted by sin(angle_to_tangent).

    Returns:
        (indices, directions) -- indices into the input array, and the
        corresponding direction vectors.
    """
    if type(num_rays) is not int or not 0 <= num_rays <= len(directions):
        raise ValueError("num_rays must be an integer within the supplied direction count")
    if directions.ndim != 2 or directions.shape[1] != 3 or not np.isfinite(directions).all():
        raise ValueError("directions must contain finite ZYX vectors")
    if tangent.shape != (3,) or not np.isfinite(tangent).all():
        raise ValueError("tangent must contain one finite ZYX vector")
    if not np.isfinite(min_weight) or not 0 <= min_weight <= 1:
        raise ValueError("min_weight must lie in [0, 1]")
    tangent_norm = np.linalg.norm(tangent)
    if tangent_norm < _NEAR_ZERO:
        idx = np.arange(min(num_rays, len(directions)))
        return idx, directions[:num_rays].copy()

    tangent_unit = tangent / tangent_norm
    cos_angles = directions @ tangent_unit
    weights = np.sqrt(np.maximum(1 - cos_angles**2, 0.0))

    valid = weights >= min_weight
    valid_idx = np.where(valid)[0]
    valid_weights = weights[valid]

    if len(valid_idx) < num_rays:
        rejected_idx = np.where(~valid)[0]
        rejected_weights = weights[~valid]
        order = np.argsort(-rejected_weights)
        extra_needed = num_rays - len(valid_idx)
        combined_idx = np.concatenate([valid_idx, rejected_idx[order[:extra_needed]]])
        return combined_idx, directions[combined_idx]

    order = np.argsort(-valid_weights)
    selected_idx = valid_idx[order[:num_rays]]
    return selected_idx, directions[selected_idx]


def weight_directions_by_tangent(
    directions: np.ndarray,
    tangent: np.ndarray,
    num_rays: int,
    min_weight: float = MIN_TANGENT_WEIGHT,
) -> np.ndarray:
    """Weight directions by sin(angle_to_tangent) and select top num_rays.

    Args:
        directions: (M, 3) unit vectors (pre-generated oversampled set).
        tangent: (3,) vessel tangent vector.
        num_rays: Number of effective rays to return.
        min_weight: Minimum weight threshold for rejection.

    Returns:
        (num_rays, 3) unit vectors sorted by descending weight.
    """
    _, selected = select_top_by_tangent_weight(directions, tangent, num_rays, min_weight)
    return selected
