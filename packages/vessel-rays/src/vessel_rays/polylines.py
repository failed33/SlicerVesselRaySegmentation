"""Physical-distance sampling of ordered native-grid ZYX polylines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike

from vessel_rays.sampling import sample_origin_hu

_NEAR_ZERO = 1e-12


class PolylineSample(TypedDict):
    """Describe one ZYX polyline sample, its physical tangent, edge and origin HU."""

    position_zyx: np.ndarray
    edge_index: int
    tangent: np.ndarray
    initial_hu: float


_DEGENERATE_TANGENT = np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _validate_polyline(path_arr: np.ndarray, spacing_mm: float, spacing_arr: np.ndarray) -> None:
    if not np.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError("spacing_mm must be finite and positive")
    if spacing_arr.shape != (3,) or not np.all(np.isfinite(spacing_arr) & (spacing_arr > 0)):
        raise ValueError("spacing_zyx must contain three finite positive values")
    if path_arr.ndim != 2 or path_arr.shape[1] != 3 or not len(path_arr):
        raise ValueError("Each nonempty polyline must have shape (N, 3)")
    if not np.isfinite(path_arr).all():
        raise ValueError("Polyline coordinates must be finite")


def sample_polyline_geometry(
    path_arr: np.ndarray, spacing_mm: float, spacing_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Place ceil(length/spacing)+1 origins along a nonempty line's physical arclength.

    Origins include both endpoints; tangents use the resampled physical path.
    Adjacent chord lengths can be shorter at bends. Q16 quantization happens later.
    """
    _validate_polyline(path_arr, spacing_mm, spacing_arr)
    path_phys = path_arr * spacing_arr
    deltas = np.diff(path_phys, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    cum_length = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cum_length[-1]
    if len(path_arr) == 1 or total_length < _NEAR_ZERO:
        return path_arr[:1].copy(), _DEGENERATE_TANGENT[None, :].copy()

    n_samples = max(2, int(np.ceil(total_length / spacing_mm)) + 1)
    sample_dists = np.linspace(0, total_length, n_samples)

    seg_idx = np.searchsorted(cum_length, sample_dists, side="right") - 1
    np.clip(seg_idx, 0, len(path_arr) - 2, out=seg_idx)
    seg_start = cum_length[seg_idx]
    seg_len = seg_lengths[seg_idx]
    t = np.zeros_like(sample_dists)
    np.divide(sample_dists - seg_start, seg_len, out=t, where=seg_len > _NEAR_ZERO)
    np.clip(t, 0.0, 1.0, out=t)
    positions = path_arr[seg_idx] + t[:, None] * (path_arr[seg_idx + 1] - path_arr[seg_idx])
    return positions, _resampled_tangents(positions * spacing_arr)


def _resampled_tangents(physical: np.ndarray) -> np.ndarray:
    """Centered differences, one-sided endpoints, and deterministic cusp fallback."""
    tangents = np.empty_like(physical)
    tangents[0] = physical[1] - physical[0]
    tangents[-1] = physical[-1] - physical[-2]
    tangents[1:-1] = physical[2:] - physical[:-2]
    for index in np.flatnonzero(np.linalg.norm(tangents, axis=1) <= _NEAR_ZERO):
        following = physical[min(index + 1, len(physical) - 1)] - physical[index]
        preceding = physical[index] - physical[max(index - 1, 0)]
        tangents[index] = following if np.linalg.norm(following) > _NEAR_ZERO else preceding
    norms = np.linalg.norm(tangents, axis=1)
    valid = norms > _NEAR_ZERO
    tangents[valid] /= norms[valid, None]
    tangents[~valid] = _DEGENERATE_TANGENT
    return tangents


def sample_polylines(
    polylines_zyx: Sequence[np.ndarray | Sequence[Sequence[float]]],
    volume: np.ndarray,
    spacing_mm: float,
    spacing_zyx: ArrayLike,
) -> list[PolylineSample]:
    """Sample ordered ZYX lines and trilinear HU on the supplied CT grid.

    Spacing bounds continuous polyline arclength before Q16 and includes
    endpoints; a degenerate branch produces one origin. Tangents are normalized
    in physical space. Ownership lookup remains the caller's responsibility.
    """
    spacing_arr = np.asarray(spacing_zyx, dtype=np.float64)
    samples: list[PolylineSample] = []
    for edge_idx, path in enumerate(polylines_zyx):
        if len(path) == 0:
            continue
        positions, tangents = sample_polyline_geometry(
            np.asarray(path, dtype=np.float64), spacing_mm, spacing_arr
        )
        hu_values = sample_origin_hu(volume, positions)
        samples.extend(
            PolylineSample(
                position_zyx=pos, edge_index=edge_idx, tangent=tangent, initial_hu=float(hu)
            )
            for pos, tangent, hu in zip(positions, tangents, hu_values, strict=True)
        )
    return samples
