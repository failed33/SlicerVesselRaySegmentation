"""Deposit accumulators of ModelP's DeepSets bridge, chunk by chunk.

``deposit`` specifies a rays graph's chunk outputs and ``merge_partials`` the merge
kernel. Merging a request's chunks in order equals one deposit of all its rays:
counts and maxima exactly, sums up to the order of float32 additions. Embeddings
must be finite; padded and invalid samples deposit nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Deposits:
    """Per-voxel sums and maxima [voxels, hidden] and counts [voxels], all float32.

    Voxels without a deposit hold sum 0, maximum -inf and count 0.
    """

    total: np.ndarray
    maximum: np.ndarray
    count: np.ndarray


def deposit(
    embeddings: np.ndarray, voxel_indices: np.ndarray, ray_mask: np.ndarray, voxels: int
) -> Deposits:
    """Deposit [rays, samples, hidden] embeddings where the mask holds and 0 <= index < voxels."""
    valid = ray_mask & (voxel_indices >= 0) & (voxel_indices < voxels)
    index, values = voxel_indices[valid], embeddings[valid].astype(np.float32)
    hidden = embeddings.shape[-1]
    total = np.zeros((voxels, hidden), np.float32)
    maximum = np.full((voxels, hidden), -np.inf, np.float32)
    count = np.zeros(voxels, np.float32)
    np.add.at(total, index, values)
    np.maximum.at(maximum, index, values)
    np.add.at(count, index, np.float32(1))
    return Deposits(total, maximum, count)


def merge_partials(accumulated: Deposits | None, chunk: Deposits) -> Deposits:
    """Assign the first chunk (``accumulated is None``), then add sums and counts and keep maxima."""
    if accumulated is None:
        return Deposits(chunk.total.copy(), chunk.maximum.copy(), chunk.count.copy())
    return Deposits(
        accumulated.total + chunk.total,
        np.maximum(accumulated.maximum, chunk.maximum),
        accumulated.count + chunk.count,
    )
