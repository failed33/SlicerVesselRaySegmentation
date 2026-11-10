"""Chunked ModelP deposits merge into one deposit of all rays."""

from __future__ import annotations

import numpy as np
from model_p_inference.accumulation import deposit, merge_partials


def test_merged_chunks_equal_one_deposit_of_all_rays():
    rng = np.random.default_rng(5)
    rays, samples, hidden, voxels, chunk = 70, 12, 4, 30, 32
    embeddings = rng.standard_normal((rays, samples, hidden)).astype(np.float32)
    indices = rng.integers(-1, voxels + 2, (rays, samples))
    # The last voxels receive nothing; indices beyond the grid never deposit.
    indices[(indices >= voxels - 3) & (indices < voxels)] = voxels + 1
    mask = rng.random((rays, samples)) < 0.8
    # The last chunk is padded with rays that never deposit.
    padding = -rays % chunk
    embeddings = np.concatenate([embeddings, np.full((padding, samples, hidden), np.nan)])
    indices = np.concatenate([indices, np.full((padding, samples), -1)])
    mask = np.concatenate([mask, np.zeros((padding, samples), bool)])
    merged = None
    for start in range(0, len(mask), chunk):
        rows = slice(start, start + chunk)
        merged = merge_partials(
            merged, deposit(embeddings[rows], indices[rows], mask[rows], voxels)
        )
    assert merged is not None
    whole = deposit(embeddings, indices, mask, voxels)
    np.testing.assert_array_equal(merged.count, whole.count)
    np.testing.assert_array_equal(merged.maximum, whole.maximum)
    np.testing.assert_allclose(merged.total, whole.total, rtol=1e-6, atol=1e-6)
    empty = whole.count == 0
    assert empty.any() and np.all(whole.maximum[empty] == -np.inf)
    assert np.all(whole.total[empty] == 0)
