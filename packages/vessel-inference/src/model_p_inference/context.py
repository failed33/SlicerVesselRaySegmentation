"""ModelP's CT context rules shared by training's per-patch crop and serving's tiles.

Bounds are integer voxels, inclusive lower and exclusive upper. The patch frame is
relative to the patch corner ``trunc(center) - PATCH_SIZE // 2``; the source frame
indexes the CT. Training crops ``context_bounds`` per patch; serving encodes the
tiles of ``model_p_inference.tiles`` once per request.

Another crop yields the training features at every valid ray sample, exactly in
real arithmetic, when: (1) both lower corners are multiples of the encoder's
cumulative stride in the source grid, so every level's feature lattice coincides;
(2) every feature a valid sample reads lies at least the encoder's receptive radius
inside both crops, which ``required_context_halo`` guarantees for the training
crop; (3) the encoder normalizes only over channels per voxel; (4) both crops
replicate CT edge voxels by source position; (5) samples beyond the physical prefix
are masked. In float32 the features agree to rounding only: convolution
accumulation order and the grid-normalized sampling coordinates depend on the crop
extent and origin.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from vessel_rays.geometry import FIXED_POINT_SCALE

Triple = tuple[int, int, int]


def required_context_halo(spatial_strides: Sequence[Sequence[int]]) -> Triple:
    """Return the encoder's support radius plus trilinear interpolation, per ZYX axis.

    Each encoder level is a residual block of two 3x3x3 convolutions, the first with
    the level's stride (the native level has stride 1), and pointwise skips and
    projections. Feature centers keep the context's zero origin, so a level widens
    the radius by one cumulative stride before and one after its strided
    convolution. Trilinear sampling reads up to one final cumulative stride beyond a
    query. Strides (2, 2, 2) twice give receptive field 23 and halo 15.
    """
    radius = np.zeros(3, dtype=np.int64)
    cumulative = np.ones(3, dtype=np.int64)
    for stride in [(1, 1, 1), *spatial_strides]:
        radius += cumulative
        cumulative *= stride
        radius += cumulative
    return _triple(radius + cumulative)


def ray_boxes(
    origin_fp: np.ndarray, step_fp: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return each valid ray's floor and ceiling voxels of its origin and last valid sample.

    Sample k of a ray lies at ``origin + (k + 1) * step``; rays without a valid
    sample are dropped. Integer Q16 arithmetic keeps negative coordinates and ties.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    active = lengths > 0
    if not active.any():
        raise ValueError("CT context requires at least one valid physical ray")
    origins = np.asarray(origin_fp, dtype=np.int64)[active]
    ends = origins + lengths[active, None] * np.asarray(step_fp, dtype=np.int64)[active]
    low, high = np.minimum(origins, ends), np.maximum(origins, ends)
    return low // FIXED_POINT_SCALE, -(-high // FIXED_POINT_SCALE)


def ray_extent(
    origin_fp: np.ndarray, step_fp: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the box of all ``ray_boxes``: the voxel extent of the rays' valid samples."""
    low, high = ray_boxes(origin_fp, step_fp, lengths)
    return low.min(axis=0), high.max(axis=0)


def context_bounds(
    low: np.ndarray,
    high: np.ndarray,
    corner_zyx: Sequence[int] | np.ndarray,
    halo_voxels: int,
    grid_alignment_zyx: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return training's patch-frame context bounds of a patch-frame ray extent.

    The bounds add the halo and the upper trilinear neighbour, then align in the
    source frame. Add ``corner_zyx`` for source indices.
    """
    corner = np.asarray(corner_zyx, dtype=np.int64)
    alignment = np.asarray(grid_alignment_zyx, dtype=np.int64)
    lower = (corner + low - halo_voxels) // alignment * alignment
    upper = -(-(corner + high + halo_voxels + 1) // alignment) * alignment
    return lower - corner, upper - corner


def crop_volume(
    volume_zyx: np.ndarray,
    lower_zyx: Sequence[int] | np.ndarray,
    shape_zyx: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return a float32 copy of a source box, repeating edge voxels beyond the CT."""
    indices = [
        np.clip(np.arange(start, start + size), 0, extent - 1)
        for start, size, extent in zip(lower_zyx, shape_zyx, volume_zyx.shape, strict=True)
    ]
    return np.asarray(volume_zyx[np.ix_(*indices)], dtype=np.float32)


def crop_context(
    volume_zyx: np.ndarray,
    lower_zyx: Sequence[int] | np.ndarray,
    shape_zyx: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return float32 HU / 1000 of a source box, repeating edge voxels beyond the CT."""
    context = crop_volume(volume_zyx, lower_zyx, shape_zyx)
    context /= np.float32(1000)
    return context


def _triple(values: np.ndarray) -> Triple:
    z, y, x = (int(value) for value in values)
    return z, y, x
