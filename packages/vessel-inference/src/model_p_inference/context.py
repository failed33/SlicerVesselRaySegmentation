"""ModelP's CT context: training's exact per-patch bounds and serving's static box.

Bounds are integer voxels, inclusive lower and exclusive upper. The patch frame is
relative to the patch corner ``trunc(center) - PATCH_SIZE // 2``; the source frame
indexes the CT. Training crops ``context_bounds`` per patch. Serving crops one
``ContextBox`` shape per request, aligned in the same source grid, that contains
every patch's training bounds.

The larger crop yields the training features at every valid ray sample, exactly in
real arithmetic, when: (1) it contains the training bounds; (2) both lower corners
are multiples of the encoder's cumulative stride in the source grid, so every
level's feature lattice coincides; (3) the halo is at least
``required_context_halo`` on every axis, so no feature read by a valid sample sees
the training crop's zero padding; (4) the encoder normalizes only over channels per voxel; (5) both crops
replicate CT edge voxels by source position; (6) samples beyond the physical prefix
are masked. In float32 the features agree to rounding only: convolution
accumulation order and the grid-normalized sampling coordinates depend on the crop
extent and origin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ray_patch_inference.constants import RAY_LENGTH
from ray_patch_inference.planning import PatchSettings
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


def ray_extent(
    origin_fp: np.ndarray, step_fp: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the floor and ceiling voxels of all origins and last valid samples.

    Sample k of a ray lies at ``origin + (k + 1) * step``; rays without a valid
    sample are ignored. Integer Q16 arithmetic keeps negative coordinates and ties.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    active = lengths > 0
    if not active.any():
        raise ValueError("CT context requires at least one valid physical ray")
    origins = np.asarray(origin_fp, dtype=np.int64)[active]
    ends = origins + lengths[active, None] * np.asarray(step_fp, dtype=np.int64)[active]
    low = np.minimum(origins.min(axis=0), ends.min(axis=0))
    high = np.maximum(origins.max(axis=0), ends.max(axis=0))
    return low // FIXED_POINT_SCALE, -(-high // FIXED_POINT_SCALE)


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


def crop_context(
    volume_zyx: np.ndarray,
    lower_zyx: Sequence[int] | np.ndarray,
    shape_zyx: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return float32 HU / 1000 of a source box, repeating edge voxels beyond the CT."""
    indices = [
        np.clip(np.arange(start, start + size), 0, extent - 1)
        for start, size, extent in zip(lower_zyx, shape_zyx, volume_zyx.shape, strict=True)
    ]
    context = np.asarray(volume_zyx[np.ix_(*indices)], dtype=np.float32)
    context /= np.float32(1000)
    return context


@dataclass(frozen=True)
class ContextBox:
    """One request's static crop shape and its source-frame placement per patch."""

    margin_zyx: Triple
    shape_zyx: Triple
    alignment_zyx: Triple

    def lower(self, corner_zyx: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return the aligned source-frame lower corner for a patch corner."""
        alignment = np.asarray(self.alignment_zyx, dtype=np.int64)
        corner = np.asarray(corner_zyx, dtype=np.int64)
        return (corner - self.margin_zyx) // alignment * alignment


def context_box(
    step_fp: np.ndarray,
    halo_voxels: int,
    grid_alignment_zyx: Sequence[int],
    settings: PatchSettings,
) -> ContextBox:
    """Return the smallest static box containing every planned patch's training bounds.

    The planner gathers origins within ``[c - G/2, c + G/2)`` of a sampled origin
    ``c >= -0.5`` and places the corner at ``trunc(c) - P // 2``, so gathered
    origins lie in ``[-g - 1, P + g + 1)`` of the patch frame, with ``g`` the gather
    margin; the extra voxel covers ``trunc`` of centers in ``[-0.5, 0)``. Valid
    samples lie at most ``r = ceil(RAY_LENGTH * max|step| / Q)`` voxels from their
    origin. Training bounds therefore lie in ``[corner - a, corner + b)`` before
    alignment, with ``a = g + 1 + r + halo`` and ``b = P + g + 2 + r + halo``; the
    aligned lower corner is at most ``alignment - 1`` below ``corner - a``.
    """
    alignment = np.asarray(grid_alignment_zyx, dtype=np.int64)
    largest = np.abs(np.asarray(step_fp, dtype=np.int64)).max(axis=0)
    reach = -(-RAY_LENGTH * largest // FIXED_POINT_SCALE)
    gather = settings.gather_margin_voxels
    below = gather + 1 + reach + halo_voxels
    above = settings.patch_size + gather + 2 + reach + halo_voxels
    shape = -(-(below + above + alignment - 1) // alignment) * alignment
    return ContextBox(_triple(below), _triple(shape), _triple(alignment))


def _triple(values: np.ndarray) -> Triple:
    z, y, x = (int(value) for value in values)
    return z, y, x
