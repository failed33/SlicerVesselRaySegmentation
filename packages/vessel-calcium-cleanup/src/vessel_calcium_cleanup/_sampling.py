"""Native-grid tiling, deterministic ray selection and bounded preparation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from vessel_rays.lattice import (
    ray_positions_fixed,
    round_fixed_to_voxel,
    validate_position_range,
)

from ._config import SamplingConfig
from ._types import CleanupTile, PreparedRay, RaySamples


def source_tiles(
    shape: tuple[int, ...], spacing: np.ndarray, stride: int, sampling: SamplingConfig
) -> Iterator[CleanupTile]:
    """Cover the native grid exactly once; retain the absolute HU-cell lattice."""
    width = np.maximum(stride, np.ceil(sampling.core_mm / spacing / stride).astype(int) * stride)
    halo = np.maximum(
        stride,
        np.ceil((sampling.context_mm - sampling.core_mm) / 2 / spacing / stride).astype(int)
        * stride,
    )
    for lower in product(*(range(0, size, int(step)) for size, step in zip(shape, width))):
        lower = np.asarray(lower)
        upper = np.minimum(lower + width, shape)
        yield CleanupTile(
            lower, upper, np.maximum(lower - halo, 0), np.minimum(upper + halo, shape)
        )


def owner_tile(tile: CleanupTile, claimed: np.ndarray, stride: int) -> CleanupTile:
    """Bound one owner's context, retaining background and the HU-cell lattice."""
    bounds = ndimage.find_objects(claimed, max_label=1)[0]
    if bounds is None:
        raise ValueError("An owner context requires foreground")
    lower = np.maximum((np.array([part.start for part in bounds], int) - 1) // stride * stride, 0)
    upper = np.minimum(
        (np.array([part.stop for part in bounds]) + stride) // stride * stride, claimed.shape
    )
    return replace(
        tile, context_lower=tile.context_lower + lower, context_upper=tile.context_lower + upper
    )


class SourceRays:
    """Read-only origin index; selection policy and preparation remain call-local."""

    def __init__(self, samples: RaySamples, spacing: np.ndarray) -> None:
        self.samples = samples
        self.spacing = spacing
        count = len(samples.offsets) - 1
        self.prefix = np.empty(count, np.int32)
        self.prefix_lower = np.empty((count, 3), np.int32)
        self.prefix_upper = np.empty((count, 3), np.int32)
        self.reach_mm = 0.0
        for start in range(0, count, 2048):
            stop = min(start + 2048, count)
            offsets = samples.offsets[start : stop + 1]
            prefix = np.add.reduceat(
                samples.positive_prefix[offsets[0] : offsets[-1]],
                offsets[:-1] - offsets[0],
                dtype=np.int32,
            )
            self.prefix[start:stop] = prefix
            origins = samples.origins_zyx_fixed[start:stop].astype(np.int64)
            steps = samples.steps_zyx_fixed[start:stop].astype(np.int64)
            physical_steps = steps.astype(np.float64) / samples.scale * spacing
            reach = np.max(np.linalg.norm(physical_steps, axis=1) * prefix, initial=0)
            self.reach_mm = float(np.maximum(self.reach_mm, reach))
            first = round_fixed_to_voxel(origins + steps, samples.scale)
            last = round_fixed_to_voxel(origins + steps * prefix[:, None], samples.scale)
            self.prefix_lower[start:stop] = np.minimum(first, last)
            self.prefix_upper[start:stop] = np.maximum(first, last)
        self.order = np.lexsort(samples.origins_zyx_fixed.T[::-1])
        origins = samples.origins_zyx_fixed[self.order]
        starts = (
            np.r_[0, np.flatnonzero(np.any(origins[1:] != origins[:-1], axis=1)) + 1]
            if len(origins)
            else np.empty(0, np.intp)
        )
        self.group_offsets = np.r_[starts, len(origins)]
        group_dtype = np.min_scalar_type(max(len(starts) - 1, 0))
        self.origin_of_ray = np.empty(len(origins), group_dtype)
        self.origin_of_ray[self.order] = np.repeat(
            np.arange(len(starts), dtype=group_dtype), np.diff(self.group_offsets)
        )
        self.tree = cKDTree(origins[starts] / samples.scale * spacing)
        self.group_lower = np.minimum.reduceat(self.prefix_lower[self.order], starts, axis=0)
        self.group_upper = np.maximum.reduceat(self.prefix_upper[self.order], starts, axis=0)

    def candidates(self, tile: CleanupTile) -> np.ndarray:
        """Query spatial groups once per core, before partitioning them by owner."""
        center = (tile.lower + tile.upper - 1) / 2
        radius = np.linalg.norm((tile.upper - tile.lower) * self.spacing / 2) + self.reach_mm
        groups = np.asarray(
            self.tree.query_ball_point(center * self.spacing, np.nextafter(radius, np.inf)),
            dtype=np.intp,
        )
        groups = groups[
            np.all(
                (self.group_upper[groups] >= tile.lower) & (self.group_lower[groups] < tile.upper),
                axis=1,
            )
        ]
        if not len(groups):
            return np.empty(0, dtype=np.int64)
        candidates = np.concatenate(
            [self.order[self.group_offsets[g] : self.group_offsets[g + 1]] for g in groups]
        )
        return candidates[
            (self.prefix[candidates] > 0)
            & np.all(
                (self.prefix_upper[candidates] >= tile.lower)
                & (self.prefix_lower[candidates] < tile.upper),
                axis=1,
            )
        ]

    def _prefix_hits(self, tile: CleanupTile, rows: np.ndarray) -> np.ndarray:
        # The inverse of half-to-even rounding is an integer half-open slab.
        # Intersect its three time intervals instead of materializing every
        # sample point (including samples beyond each ray's own prefix).
        scale = self.samples.scale
        lower = tile.lower * scale - scale // 2 + (tile.lower & 1)
        upper = tile.upper * scale - scale // 2 + (tile.upper & 1)
        origin = self.samples.origins_zyx_fixed[rows].astype(np.int64)
        step = self.samples.steps_zyx_fixed[rows].astype(np.int64)
        negative = step < 0
        first = np.where(negative, origin - upper + 1, lower - origin)
        last = np.where(negative, origin - lower, upper - 1 - origin)
        divisor = np.maximum(np.abs(step), 1)
        enter = -np.floor_divide(-first, divisor)
        leave = np.floor_divide(last, divisor)
        stationary = step == 0
        enter[stationary] = 1
        leave = np.where(stationary, self.prefix[rows, None], leave)
        start = np.maximum(enter.max(axis=1), 1)
        stop = np.minimum(leave.min(axis=1), self.prefix[rows])
        hits = np.maximum(stop - start + 1, 0)
        hits[np.any(stationary & ((origin < lower) | (origin >= upper)), axis=1)] = 0
        return hits

    def select(self, tile: CleanupTile, candidates: np.ndarray, *, budget: int) -> list[int]:
        """Rank intersecting owner prefixes and share the budget across origin groups."""
        if budget < 0:
            raise ValueError("Ray selection budget must be nonnegative")
        if not budget or not len(candidates):
            return []
        hits = np.empty(len(candidates), np.int64)
        for start in range(0, len(candidates), 2048):
            rows = candidates[start : start + 2048]
            contained = np.all(
                (self.prefix_lower[rows] >= tile.lower) & (self.prefix_upper[rows] < tile.upper),
                axis=1,
            )
            block = self.prefix[rows].astype(np.int64)
            if not contained.all():
                block[~contained] = self._prefix_hits(tile, rows[~contained])
            hits[start : start + len(rows)] = block
        valid = hits > 0
        rows, hits = candidates[valid], hits[valid]
        if not len(rows):
            return []
        groups = self.origin_of_ray[rows]
        order = np.lexsort((rows, -hits, groups))
        starts = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]
        counts = np.diff(np.r_[starts, len(rows)])
        best = order[starts]
        origin_order = np.lexsort((rows[best], -hits[best]))
        rank = np.arange(min(budget, int(counts.max())))[:, None]
        positions = starts[origin_order][None, :] + rank
        positions = positions[rank < counts[origin_order]][:budget]
        return rows[order[positions]].tolist()

    def capture(
        self, selected: list[int], tile: CleanupTile, owners: np.ndarray
    ) -> tuple[PreparedRay, ...]:
        """Prepare only selected rays, retaining absolute rounding before crop translation."""
        if len(selected) == 1:
            row = selected[0]
            origin = round_fixed_to_voxel(self.samples.origins_zyx_fixed[row], self.samples.scale)
            inside = bool(np.all((origin >= 0) & (origin < owners.shape)))
            if inside:
                inside = bool(owners[tuple(origin)] == self.samples.owners[row])
            return (self._prepare(row, tile, inside),)
        origin_voxels = round_fixed_to_voxel(
            self.samples.origins_zyx_fixed[selected], self.samples.scale
        )
        origin_inside = np.all((origin_voxels >= 0) & (origin_voxels < owners.shape), axis=1)
        valid = np.flatnonzero(origin_inside)
        origin_inside[valid] = (
            owners[tuple(origin_voxels[valid].T)] == self.samples.owners[selected][valid]
        )
        if not selected:
            return ()
        rows = np.asarray(selected, dtype=np.intp)
        lengths = self.samples.offsets[rows + 1] - self.samples.offsets[rows]
        origins = self.samples.origins_zyx_fixed[rows]
        steps = self.samples.steps_zyx_fixed[rows]
        try:
            validate_position_range(origins, steps, int(lengths.max()))
        except OverflowError:
            # A long ray and a large origin need not belong to the same row.
            for origin, step, length in zip(origins, steps, lengths, strict=True):
                validate_position_range(origin, step, int(length))
        offsets = np.r_[0, np.cumsum(lengths)]
        ray_of_sample = np.repeat(np.arange(len(rows)), lengths)
        times = np.arange(offsets[-1]) - offsets[ray_of_sample] + 1
        positions = (
            origins[ray_of_sample].astype(np.int64)
            + steps[ray_of_sample].astype(np.int64) * times[:, None]
        )
        voxels = round_fixed_to_voxel(positions, self.samples.scale) - tile.context_lower
        inside = np.all((voxels >= 0) & (voxels < tile.context_upper - tile.context_lower), axis=1)
        return tuple(
            self._prepared_ray(row, voxels[start:stop], inside[start:stop], bool(verified))
            for row, start, stop, verified in zip(
                selected, offsets[:-1], offsets[1:], origin_inside, strict=True
            )
        )

    def _prepare(self, row: int, tile: CleanupTile, origin_inside: bool) -> PreparedRay:
        samples = self.samples
        start, stop = samples.offsets[row : row + 2]
        origin = samples.origins_zyx_fixed[row]
        voxels = (
            round_fixed_to_voxel(
                ray_positions_fixed(origin, samples.steps_zyx_fixed[row], int(stop - start)),
                samples.scale,
            )
            - tile.context_lower
        )
        inside = np.all((voxels >= 0) & (voxels < tile.context_upper - tile.context_lower), axis=1)
        return self._prepared_ray(row, voxels, inside, origin_inside)

    def _prepared_ray(
        self, row: int, voxels: np.ndarray, inside: np.ndarray, origin_inside: bool
    ) -> PreparedRay:
        samples = self.samples
        start, stop = samples.offsets[row : row + 2]
        return PreparedRay(
            hu=samples.hu[start:stop].astype(np.float32, copy=False),
            voxels=voxels,
            inside=inside,
            gt_exit=int(self.prefix[row]),
            origin=tuple(int(value) for value in samples.origins_zyx_fixed[row]),
            origin_inside=origin_inside,
            origin_hu=float(samples.origin_hu[row]),
        )
