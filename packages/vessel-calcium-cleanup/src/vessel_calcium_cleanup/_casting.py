"""Cast evidence rays from owned centerlines and confine them to a smaller vessel."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace

import numpy as np
from vessel_rays.geometry import FIXED_POINT_SCALE, MIN_RAY_SAMPLES
from vessel_rays.lattice import inside_volume, round_fixed_to_voxel
from vessel_rays.origins import OriginRays, iter_origin_chunks, plan_origins
from vessel_rays.sampling import DEFAULT_MAX_RAYS, SampledProfiles, SamplingBackend, make_sampler

from ._config import CastingConfig
from ._types import RaySamples

_BLOCK_RAYS = 4096


def cast_rays(
    volume: np.ndarray,
    label: np.ndarray,
    owners: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: tuple[float, float, float],
    casting: CastingConfig,
    *,
    backend: SamplingBackend,
) -> RaySamples:
    """Sample CT rays from every path point that its own branch owns.

    Parameters
    ----------
    volume
        CT intensities in HU on the native ZYX grid.
    label
        Boolean vessel label that contains the centerlines.
    owners
        Branch IDs from ``vessel_rays.branches.compute_branch_volume``.
    paths
        Centerline polylines in voxel ZYX, ordered by owner ID.
    spacing_zyx
        Voxel spacing in millimetres.
    casting
        Origin spacing, ray count and ray length.
    backend
        Sampler of ``vessel_rays.sampling.make_sampler``.

    Raises
    ------
    ValueError
        If no path point lies in label voxels of its own branch.
    """
    plan = plan_origins(
        volume, label, owners, paths, spacing_zyx, sample_spacing_mm=casting.origin_spacing_mm
    )
    if not plan.origins:
        raise ValueError("No centerline point lies inside the label")
    chunks = iter_origin_chunks(
        plan.origins, spacing_zyx, num_rays=casting.num_rays, step_mm=casting.step_mm
    )
    sampler = make_sampler(volume, DEFAULT_MAX_RAYS, backend, scale=FIXED_POINT_SCALE)
    with closing(sampler):
        columns = [
            _observations(rays, sampler.sample(rays.lattice, casting.samples), owners)
            for rays in chunks
        ]
    lattice, lengths, hu, prefix, branches, origin_hu = map(
        np.concatenate, zip(*columns, strict=True)
    )
    return RaySamples(
        origins_zyx_fixed=lattice[:, :3],
        steps_zyx_fixed=lattice[:, 3:],
        offsets=np.r_[0, np.cumsum(lengths)],
        hu=hu,
        positive_prefix=prefix,
        owners=branches,
        origin_hu=origin_hu,
    )


def _observations(
    rays: OriginRays, sampled: SampledProfiles, owners: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Pack the kept rays with their samples and first-exit labels."""
    keep = sampled.valid_lengths >= MIN_RAY_SAMPLES
    lengths, branches = sampled.valid_lengths[keep], rays.branch_ids[keep]
    valid = np.arange(sampled.hu.shape[1]) < lengths[:, None]
    owned = valid.copy()
    owned[valid] = owners.ravel()[sampled.voxel_indices[keep][valid]] == np.repeat(
        branches, lengths
    )
    prefix = np.logical_and.accumulate(owned, axis=1)[valid]
    hu = sampled.hu[keep][valid]
    return rays.lattice[keep], lengths, hu, prefix, branches, rays.origin_hu[keep]


def restrict_rays(rays: RaySamples, owners: np.ndarray) -> RaySamples:
    """End each ray's positive prefix where it leaves its branch in ``owners``.

    ``owners`` must be a subset of the ownership that labelled the rays. Rays whose origin
    is no longer owned keep an empty prefix.
    """
    prefix = np.zeros_like(rays.positive_prefix)
    for start in range(0, len(rays.owners), _BLOCK_RAYS):
        stop = min(start + _BLOCK_RAYS, len(rays.owners))
        offsets = rays.offsets[start : stop + 1]
        lengths = np.diff(offsets)
        samples = slice(int(offsets[0]), int(offsets[-1]))
        valid = np.arange(lengths.max()) < lengths[:, None]
        membership = np.zeros_like(valid)
        membership[valid] = rays.positive_prefix[samples]
        origins = rays.origins_zyx_fixed[start:stop].astype(np.int64)
        branches = rays.owners[start:stop]
        origin_owners = _owners_at(owners, round_fixed_to_voxel(origins, rays.scale))
        membership &= (origin_owners == branches)[:, None]
        rows, positions = np.nonzero(membership)
        steps = rays.steps_zyx_fixed[start:stop].astype(np.int64)
        voxels = round_fixed_to_voxel(
            origins[rows] + steps[rows] * (positions[:, None] + 1), rays.scale
        )
        membership[rows, positions] = _owners_at(owners, voxels) == branches[rows]
        prefix[samples] = np.logical_and.accumulate(membership, axis=1)[valid]
    return replace(rays, positive_prefix=prefix)


def _owners_at(owners: np.ndarray, voxels: np.ndarray) -> np.ndarray:
    inside = inside_volume(voxels, owners.shape)
    found = np.full(len(voxels), -1, dtype=owners.dtype)
    found[inside] = owners[tuple(voxels[inside].T)]
    return found
