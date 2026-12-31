"""Cast rays from the centerlines, choose among them and find where their HU rises."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass

import numpy as np
from vessel_rays.geometry import FIXED_POINT_SCALE, MIN_RAY_SAMPLES
from vessel_rays.lattice import round_fixed_to_voxel
from vessel_rays.origins import OriginRays, iter_origin_chunks, plan_origins
from vessel_rays.sampling import DEFAULT_MAX_RAYS, SampledProfiles, SamplingBackend, make_sampler

from ._scan import Scan
from ._settings import LabelSettings, RaySettings


@dataclass(frozen=True)
class Rays:
    """Rays in the order of their branches. Each one ends where it leaves its branch."""

    lattice: np.ndarray
    """Fixed-point ZYX origin and step per ray; sample ``i`` lies at ``origin + (i + 1) * step``."""
    branches: np.ndarray
    origins: np.ndarray
    """Number of the ray's origin; rays from the same position share it."""
    lengths: np.ndarray
    stable_lengths: np.ndarray
    """Leading samples whose HU stays close to that of the origin."""
    offsets: np.ndarray
    """Position of each ray's first sample in ``hu``."""
    hu: np.ndarray


@dataclass(frozen=True)
class RaySamples:
    """The samples of a few rays, one ray after the other."""

    voxels: np.ndarray
    hu: np.ndarray
    stable: np.ndarray
    lengths: np.ndarray
    origins: np.ndarray


def cast_rays(
    scan: Scan, branches: np.ndarray, settings: LabelSettings, backend: SamplingBackend
) -> Rays:
    """Sample the CT from the centerlines until each ray leaves its branch.

    Origins are planned on the whole label. ``branches`` may cover less of it; rays that
    start outside are dropped.
    """
    casting = settings.casting
    plan = plan_origins(
        scan.ct,
        scan.label,
        scan.branches,
        scan.centerlines,
        scan.spacing,
        sample_spacing_mm=casting.origin_spacing_mm,
    )
    if not plan.origins:
        raise ValueError("No centerline point lies inside the label")
    chunks = iter_origin_chunks(
        plan.origins, scan.spacing, num_rays=casting.num_rays, step_mm=casting.step_mm
    )
    samples = int(casting.length_mm / casting.step_mm)
    sampler = make_sampler(scan.ct, DEFAULT_MAX_RAYS, backend, scale=FIXED_POINT_SCALE)
    with closing(sampler):
        parts = [
            _inside_branch(
                chunk, sampler.sample(chunk.lattice, samples), branches, settings.calcium.rays
            )
            for chunk in chunks
        ]
    return _join(parts)


def select_rays(
    rays: Rays, rows: np.ndarray, lower: np.ndarray, upper: np.ndarray, budget: int
) -> np.ndarray:
    """Pick up to ``budget`` rays that cross a box, taking turns between their origins.

    Within an origin, rays with more samples inside the box come first.
    """
    hits = _count_inside(rays.lattice[rows], rays.lengths[rows], lower, upper)
    rows, hits = rows[hits > 0], hits[hits > 0]
    if not len(rows):
        return rows
    origins = rays.origins[rows]
    order = np.lexsort((-hits, origins))
    starts = np.r_[0, np.flatnonzero(np.diff(origins[order])) + 1]
    counts = np.diff(np.r_[starts, len(rows)])
    turn = np.arange(len(rows)) - np.repeat(starts, counts)
    best = order[starts]
    place = np.empty(len(best), np.intp)
    place[np.lexsort((best, -hits[best]))] = np.arange(len(best))
    return rows[order[np.lexsort((np.repeat(place, counts), turn))[:budget]]]


def collect_samples(rays: Rays, rows: np.ndarray) -> RaySamples:
    """Gather the samples of the given rays and round them to voxels."""
    lengths = rays.lengths[rows]
    ray = np.repeat(np.arange(len(rows)), lengths)
    index = np.arange(len(ray)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    lattice = rays.lattice[rows].astype(np.int64)[ray]
    return RaySamples(
        voxels=round_fixed_to_voxel(lattice[:, :3] + (index + 1)[:, None] * lattice[:, 3:]),
        hu=rays.hu[rays.offsets[rows][ray] + index],
        stable=index < rays.stable_lengths[rows][ray],
        lengths=lengths,
        origins=rays.origins[rows],
    )


def find_rise(
    hu: np.ndarray,
    lumen: np.ndarray,
    material: np.ndarray,
    reference: np.ndarray,
    settings: RaySettings,
) -> slice:
    """Find the samples of one ray where the HU rises from stable lumen into calcium.

    ``material`` marks samples in possible calcium. The last stable run of lumen before the
    first of them must end in a rise above the ``reference`` HU at that sample. The slice is
    empty if there is no such rise.
    """
    nothing = slice(0, 0)
    contact = int(material.argmax())
    if not material[contact]:
        return nothing
    lumen_hu = float(reference[contact])
    difference = hu - lumen_hu
    tolerance = max(
        settings.stable_max_deviation_fraction * abs(lumen_hu), settings.stable_min_tolerance_hu
    )
    stable = np.abs(difference) < tolerance
    edges = np.flatnonzero(np.diff(np.r_[False, lumen[:contact] & stable[:contact], False]))
    starts, stops = edges[::2], edges[1::2]
    starts = starts[stops - starts >= settings.stable_min_length]
    if not len(starts):
        return nothing
    changes = starts[-1] + np.flatnonzero(~stable[starts[-1] :])
    if not len(changes) or difference[changes[0]] < tolerance:
        return nothing
    start = int(changes[0])
    returns = np.flatnonzero(difference[start:] < tolerance)
    return slice(start, start + int(returns[0]) if len(returns) else len(hu))


def _inside_branch(
    rays: OriginRays, sampled: SampledProfiles, branches: np.ndarray, settings: RaySettings
) -> tuple[np.ndarray, ...]:
    """Keep the rays that start inside their branch, up to where they leave it."""
    indices, owners = sampled.voxel_indices, rays.branch_ids
    inside = (indices >= 0) & (branches.ravel()[indices] == owners[:, None])
    lengths = np.where(inside.all(axis=1), inside.shape[1], inside.argmin(axis=1))
    starts = tuple(round_fixed_to_voxel(rays.lattice[:, :3]).T)
    keep = (branches[starts] == owners) & (lengths > 0) & (sampled.valid_lengths >= MIN_RAY_SAMPLES)
    lengths, hu = lengths[keep], sampled.hu[keep]
    stable = _stable_lengths(hu, sampled.valid_lengths[keep], rays.origin_hu[keep], settings)
    return (
        rays.lattice[keep],
        owners[keep],
        lengths,
        np.minimum(stable, lengths),
        hu[np.arange(hu.shape[1]) < lengths[:, None]],
    )


def _join(parts: list[tuple[np.ndarray, ...]]) -> Rays:
    lattice, owners, lengths, stable_lengths, hu = map(np.concatenate, zip(*parts, strict=True))
    return Rays(
        lattice=lattice,
        branches=owners,
        origins=_number_origins(lattice[:, :3]),
        lengths=lengths,
        stable_lengths=stable_lengths,
        offsets=np.cumsum(lengths) - lengths,
        hu=hu,
    )


def _stable_lengths(
    hu: np.ndarray, valid_lengths: np.ndarray, origin_hu: np.ndarray, settings: RaySettings
) -> np.ndarray:
    """Count each ray's samples before its HU first departs from that of its origin.

    A departure before the smallest stable length leaves no stable sample at all.
    """
    tolerance = np.maximum(
        settings.stable_max_deviation_fraction * np.abs(origin_hu.astype(float)),
        settings.stable_min_tolerance_hu,
    ).astype(np.float32)
    departed = np.abs(hu - origin_hu[:, None]) >= tolerance[:, None]
    departed &= np.arange(hu.shape[1]) < valid_lengths[:, None]
    departs, first = departed.any(axis=1), departed.argmax(axis=1)
    return np.where(departs, np.where(first < settings.stable_min_length, 0, first), valid_lengths)


def _number_origins(positions: np.ndarray) -> np.ndarray:
    """Number the distinct rows of ``positions``, in which equal rows follow each other."""
    if not len(positions):
        return np.empty(0, np.intp)
    starts = np.r_[0, np.flatnonzero(np.any(positions[1:] != positions[:-1], axis=1)) + 1]
    _, numbers = np.unique(positions[starts], axis=0, return_inverse=True)
    return np.repeat(numbers, np.diff(np.r_[starts, len(positions)]))


def _count_inside(
    lattice: np.ndarray, lengths: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Count each ray's samples whose voxel lies in the half-open box.

    Half-to-even rounding maps one interval of fixed-point positions to the box on every
    axis. Its bounds give the first and last sample without computing the positions.
    """
    half = FIXED_POINT_SCALE // 2
    lowest = lower * FIXED_POINT_SCALE - half + lower % 2
    highest = upper * FIXED_POINT_SCALE - half + upper % 2 - 1
    origin, step = lattice[:, :3].astype(np.int64), lattice[:, 3:].astype(np.int64)
    near = np.where(step < 0, origin - highest, lowest - origin)
    far = np.where(step < 0, origin - lowest, highest - origin)
    size = np.maximum(np.abs(step), 1)
    moving = step != 0
    enter = np.where(moving, -(-near // size), 1).max(axis=1)
    leave = np.where(moving, far // size, lengths[:, None]).min(axis=1)
    crosses = np.all(moving | ((near <= 0) & (far >= 0)), axis=1)
    count = np.minimum(leave, lengths) - np.maximum(enter, 1) + 1
    return np.where(crosses, np.maximum(count, 0), 0)
