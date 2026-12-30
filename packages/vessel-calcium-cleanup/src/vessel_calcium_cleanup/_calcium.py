"""Detect calcium branch by branch in tiles, then grow it across all of them."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from vessel_rays.branches import bounding_box

from ._evidence import Evidence, Region, gather_evidence
from ._rays import Rays, collect_samples, select_rays
from ._scan import Scan
from ._settings import CalciumSettings, SamplingSettings
from ._surfaces import body_support
from ._voxels import NEIGHBORS, padded

_WORKERS = 4


def find_calcium(
    scan: Scan, branches: np.ndarray, rays: Rays, settings: CalciumSettings
) -> np.ndarray:
    """Mark the calcium in the voxels of ``branches``.

    Every tile judges its own voxels of one branch at a time, but looks at the branch in a
    wider context. Certain calcium then grows through probable calcium across all tiles.
    """
    jobs = list(_split(scan, branches, settings))
    with ThreadPoolExecutor(_WORKERS) as executor:
        results = executor.map(lambda job: _judge(job, scan, branches, rays, settings), jobs)
        seed, growth, normal = (np.zeros(branches.shape, dtype=bool) for _ in range(3))
        for job, evidence in zip(jobs, results, strict=True):
            voxels = tuple(job.voxels.T)
            seed[voxels] = evidence.seed
            growth[voxels] = evidence.growth
            normal[voxels] = evidence.normal
    return _grow(seed, growth, normal, scan.spacing, settings.minimum_bulk_voxels)


@dataclass(frozen=True)
class _Job:
    """The voxels of one branch in one tile."""

    branch: int
    voxels: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    halo: np.ndarray


def _split(scan: Scan, branches: np.ndarray, settings: CalciumSettings) -> Iterator[_Job]:
    """Group the branch voxels by tile. Tiles are aligned to the start of the whole CT."""
    width, halo = _tile_size(scan.spacing, settings.graph.cell_stride, settings.sampling)
    voxels = np.argwhere(branches >= 0)
    if not len(voxels):
        return
    tiles = (voxels + scan.start) // width
    columns = np.column_stack((tiles, branches[tuple(voxels.T)]))
    order = np.lexsort(columns.T[::-1])
    changes = np.any(np.diff(columns[order], axis=0), axis=1)
    for rows in np.split(order, np.flatnonzero(changes) + 1):
        *tile, branch = columns[rows[0]]
        lower = np.array(tile) * width - scan.start
        yield _Job(int(branch), voxels[rows], lower, lower + width, halo)


def _tile_size(
    spacing: np.ndarray, stride: int, sampling: SamplingSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Round the tile width and the halo around it up to whole cells."""
    sizes = (sampling.tile_mm, (sampling.context_mm - sampling.tile_mm) / 2)
    width, halo = (np.ceil(size / spacing / stride).astype(int) * stride for size in sizes)
    return width, halo


def _judge(
    job: _Job, scan: Scan, branches: np.ndarray, rays: Rays, settings: CalciumSettings
) -> Evidence:
    """Gather the evidence of one job at its own voxels."""
    # Distances must be the same in every crop, so voxels count from the uncropped context.
    corner = np.maximum(job.lower - job.halo, -scan.start)
    lower = np.maximum(corner, 0)
    context = tuple(
        slice(int(start), int(stop))
        for start, stop in zip(lower, job.upper + job.halo, strict=True)
    )
    claimed = branches[context] == job.branch
    box = padded(bounding_box(claimed), 1)
    mask = claimed[box]
    lower = lower + [axis.start for axis in box]
    region = Region(
        mask, scan.ct[context][box][mask], np.argwhere(mask) + lower - corner, scan.spacing
    )

    first, last = np.searchsorted(rays.branches, [job.branch, job.branch + 1])
    budget = settings.sampling.rays_per_tile
    chosen = select_rays(rays, np.arange(first, last), job.lower, job.upper, budget)
    samples = collect_samples(rays, chosen)
    evidence = gather_evidence(region, samples, region.rows_at(samples.voxels - lower), settings)
    return evidence.at(region.rows_at(job.voxels - lower))


def _grow(
    seed: np.ndarray,
    growth: np.ndarray,
    normal: np.ndarray,
    spacing: np.ndarray,
    minimum_bulk_voxels: int,
) -> np.ndarray:
    """Keep the seeds with the shape of calcium and add all growth connected to them."""
    calcium = np.zeros_like(seed)
    if not seed.any():
        return calcium
    box = padded(bounding_box(seed | growth), 1)
    seed, growth, normal = seed[box], growth[box], normal[box]
    accepted = body_support(seed, normal, spacing, minimum_bulk_voxels)
    bodies, count = ndimage.label(growth | accepted, NEIGHBORS)
    grown = np.zeros(count + 1, dtype=bool)
    grown[bodies[accepted]] = True
    calcium[box] = grown[bodies]
    return calcium
