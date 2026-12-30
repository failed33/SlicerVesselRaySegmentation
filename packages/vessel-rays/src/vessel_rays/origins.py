"""Plan ray origins on owned centerlines and expand them into bounded lattice chunks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, fields

import numpy as np

from .directions import generate_fibonacci_sphere, weight_directions_by_tangent
from .geometry import RAYS_OVERSAMPLE_FACTOR
from .lattice import inside_volume, quantize_to_fixed, ray_lattice, round_fixed_to_voxel
from .polylines import PolylineSample, sample_polylines
from .sampling import DEFAULT_MAX_RAYS, sample_origin_hu

_FACE_STEPS = np.concatenate([np.eye(3, dtype=int), -np.eye(3, dtype=int)])


@dataclass(frozen=True, slots=True)
class PlannedOrigin:
    """Describe an admitted ZYX ray origin, physical tangent and branch identity."""

    position_zyx: np.ndarray
    tangent: np.ndarray
    origin_hu: float
    branch_id: int
    sample_id: int


@dataclass(frozen=True, slots=True)
class OriginPlan:
    """Return admitted origins with admission and per-branch counts."""

    origins: tuple[PlannedOrigin, ...]
    counts: dict[str, int]
    branches: dict[str, dict[str, int]]


@dataclass(frozen=True)
class OriginRays:
    """Carry a bounded origin chunk expanded into fixed-point physical ray lattices."""

    lattice: np.ndarray
    origin_hu: np.ndarray
    sample_ids: np.ndarray
    branch_ids: np.ndarray

    def slice(self, start: int, stop: int) -> OriginRays:
        return OriginRays(
            self.lattice[start:stop],
            self.origin_hu[start:stop],
            self.sample_ids[start:stop],
            self.branch_ids[start:stop],
        )


@dataclass(frozen=True, slots=True)
class _Grid:
    """Borrow the aligned arrays that decide which branch owns an origin."""

    volume: np.ndarray
    foreground: np.ndarray
    owners: np.ndarray
    spacing_zyx: tuple[float, float, float]

    def admission(self, voxel: np.ndarray, branch: int) -> str:
        if not inside_volume(voxel, self.volume.shape):
            return "outside_volume"
        index = tuple(voxel)
        if not self.foreground[index]:
            return "background"
        owner = int(self.owners[index])
        if owner < 0:
            return "unassigned_branch"
        return "own_branch" if owner == branch else "other_branch"

    def owns(self, position: np.ndarray, branch: int) -> bool:
        return self.admission(_voxel(position), branch) == "own_branch"

    def on_boundary(self, voxel: np.ndarray) -> bool:
        neighbors = voxel + _FACE_STEPS
        inside = inside_volume(neighbors, self.volume.shape)
        return bool(not inside.all() or not self.foreground[tuple(neighbors[inside].T)].all())


def plan_origins(
    volume: np.ndarray,
    foreground: np.ndarray,
    owners: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: tuple[float, float, float],
    *,
    sample_spacing_mm: float,
    short_branch_fallback: bool = True,
) -> OriginPlan:
    """Select the path samples that lie in foreground owned by their own branch.

    ``owners`` holds zero-based indices into ``paths``. With ``short_branch_fallback``, a
    path no longer than ``sample_spacing_mm`` whose samples are all rejected contributes
    its most central owned vertex. Inputs are borrowed and stay unchanged.
    """
    grid = _Grid(volume, foreground, owners, spacing_zyx)
    origins, branches = [], {}
    counts = dict.fromkeys(
        (
            "candidate_origins",
            "accepted_origins",
            "skipped_origin_outside_volume",
            "skipped_origin_background",
            "skipped_origin_unassigned_branch",
            "skipped_origin_other_branch",
            "retained_owned_boundary_origins",
        ),
        0,
    )
    first_id = 0
    for branch, points in enumerate(paths):
        path = np.asarray(points, dtype=np.float64)
        samples = sample_polylines([path], volume, sample_spacing_mm, spacing_zyx)
        length = np.linalg.norm(np.diff(path, axis=0) * spacing_zyx, axis=1).sum()
        if short_branch_fallback and length <= sample_spacing_mm:
            fallback = _owned_fallback(grid, path, samples, branch)
            if fallback is not None:
                samples.append(fallback)
                counts["short_branch_fallback_origins"] = (
                    counts.get("short_branch_fallback_origins", 0) + 1
                )
        accepted = 0
        for sample_id, sample in enumerate(samples, start=first_id):
            voxel = _voxel(sample["position_zyx"])
            admission = grid.admission(voxel, branch)
            if admission != "own_branch":
                counts[f"skipped_origin_{admission}"] += 1
                continue
            accepted += 1
            counts["retained_owned_boundary_origins"] += grid.on_boundary(voxel)
            origins.append(
                PlannedOrigin(
                    sample["position_zyx"],
                    sample["tangent"],
                    sample["initial_hu"],
                    branch,
                    sample_id,
                )
            )
        branches[str(branch)] = {"candidate_origins": len(samples), "accepted_origins": accepted}
        counts["candidate_origins"] += len(samples)
        counts["accepted_origins"] += accepted
        first_id += len(samples)
    return OriginPlan(tuple(origins), counts, branches)


def iter_origin_chunks(
    origins: Iterable[PlannedOrigin],
    spacing_zyx: Sequence[float],
    *,
    num_rays: int,
    step_mm: float,
    chunk_rays: int = DEFAULT_MAX_RAYS,
) -> Iterator[OriginRays]:
    """Expand origins into chunks of at most ``chunk_rays`` rays, retaining order and IDs."""
    directions = generate_fibonacci_sphere(int(num_rays * RAYS_OVERSAMPLE_FACTOR))
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    parts, pending = [], 0
    for origin in origins:
        block = expand_origin(origin, directions, spacing, num_rays=num_rays, step_mm=step_mm)
        offset = 0
        while offset < len(block.lattice):
            count = min(chunk_rays - pending, len(block.lattice) - offset)
            parts.append(block.slice(offset, offset + count))
            pending, offset = pending + count, offset + count
            if pending == chunk_rays:
                yield join_origin_rays(parts)
                parts, pending = [], 0
    if parts:
        yield join_origin_rays(parts)


def expand_origin(
    origin: PlannedOrigin,
    directions: np.ndarray,
    spacing_zyx: np.ndarray,
    *,
    num_rays: int,
    step_mm: float,
) -> OriginRays:
    """Cast the ``num_rays`` directions most perpendicular to the origin's tangent."""
    selected = weight_directions_by_tangent(directions, origin.tangent, num_rays)
    lattice = ray_lattice(origin.position_zyx, selected, step_mm, spacing_zyx)
    count = len(lattice)
    return OriginRays(
        lattice,
        np.full(count, origin.origin_hu, dtype=np.float32),
        np.full(count, origin.sample_id, dtype=np.int32),
        np.full(count, origin.branch_id, dtype=np.int32),
    )


def join_origin_rays(parts: Sequence[OriginRays]) -> OriginRays:
    """Join origin chunks while retaining their lattice, origin and branch identities."""
    return OriginRays(
        *(
            np.concatenate([getattr(part, field.name) for part in parts])
            for field in fields(OriginRays)
        )
    )


def _voxel(position: np.ndarray) -> np.ndarray:
    return round_fixed_to_voxel(quantize_to_fixed(position))


def _owned_fallback(
    grid: _Grid, path: np.ndarray, samples: Sequence[PolylineSample], branch: int
) -> PolylineSample | None:
    """Take the owned vertex nearest the middle of a path without an owned sample."""
    if any(grid.owns(sample["position_zyx"], branch) for sample in samples):
        return None
    owned = [index for index, point in enumerate(path) if grid.owns(point, branch)]
    if not owned:
        return None
    index = min(owned, key=lambda value: (abs(value - (len(path) - 1) / 2), value))
    low, high = max(index - 1, 0), min(index + 1, len(path) - 1)
    tangent = (path[high] - path[low]) * grid.spacing_zyx
    norm = np.linalg.norm(tangent)
    if norm <= 1e-12:
        raise ValueError("Owned fallback path vertex has no valid tangent")
    return PolylineSample(
        position_zyx=path[index],
        edge_index=branch,
        tangent=tangent / norm,
        initial_hu=float(sample_origin_hu(grid.volume, path[index : index + 1])[0]),
    )
