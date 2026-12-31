"""Plan ray origins on owned centerlines and expand them into bounded lattice chunks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike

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
    """Return admitted origins with the number of candidate, accepted and boundary origins."""

    origins: tuple[PlannedOrigin, ...]
    counts: dict[str, int]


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


def plan_origins(
    volume: np.ndarray,
    foreground: np.ndarray,
    owners: np.ndarray,
    paths: Sequence[np.ndarray],
    spacing_zyx: ArrayLike,
    *,
    sample_spacing_mm: float,
) -> OriginPlan:
    """Select the path samples that lie in foreground owned by their own branch.

    ``owners`` holds zero-based indices into ``paths``, and -1 outside ``foreground``. A
    path no longer than ``sample_spacing_mm`` whose samples are all rejected contributes
    its most central owned vertex.
    """
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    origins, candidates = [], 0
    for branch, points in enumerate(paths):
        path = np.asarray(points, dtype=np.float64)
        samples = sample_polylines([path], volume, sample_spacing_mm, spacing)
        positions = np.array([sample["position_zyx"] for sample in samples]).reshape(-1, 3)
        owned = _owned(positions, owners, branch)
        length = np.linalg.norm(np.diff(path, axis=0) * spacing, axis=1).sum()
        if length <= sample_spacing_mm and not owned.any():
            vertices = np.flatnonzero(_owned(path, owners, branch))
            if len(vertices):
                samples.append(_central_vertex(path, vertices, volume, spacing, branch))
                owned = np.append(owned, True)
        origins += [
            PlannedOrigin(
                samples[index]["position_zyx"],
                samples[index]["tangent"],
                samples[index]["initial_hu"],
                branch,
                candidates + int(index),
            )
            for index in np.flatnonzero(owned)
        ]
        candidates += len(samples)
    counts = {
        "candidate_origins": candidates,
        "accepted_origins": len(origins),
        "retained_owned_boundary_origins": _boundary_count(origins, foreground),
    }
    return OriginPlan(tuple(origins), counts)


def iter_origin_chunks(
    origins: Iterable[PlannedOrigin],
    spacing_zyx: ArrayLike,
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


def _voxels(positions: np.ndarray) -> np.ndarray:
    return round_fixed_to_voxel(quantize_to_fixed(positions))


def _owned(positions: np.ndarray, owners: np.ndarray, branch: int) -> np.ndarray:
    """Select the positions whose voxel belongs to the branch."""
    voxels = _voxels(positions)
    owned = inside_volume(voxels, owners.shape)
    owned[owned] = owners[tuple(voxels[owned].T)] == branch
    return owned


def _boundary_count(origins: Sequence[PlannedOrigin], foreground: np.ndarray) -> int:
    """Count the origins whose voxel has a face neighbor outside the foreground."""
    if not origins:
        return 0
    voxels = _voxels(np.array([origin.position_zyx for origin in origins]))
    neighbors = voxels[:, None] + _FACE_STEPS
    surrounded = inside_volume(neighbors, foreground.shape)
    surrounded[surrounded] = foreground[tuple(neighbors[surrounded].T)]
    return int(np.count_nonzero(~surrounded.all(axis=1)))


def _central_vertex(
    path: np.ndarray,
    vertices: np.ndarray,
    volume: np.ndarray,
    spacing: np.ndarray,
    branch: int,
) -> PolylineSample:
    """Sample the path at the given vertex nearest to its middle."""
    index = vertices[np.argmin(np.abs(vertices - (len(path) - 1) / 2))]
    tangent = (path[min(index + 1, len(path) - 1)] - path[max(index - 1, 0)]) * spacing
    norm = np.linalg.norm(tangent)
    if norm <= 1e-12:
        raise ValueError("Owned fallback path vertex has no valid tangent")
    return PolylineSample(
        position_zyx=path[index],
        edge_index=branch,
        tangent=tangent / norm,
        initial_hu=float(sample_origin_hu(volume, path[index : index + 1])[0]),
    )
