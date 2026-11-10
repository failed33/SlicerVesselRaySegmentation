"""Shared CT and ordered-polyline preparation for ModelO ray inputs.

This builds compact case metadata without casting profiles or creating a GPU
device. Polyline order defines the indices used for same-line patch gathering.
Only the training admission rules that need no ground truth apply: origins
outside the volume and rays shorter than ``MIN_RAY_SAMPLES`` are dropped, and
an origin left without rays leaves the planner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from vessel_rays.directions import generate_fibonacci_sphere, weight_directions_by_tangent
from vessel_rays.geometry import FIXED_POINT_SCALE, MIN_RAY_SAMPLES
from vessel_rays.lattice import (
    fixed_to_float,
    inside_volume,
    quantize_to_fixed,
    ray_lattice,
    round_fixed_to_voxel,
)
from vessel_rays.polylines import sample_polylines
from vessel_rays.sampling import physical_lengths

from .geometry import RayGeometryConfig

Polylines = Sequence[np.ndarray | Sequence[Sequence[float]]]


class PolylineOutsideVolume(ValueError):
    """A polyline vertex rounds to a voxel outside the submitted CT."""


@dataclass(frozen=True)
class RayContext:
    """Fixed-point ray lattice and sampled polyline metadata for one CT grid."""

    ray_origin_hu: np.ndarray
    ray_lattice_fp: np.ndarray
    sample_positions: np.ndarray
    sample_edges: np.ndarray
    sample_hu: np.ndarray
    sample_ray_indices: list[np.ndarray]

    @property
    def n_rays(self) -> int:
        return int(self.ray_origin_hu.shape[0])


def require_polylines_inside(polylines_zyx: Polylines, shape: tuple[int, ...]) -> None:
    """Reject vertices whose Q16 half-to-even voxel lies outside ``shape``."""
    for index, path in enumerate(polylines_zyx):
        try:
            fixed = quantize_to_fixed(np.asarray(path, dtype=np.float64))
        except OverflowError:  # Beyond the Q16 range is beyond every CT grid.
            inside = False
        else:
            inside = bool(inside_volume(round_fixed_to_voxel(fixed), shape).all())
        if not inside:
            raise PolylineOutsideVolume(
                f"Polyline {index} has vertices outside the CT voxel grid {list(shape)}"
            )


def prepare_ray_context(
    polylines_zyx: Polylines,
    volume: np.ndarray,
    geometry: RayGeometryConfig,
    spacing_zyx: tuple[float, float, float],
) -> RayContext:
    """Sample polylines and select their tangent-weighted Q16 ray lattice.

    Coordinates are continuous voxel positions in the supplied CT's ZYX grid;
    spacing supplies physical distances for sampling and ray steps.
    """
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    samples = sample_polylines(polylines_zyx, volume, geometry.sample_spacing_mm, spacing_zyx)
    base_dirs = generate_fibonacci_sphere(int(geometry.num_rays * geometry.rays_oversample_factor))
    lattices: list[np.ndarray] = []
    origin_hu: list[np.float32] = []
    edges: list[int] = []
    for sample in samples:
        directions = weight_directions_by_tangent(
            base_dirs, sample["tangent"], geometry.num_rays, geometry.min_tangent_weight
        )
        lattice = ray_lattice(sample["position_zyx"], directions, geometry.step_size_mm, spacing)
        if not inside_volume(round_fixed_to_voxel(lattice[0, :3]), volume.shape):
            continue
        lengths = physical_lengths(lattice, volume.shape, MIN_RAY_SAMPLES, FIXED_POINT_SCALE)
        lattice = lattice[lengths >= MIN_RAY_SAMPLES]
        if len(lattice):
            lattices.append(lattice)
            origin_hu.append(np.float32(sample["initial_hu"]))
            edges.append(sample["edge_index"])

    counts = np.array([len(lattice) for lattice in lattices], dtype=np.int64)
    starts = np.cumsum(counts) - counts
    ray_lattice_fp = np.concatenate(lattices) if lattices else np.empty((0, 6), np.int32)
    return RayContext(
        ray_origin_hu=np.repeat(np.asarray(origin_hu, dtype=np.float32), counts),
        ray_lattice_fp=ray_lattice_fp,
        sample_positions=fixed_to_float(ray_lattice_fp[starts, :3]).reshape(-1, 3),
        sample_edges=np.asarray(edges, dtype=np.int32),
        sample_hu=np.asarray(origin_hu, dtype=np.float64),
        sample_ray_indices=[
            np.arange(start, start + count, dtype=np.int64)
            for start, count in zip(starts, counts, strict=True)
        ],
    )
