"""Ray-sampling geometry shared by all segmentation producers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RayGeometryConfig:
    """Physical ray geometry in millimetres; origins use maximum arclength spacing."""

    num_rays: int
    rays_oversample_factor: float
    min_tangent_weight: float
    sample_spacing_mm: float
    step_size_mm: float
    max_travel_mm: float
