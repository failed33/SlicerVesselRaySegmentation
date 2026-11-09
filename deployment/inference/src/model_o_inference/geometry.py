"""Ray-sampling geometry shared by all segmentation producers."""

from __future__ import annotations

from dataclasses import dataclass

from vessel_rays.geometry import OriginSamplingPolicy


@dataclass(frozen=True)
class RayGeometryConfig:
    """Geometry and origin placement for ray sampling.

    Distances and spacing use millimetres. The origin policy controls placement
    along the supplied polylines; callers select values matching their model's
    training and export contract.
    """

    num_rays: int
    rays_oversample_factor: float
    min_tangent_weight: float
    sample_spacing_mm: float
    step_size_mm: float
    max_travel_mm: float
    origin_sampling_policy: OriginSamplingPolicy = "legacy_serving"
