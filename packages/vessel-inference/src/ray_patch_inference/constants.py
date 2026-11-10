"""Constants of the v6 ray-patch input contract.

The architecture fixes the patch size. The ray geometry equals the v6
training-data generation recipes; dataset generation imports these values, so
training and serving share one definition.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from vessel_rays.geometry import FIXED_POINT_SCALE, MIN_TANGENT_WEIGHT

from .geometry import RayGeometryConfig

PATCH_SIZE: Final[int] = 48
# v6 training plans patches with these values; serving keeps the margins and
# offers the overlap as its request default.
PATCH_OVERLAP: Final[float] = 0.5
CONTEXT_MARGIN_VOXELS: Final[int] = 12
GATHER_MARGIN_VOXELS: Final[int] = 1

STEP_SIZE_MM: Final[float] = 0.25
MAX_TRAVEL_MM: Final[float] = 30.0
RAY_LENGTH: Final[int] = round(MAX_TRAVEL_MM / STEP_SIZE_MM)  # 120 samples
FEATURE_CHANNELS: Final[tuple[str, ...]] = ("hu_normalized", "position")
FEATURE_COUNT: Final[int] = len(FEATURE_CHANNELS)
# Each ray owns whole packed mask words of four bool bytes.
if RAY_LENGTH % 4:
    raise ValueError("Packed mask words must belong to one ray: RAY_LENGTH % 4 != 0")
SHADER_CONSTANTS: Final[dict[str, int]] = {
    "PATCH_SIZE": PATCH_SIZE,
    "RAY_LENGTH": RAY_LENGTH,
    "FEATURE_COUNT": FEATURE_COUNT,
    "FIXED_POINT_SCALE": FIXED_POINT_SCALE,
    "WORKGROUP_SIZE": 64,
}
SAMPLE_SPACING_MM: Final[float] = 1.0
NUM_RAYS: Final[int] = 1024

# Directions are the tangent-weighted top NUM_RAYS of int(NUM_RAYS * 1.5) Fibonacci points.
RAYS_OVERSAMPLE_FACTOR: Final[float] = 1.5

# Binary output uses the mathematical sigmoid(logit) > 0.5 boundary directly.
LOGIT_THRESHOLD: Final[float] = 0.0

# The training-locked ray geometry of v6 inference.
V6_RAY_GEOMETRY: Final = RayGeometryConfig(
    num_rays=NUM_RAYS,
    rays_oversample_factor=float(RAYS_OVERSAMPLE_FACTOR),
    min_tangent_weight=float(MIN_TANGENT_WEIGHT),
    sample_spacing_mm=float(SAMPLE_SPACING_MM),
    step_size_mm=float(STEP_SIZE_MM),
    max_travel_mm=float(MAX_TRAVEL_MM),
)

# ONNX Runtime WebGPU provider options of every ray-patch session on Dawn.
DAWN_PROVIDER_OPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "preferredLayout": "NCHW",
        "enableInt64": "1",
        # Ray intermediates exceed the bucket cache's 160 MiB limit.
        "storageBufferCacheMode": "simple",
    }
)
