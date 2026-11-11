"""ModelP tensor names, runtime chunking and tiling, and kernel compile constants."""

from __future__ import annotations

from typing import Final

from ray_patch_inference.constants import PATCH_SIZE, RAY_LENGTH
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.shaders import WORKGROUP_SIZE

# The documented default of ``ModelPExecution.ray_chunk_size``, rays per session run.
# Runtime policy: ray encoding is per ray and chunked deposits merge exactly up to the
# order of float32 sums, so models do not bind it.
RAY_CHUNK_SIZE: Final[int] = 4096
# The documented default of ``ModelPExecution.tile_core``, the context tile core width
# in voxels. Runtime policy: every multiple of the encoder's cumulative stride
# reproduces the training features. Unmeasured; tune on large-memory hardware.
TILE_CORE: Final[int] = 64
VOXELS: Final[int] = PATCH_SIZE**3

# context.onnx: one tile's ct_context [1, 1, *tile input] -> one grid per encoder level.
CONTEXT_INPUT: Final[str] = "ct_context"
LEVELS: Final[tuple[str, ...]] = ("level0", "level1", "level2")
# The resident atlas: each level's kept tile cores and the region's tile slots.
ATLAS: Final[tuple[str, ...]] = ("atlas0", "atlas1", "atlas2")
TILE_SLOTS: Final[str] = "tile_slots"
# rays.onnx reads the sampled context [n_rays, levels * projection, RAY_LENGTH].
CONTEXT_FEATURES: Final[str] = "context_features"
# rays.onnx deposits one chunk: sum and max [VOXELS, hidden], count [VOXELS].
CHUNK_OUTPUTS: Final[tuple[str, ...]] = ("chunk_sum", "chunk_max", "chunk_count")
# decoder.onnx reads the merged deposits with the same layouts and ct_patch.
DECODER_INPUTS: Final[tuple[str, ...]] = ("feature_sum", "feature_max", "feature_count")

# WebGPU's default maxComputeWorkgroupsPerDimension; kernels dispatch in one dimension.
MAX_WORKGROUPS: Final[int] = 65535
SHADER_CONSTANTS: Final[dict[str, int]] = {
    "FIXED_POINT_SCALE": FIXED_POINT_SCALE,
    "RAY_LENGTH": RAY_LENGTH,
    "WORKGROUP_SIZE": WORKGROUP_SIZE,
}
