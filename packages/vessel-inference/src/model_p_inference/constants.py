"""ModelP tensor names, runtime chunking and kernel compile constants."""

from __future__ import annotations

from typing import Final

from ray_patch_inference.constants import PATCH_SIZE
from vessel_rays.geometry import FIXED_POINT_SCALE

# Rays per session run. A runtime constant: ray encoding is per ray and chunked
# deposits merge exactly up to the order of float32 sums, so models do not bind it.
RAY_CHUNK_SIZE: Final[int] = 4096
VOXELS: Final[int] = PATCH_SIZE**3

# context.onnx: ct_context [1, 1, D, H, W] -> one feature grid per encoder level.
CONTEXT_INPUT: Final[str] = "ct_context"
LEVELS: Final[tuple[str, ...]] = ("level0", "level1", "level2")
CONTEXT_ORIGIN: Final[str] = "context_origin_zyx"
# rays.onnx deposits one chunk: sum and max [VOXELS, hidden], count [VOXELS].
CHUNK_OUTPUTS: Final[tuple[str, ...]] = ("chunk_sum", "chunk_max", "chunk_count")
# decoder.onnx reads the merged deposits with the same layouts and ct_patch.
DECODER_INPUTS: Final[tuple[str, ...]] = ("feature_sum", "feature_max", "feature_count")

# WebGPU's default maxComputeWorkgroupsPerDimension; kernels dispatch in one dimension.
MAX_WORKGROUPS: Final[int] = 65535
SHADER_CONSTANTS: Final[dict[str, int]] = {
    "FIXED_POINT_SCALE": FIXED_POINT_SCALE,
    "WORKGROUP_SIZE": 64,
}
