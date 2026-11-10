"""Tensor names and output shape of the seven-input ModelO graph."""

from __future__ import annotations

from typing import Final

from ray_patch_inference.constants import PATCH_SIZE

# Seven ONNX inputs, in export order: ray_features (n_rays, L, 2) float32,
# ray_mask (n_rays, L) bool, origin_zyx_norm and direction_zyx_norm (n_rays, 3)
# float32, voxel_indices (n_rays, L) int64 with -1 for samples that do not scatter,
# ray_hu (n_rays, L) float32 and ct_patch (1, P, P, P) float32.
INPUT_NAMES: Final[tuple[str, ...]] = (
    "ray_features",
    "ray_mask",
    "origin_zyx_norm",
    "direction_zyx_norm",
    "voxel_indices",
    "ray_hu",
    "ct_patch",
)
OUTPUT_NAME: Final[str] = "mask_logits"  # float32
OUTPUT_SHAPE: Final = (1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
