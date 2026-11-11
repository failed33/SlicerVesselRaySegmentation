"""Output name and shape of the ModelO graph; ``output_specs`` declares its inputs."""

from __future__ import annotations

from typing import Final

from ray_patch_inference.constants import PATCH_SIZE

OUTPUT_NAME: Final[str] = "mask_logits"  # float32
OUTPUT_SHAPE: Final = (1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
