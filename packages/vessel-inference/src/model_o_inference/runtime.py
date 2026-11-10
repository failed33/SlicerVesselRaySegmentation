"""Native shared-device ModelO inference from CT and ordered ZYX polylines."""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from ray_patch_inference.driver import predict_image, timed
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import PatchBackend
from ray_patch_inference.progress import ProgressObserver
from ray_patch_inference.schemas import RayPatchParameters

logger = logging.getLogger(__name__)

MODEL_FILE = "modelo.onnx"


@dataclass(frozen=True)
class ModelOExecution:
    """Caller-owned device policy and optional progress observer."""

    backend: Literal["dawn", "cuda"]
    assets: Path | None = None
    queue_depth: Literal[1, 2, 4] = 1
    observer: ProgressObserver | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("dawn", "cuda"):
            raise ValueError(f"Unknown ModelO backend: {self.backend}")
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("ModelO Dawn backend requires native assets")
        if self.queue_depth not in (1, 2, 4):
            raise ValueError("ModelO queue depth must be 1, 2 or 4")


@timed
def predict_model_o(
    input_path: Path,
    model_directory: Path,
    output_path: Path,
    parameters: RayPatchParameters,
    execution: ModelOExecution,
) -> dict[str, object]:
    """Read a CT, run image inference and write its mask on the original grid."""
    logger.info("ModelO reading submitted CT")
    image = sitk.ReadImage(str(input_path))
    mask, metadata = predict_model_o_image(image, model_directory, parameters, execution)
    sitk.WriteImage(mask, str(output_path), useCompression=True)
    logger.info("ModelO finished %s patches", metadata["patches"])
    return metadata


@timed
def predict_model_o_image(
    image: sitk.Image,
    model_directory: Path,
    parameters: RayPatchParameters,
    execution: ModelOExecution,
) -> tuple[sitk.Image, dict[str, object]]:
    """Infer an in-memory CT without file I/O or input mutation.

    Polylines use continuous ZYX voxel coordinates on the supplied image grid;
    vertices outside it raise ``PolylineOutsideVolume``.
    The returned binary image retains its spacing, origin and direction. Device
    resources are invocation-local and released before returning or raising.
    """
    open_backend = partial(_open_backend, execution, model_directory / MODEL_FILE)
    mask, metadata = predict_image(
        image, parameters, open_backend, execution.queue_depth, execution.observer
    )
    return mask, {
        "worker": "model_o",
        "model_file": MODEL_FILE,
        **metadata,
        "steps": ["gpu_ray_inputs", "gpu_model_o", "logit_threshold", "binary_union"],
    }


def _open_backend(
    execution: ModelOExecution, model_path: Path, volume: NDArray[np.float32]
) -> AbstractContextManager[PatchBackend[PackedRayCase]]:
    if execution.backend == "cuda":
        from .cuda_runtime import open_cuda

        return open_cuda(model_path, volume)
    from .dawn_runtime import open_dawn

    assert execution.assets is not None  # Enforced by ModelOExecution.
    return open_dawn(execution.assets, model_path, volume)
