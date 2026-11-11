"""ModelO inference on Dawn, CUDA or the CPU from CT and ordered ZYX polylines."""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from ray_patch_inference.driver import predict_image, timed
from ray_patch_inference.inputs import PackedRayCase
from ray_patch_inference.patch_execution import (
    CpuExecution,
    CudaExecution,
    Execution,
    PatchBackend,
)
from ray_patch_inference.schemas import RayPatchParameters

logger = logging.getLogger(__name__)

MODEL_FILE = "modelo.onnx"


@timed
def predict_model_o(
    input_path: Path,
    model_directory: Path,
    output_path: Path,
    parameters: RayPatchParameters,
    execution: Execution,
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
    execution: Execution,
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
        "steps": ["ray_inputs", "model_o", "logit_threshold", "binary_union"],
    }


def _open_backend(
    execution: Execution, model_path: Path, volume: NDArray[np.float32]
) -> AbstractContextManager[PatchBackend[PackedRayCase]]:
    if isinstance(execution, CudaExecution):
        from .cuda_runtime import open_cuda

        return open_cuda(model_path, volume)
    if isinstance(execution, CpuExecution):
        from .cpu_runtime import open_cpu

        return open_cpu(model_path, volume)
    from .dawn_runtime import open_dawn

    return open_dawn(execution.assets, model_path, volume)
