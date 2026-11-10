"""Native shared-device ModelP inference from CT and ordered ZYX polylines."""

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

from .bundle import ModelPBundle, load_bundle
from .constants import RAY_CHUNK_SIZE, TILE_CORE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPExecution:
    """Caller-owned device policy, sizes and optional progress observer.

    ``ray_chunk_size`` rays run per rays-session call and ``tile_core`` voxels per axis
    form one context tile's core, a multiple of the bundle's grid alignment. Both are
    runtime choices that bound device memory, not model contracts.
    """

    backend: Literal["dawn", "cuda"]
    assets: Path | None = None
    queue_depth: Literal[1, 2, 4] = 1
    observer: ProgressObserver | None = None
    ray_chunk_size: int = RAY_CHUNK_SIZE
    tile_core: int = TILE_CORE

    def __post_init__(self) -> None:
        if self.backend not in ("dawn", "cuda"):
            raise ValueError(f"Unknown ModelP backend: {self.backend}")
        if self.backend == "dawn" and self.assets is None:
            raise ValueError("ModelP Dawn backend requires native assets")
        if self.queue_depth not in (1, 2, 4):
            raise ValueError("ModelP queue depth must be 1, 2 or 4")
        for name in ("ray_chunk_size", "tile_core"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"ModelP {name} must be a positive integer")


@timed
def predict_model_p(
    input_path: Path,
    model_directory: Path,
    output_path: Path,
    parameters: RayPatchParameters,
    execution: ModelPExecution,
) -> dict[str, object]:
    """Read a CT, run image inference and write its mask on the original grid."""
    logger.info("ModelP reading submitted CT")
    image = sitk.ReadImage(str(input_path))
    mask, metadata = predict_model_p_image(image, model_directory, parameters, execution)
    sitk.WriteImage(mask, str(output_path), useCompression=True)
    logger.info("ModelP finished %s patches", metadata["patches"])
    return metadata


@timed
def predict_model_p_image(
    image: sitk.Image,
    model_directory: Path,
    parameters: RayPatchParameters,
    execution: ModelPExecution,
) -> tuple[sitk.Image, dict[str, object]]:
    """Infer an in-memory CT without file I/O or input mutation.

    ``model_directory`` holds the bundle: ``manifest.json`` and its three graphs, which
    are validated and prepared before any device opens. Polylines use continuous ZYX
    voxel coordinates on the supplied image grid; vertices outside it raise
    ``PolylineOutsideVolume``. The returned binary image retains its spacing, origin
    and direction. Device resources are invocation-local and released before
    returning or raising.
    """
    bundle = load_bundle(
        model_directory, ray_chunk=execution.ray_chunk_size, tile_core=execution.tile_core
    )
    mask, metadata = predict_image(
        image,
        parameters,
        partial(_open_backend, execution, bundle),
        execution.queue_depth,
        execution.observer,
        ray_chunk=execution.ray_chunk_size,
    )
    return mask, {
        "worker": "model_p",
        "graphs": dict(bundle.manifest.graphs),
        **metadata,
        "steps": [
            "gpu_context_tiles",
            "gpu_ray_inputs",
            "gpu_context_sampling",
            "gpu_model_p_rays",
            "gpu_deposit_merge",
            "gpu_model_p_decoder",
            "logit_threshold",
            "binary_union",
        ],
    }


def _open_backend(
    execution: ModelPExecution, bundle: ModelPBundle, volume: NDArray[np.float32]
) -> AbstractContextManager[PatchBackend[PackedRayCase]]:
    if execution.backend == "cuda":
        from .cuda_runtime import open_cuda

        return open_cuda(bundle, volume)
    from .dawn_runtime import open_dawn

    assert execution.assets is not None  # Enforced by ModelPExecution.
    return open_dawn(execution.assets, bundle, volume)
