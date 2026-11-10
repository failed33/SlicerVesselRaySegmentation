"""Execute the same Slang sampler on CUDA, binding ORT-owned device tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .constants import PATCH_SIZE
from .inputs import PackedRayCase, RayCase
from .shader_contract import config_dtype, config_record, output_specs
from .shaders import patch_shader

if TYPE_CHECKING:
    import onnxruntime as ort
    from cuda_ort.host import CudaHost


class CudaPatchInputs:
    """Own the sampler kernel and tensors, borrowing the host's stream and CT."""

    def __init__(self, host: CudaHost, case: RayCase | PackedRayCase, volume: ort.OrtValue) -> None:
        self.host = host
        self.gpu_inputs = {
            spec.name: host.empty(spec.shape, spec.dtype) for spec in output_specs(case.n_rays)
        }
        self._storage = dict(
            self.gpu_inputs,
            config=host.empty((config_dtype().itemsize,), np.dtype(np.uint8)),
            volume_zyx=volume,
            ray_geometry=host.empty((case.n_rays, 7), np.dtype(np.uint32)),
        )
        # Each pipeline's kernel loads its own module and Slang parameter block.
        self._kernel = host.kernel(patch_shader("cuda"), self._storage)

    def generate(self, case: PackedRayCase) -> np.ndarray:
        depth, height, width = case.volume.shape
        z, y, x = case.center - PATCH_SIZE // 2
        config = config_record(
            (depth, height, width), case.n_rays, case.h0, (int(z), int(y), int(x))
        )
        self.host.upload(self._storage["config"], config)
        self.host.upload(self._storage["ray_geometry"], case.geometry)
        self._kernel.dispatch(case.n_rays + PATCH_SIZE**3)
        return config

    def close(self) -> None:
        self._kernel.close()
