"""ModelP's per-patch device pipeline over the request's resident CT and atlas.

A patch uploads its packed geometry once. Each ray chunk then runs the ray kernel
at ``rayStart``, the context sampling kernel, the rays session and the merge kernel,
whose first chunk assigns. The decoder session reads the merged deposits and
``ct_patch``; one staged readback per patch returns its logits. Every step queues in
order on the device, so reusing buffers across chunks and patches needs no waits.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.graph_contract import LOGITS
from ray_patch_inference.patch_execution import SupportsClose
from ray_patch_inference.stitching import mask_from_logits

from .constants import CHUNK_OUTPUTS, VOXELS
from .graphs import bound_tensors, graph_specs
from .kernels import ContextSampleKernel, MergeKernel, RayChunkKernel
from .sessions import SessionBinder, allocate

if TYPE_CHECKING:
    from ray_patch_inference.inputs import PackedRayCase
    from vessel_rays.gpu_sampling import GpuDevice

    from .bundle import ModelPBundle
    from .encoding import ContextAtlas


@dataclass(frozen=True)
class PendingPatch[Staged: SupportsClose]:
    """Staged logits and the host arrays the device may read until it synchronizes."""

    logits: Staged
    uploads: tuple[np.ndarray, ...]

    def close(self) -> None:
        self.logits.close()


class ModelPPipeline[Buffer, Staged: SupportsClose]:
    """Own one request's chunk tensors, kernels and rays and decoder sessions.

    Patches hold at most ``geometry_rows`` rays, a multiple of the bundle's ray chunk.
    """

    def __init__(
        self,
        device: GpuDevice[Buffer],
        sessions: SessionBinder[Buffer, Staged],
        bundle: ModelPBundle,
        volume: Buffer,
        volume_shape: Sequence[int],
        atlas: ContextAtlas[Buffer],
        geometry_rows: int,
    ) -> None:
        self._device, self._sessions = device, sessions
        self._chunk = bundle.ray_chunk
        manifest = bundle.manifest
        specs = graph_specs(manifest.spatial_projection_channels, manifest.deepsets_hidden)
        rays, decoder = specs["rays.onnx"], specs["decoder.onnx"]
        shapes = bound_tensors(rays, self._chunk) | bound_tensors(decoder, self._chunk)
        with ExitStack() as resources:
            tensors = {
                name: allocate(device, resources, shape, dtype)
                for name, (shape, dtype) in shapes.items()
            }
            self._geometry = allocate(device, resources, (geometry_rows, 7), np.uint32)
            buffers = {name: tensor.buffer for name, tensor in tensors.items()} | {
                "volume_zyx": volume,
                "ray_geometry": self._geometry.buffer,
                **atlas.buffers,
            }
            self._inputs = RayChunkKernel(device, buffers, volume_shape, self._chunk)
            resources.callback(self._inputs.close)
            self._sample = ContextSampleKernel(device, buffers, atlas.layout, self._chunk)
            resources.callback(self._sample.close)
            self._merge = MergeKernel(device, buffers, VOXELS, manifest.deepsets_hidden)
            resources.callback(self._merge.close)
            self._rays = sessions.bind(
                bundle.rays,
                {tensor.name: tensors[tensor.name] for tensor in rays.inputs},
                {name: tensors[name] for name in CHUNK_OUTPUTS},
            )
            resources.callback(self._rays.close)
            self._decoder = sessions.bind(
                bundle.decoder,
                {tensor.name: tensors[tensor.name] for tensor in decoder.inputs},
                {LOGITS: tensors[LOGITS]},
            )
            resources.callback(self._decoder.close)
            self._logits = tensors[LOGITS]
            self._resources = resources.pop_all()

    def submit(self, case: PackedRayCase) -> PendingPatch[Staged]:
        """Queue one patch whose ray count is a positive multiple of the chunk."""
        geometry = np.zeros(self._geometry.shape, np.uint32)
        geometry[: case.n_rays] = case.geometry
        self._device.upload(self._geometry.buffer, geometry)
        uploads = [geometry]
        for start in range(0, case.n_rays, self._chunk):
            uploads.append(self._inputs.dispatch(case.center, case.h0, start))
            uploads.append(self._sample.dispatch(start))
            self._rays.submit()
            uploads.append(self._merge.dispatch(first_chunk=start == 0))
        self._decoder.submit()
        return PendingPatch(self._sessions.stage(self._logits), tuple(uploads))

    def collect(self, pending: PendingPatch[Staged]) -> NDArray[np.bool_]:
        logits = self._sessions.read(pending.logits).reshape((PATCH_SIZE,) * 3)
        return mask_from_logits(logits)

    def close(self) -> None:
        self._resources.close()
