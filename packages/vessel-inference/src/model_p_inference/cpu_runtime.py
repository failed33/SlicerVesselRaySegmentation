"""ModelP on ONNX Runtime's CPU provider, fed by the kernels' NumPy specifications.

The device pipeline's structure: ``prepare`` crops and encodes the touched tiles one
at a time into the atlas, so encoding memory is bounded by one tile. Each patch then
runs fixed-size ray chunks through the patch-input and atlas-sampling
specifications and the rays session, merges their deposits and decodes them with
``ct_patch``. The three sessions open before any work, so a bundle the CPU provider
cannot run fails first.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from ray_patch_inference.constants import PATCH_SIZE
from ray_patch_inference.cpu import BACKEND, PROVIDER, HostLogits, open_cpu_session, run_dense
from ray_patch_inference.graph_contract import LOGITS
from ray_patch_inference.inputs import PackedRayCase, reference_patch_inputs, unpack_ray_geometry
from ray_patch_inference.patch_execution import PatchBackend, RayRequest
from ray_patch_inference.stitching import mask_from_logits

from .accumulation import Deposits, merge_partials
from .atlas import build_atlas, sample_atlas
from .bundle import ModelPBundle
from .constants import CHUNK_OUTPUTS, CONTEXT_FEATURES, CONTEXT_INPUT, DECODER_INPUTS
from .context import crop_context
from .manifest import GRAPHS
from .request import plan_request
from .tiles import TileLayout


@dataclass(frozen=True, eq=False)
class CpuModelPPipeline:
    """Run a prepared request's patches over ``volume`` and the encoded ``atlas``."""

    bundle: ModelPBundle
    rays: ort.InferenceSession
    decoder: ort.InferenceSession
    volume: np.ndarray
    layout: TileLayout
    atlas: tuple[np.ndarray, ...]

    def submit(self, case: PackedRayCase) -> HostLogits:
        """Run one patch whose ray count is a positive multiple of the chunk."""
        lattice, origin_hu = unpack_ray_geometry(case.geometry)
        chunk = self.bundle.ray_chunk
        deposits, ct_patch = None, None
        for start in range(0, case.n_rays, chunk):
            rays = slice(start, start + chunk)
            inputs = reference_patch_inputs(
                self.volume, lattice[rays], origin_hu[rays], case.center, case.h0
            )
            ct_patch = inputs.pop("ct_patch")
            inputs[CONTEXT_FEATURES] = sample_atlas(
                self.atlas, self.layout, lattice[rays], inputs["ray_mask"]
            )
            outputs = run_dense(self.rays, CHUNK_OUTPUTS, inputs)
            deposits = merge_partials(deposits, Deposits(*outputs))
        assert deposits is not None and ct_patch is not None  # Patches hold whole chunks.
        merged = (deposits.total, deposits.maximum, deposits.count)
        feeds = dict(zip(DECODER_INPUTS, merged, strict=True)) | {"ct_patch": ct_patch}
        (logits,) = run_dense(self.decoder, [LOGITS], feeds)
        return HostLogits(logits.reshape((PATCH_SIZE,) * 3))

    def collect(self, pending: HostLogits) -> np.ndarray:
        return mask_from_logits(pending.values)

    def close(self) -> None:
        """The request owns the sessions and atlas."""


class CpuModelPRequest:
    """Own one request's CPU sessions and, once prepared, its atlas over ``volume``."""

    def __init__(self, bundle: ModelPBundle, volume: np.ndarray) -> None:
        self._bundle, self._volume = bundle, volume
        graphs = (bundle.context, bundle.rays, bundle.decoder)
        self._context, self._rays, self._decoder = (
            open_cpu_session(graph, f"ModelP {name}")
            for name, graph in zip(GRAPHS, graphs, strict=True)
        )
        self._atlas: tuple[TileLayout, tuple[np.ndarray, ...]] | None = None

    def prepare(self, request: RayRequest) -> dict[str, object]:
        """Encode the tiles the request's rays touch; report tile and chunk counts."""
        layout, facts = plan_request(self._bundle, request, self._volume.shape)
        encoded = (
            run_dense(
                self._context,
                None,
                {
                    CONTEXT_INPUT: crop_context(
                        self._volume, layout.input_lower(slot), layout.input_shape
                    )[None, None]
                },
            )
            for slot in range(layout.slots)
        )
        self._atlas = layout, build_atlas(layout, encoded)
        return facts

    def open_pipeline(self, _first: PackedRayCase) -> CpuModelPPipeline:
        """Open the pipeline for every patch; ``prepare`` encoded the atlas."""
        if self._atlas is None:
            raise RuntimeError("ModelP encodes the request context before opening its pipeline")
        return CpuModelPPipeline(
            self._bundle, self._rays, self._decoder, self._volume, *self._atlas
        )


def open_cpu(
    bundle: ModelPBundle, volume: np.ndarray
) -> AbstractContextManager[PatchBackend[PackedRayCase]]:
    """Open the bundle's sessions on the CPU for one request on ``volume``."""
    request = CpuModelPRequest(bundle, volume)
    return nullcontext(PatchBackend(BACKEND, PROVIDER, request.open_pipeline, request.prepare))
