"""One ModelP request on a device: encode the context once, then run every patch.

``prepare`` is the shared driver's request hook and ``open_pipeline`` its pipeline
opener. The atlas stays resident until ``close``; the backend opener closes the
request before its device.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ray_patch_inference.patch_execution import RayRequest, SupportsClose

from .encoding import ContextAtlas
from .pipeline import ModelPPipeline
from .tiles import request_tiles

if TYPE_CHECKING:
    from ray_patch_inference.inputs import PackedRayCase
    from vessel_rays.gpu_sampling import GpuDevice

    from .bundle import ModelPBundle
    from .sessions import SessionBinder
    from .tiles import TileLayout


def plan_request(
    bundle: ModelPBundle, request: RayRequest, volume_shape: Sequence[int]
) -> tuple[TileLayout, dict[str, object]]:
    """Plan the tiles a request's rays touch and the facts every backend's ``prepare`` reports."""
    manifest, chunk = bundle.manifest, bundle.ray_chunk
    layout = request_tiles(
        request.context.ray_lattice_fp,
        volume_shape,
        core=bundle.tile_core,
        halo=manifest.halo_voxels,
        spatial_strides=manifest.spatial_strides,
        channels=manifest.spatial_projection_channels,
    )
    return layout, {
        "ray_chunk_size": chunk,
        "ray_chunks": sum(request.patch_rays) // chunk,
        "tile_core": bundle.tile_core,
        "context_tiles": layout.slots,
    }


class ModelPRequest[Buffer, Staged: SupportsClose]:
    """Own a request's atlas on a borrowed device, CT buffer and session binder."""

    def __init__(
        self,
        device: GpuDevice[Buffer],
        sessions: SessionBinder[Buffer, Staged],
        bundle: ModelPBundle,
        volume: Buffer,
        volume_shape: Sequence[int],
    ) -> None:
        self._device, self._sessions, self._bundle = device, sessions, bundle
        self._volume, self._volume_shape = volume, tuple(volume_shape)
        self._atlas: ContextAtlas[Buffer] | None = None
        self._geometry_rows = 0

    def prepare(self, request: RayRequest) -> dict[str, object]:
        """Encode the tiles the request's rays touch; report tile and chunk counts."""
        layout, facts = plan_request(self._bundle, request, self._volume_shape)
        self._atlas = ContextAtlas(
            self._device,
            self._sessions,
            self._bundle.context,
            self._volume,
            self._volume_shape,
            layout,
        )
        self._geometry_rows = max(request.patch_rays)
        return facts

    def open_pipeline(self, _first: PackedRayCase) -> ModelPPipeline[Buffer, Staged]:
        """Open the pipeline for every patch; ``prepare`` sized its geometry."""
        if self._atlas is None:
            raise RuntimeError("ModelP encodes the request context before opening its pipeline")
        return ModelPPipeline(
            self._device,
            self._sessions,
            self._bundle,
            self._volume,
            self._volume_shape,
            self._atlas,
            self._geometry_rows,
        )

    def close(self) -> None:
        if self._atlas is not None:
            self._atlas.close()
            self._atlas = None
