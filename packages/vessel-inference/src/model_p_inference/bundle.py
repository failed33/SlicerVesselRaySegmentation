"""Load a ModelP bundle and prepare its graphs for one execution policy's static sessions.

Everything here runs before any device opens, so an incompatible bundle or policy
fails without device work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import onnx
from ray_patch_inference.graph_contract import RAY_AXIS, require_static, validate_graph
from ray_patch_inference.graph_preparation import prepare_graph

from .graphs import CONTEXT_AXES, graph_specs
from .manifest import GRAPHS, ModelPManifest, load_manifest
from .tiles import grid_strides


@dataclass(frozen=True)
class ModelPBundle:
    """A validated manifest and its three graphs, prepared for ``ray_chunk`` and ``tile_core``."""

    manifest: ModelPManifest
    context: bytes
    rays: bytes
    decoder: bytes
    ray_chunk: int
    tile_core: int


def load_bundle(directory: Path, *, ray_chunk: int, tile_core: int) -> ModelPBundle:
    """Validate the manifest, graph hashes and contracts, then fix every session's shapes."""
    manifest = load_manifest(directory)
    if any(tile_core % alignment for alignment in manifest.grid_alignment_zyx):
        raise ValueError("ModelP tile core must be a multiple of grid_alignment_zyx")
    tile_input = tile_core + 2 * manifest.halo_voxels
    specs = graph_specs(manifest.spatial_projection_channels, manifest.deepsets_hidden)
    dimensions = {
        "context.onnx": dict.fromkeys(CONTEXT_AXES, tile_input),
        "rays.onnx": {RAY_AXIS: ray_chunk},
        "decoder.onnx": {},
    }
    prepared, output_shapes = {}, {}
    for name in GRAPHS:
        model = onnx.load(directory / name)
        validate_graph(model, specs[name], f"ModelP {name}")
        prepared[name] = prepare_graph(model, dimensions[name])
        session_graph = onnx.load_from_string(prepared[name])
        require_static(session_graph, f"ModelP {name}")
        output_shapes[name] = [
            [dim.dim_value for dim in value.type.tensor_type.shape.dim]
            for value in session_graph.graph.output
        ]
    levels = [
        [1, manifest.spatial_projection_channels, *(tile_input // s for s in stride)]
        for stride in grid_strides(manifest.spatial_strides)
    ]
    if output_shapes["context.onnx"] != levels:
        raise ValueError(f"ModelP context.onnx levels must be {levels} for spatial_strides")
    return ModelPBundle(
        manifest,
        prepared["context.onnx"],
        prepared["rays.onnx"],
        prepared["decoder.onnx"],
        ray_chunk,
        tile_core,
    )
