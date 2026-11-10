"""A synthetic ModelP bundle that satisfies the serving contract, and a CPU reference.

The bundle has deterministic weights and no trained model. ``context.onnx`` holds
three convolutions with the manifest's strides and projection. ``rays.onnx`` embeds
each sample from its ray tensors, sampled context and ray geometry and deposits the
embeddings with the contract's safe sink row. ``decoder.onnx`` reads the merged
deposits and ``ct_patch``; occupied voxels get logits above 0.25 and empty voxels
below -0.25, so the binary mask is the deposit occupancy and compares exactly while
the logits carry every numerical step.

``reference_request`` evaluates a whole request from the public NumPy
specifications and the three graphs on the CPU provider only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
from model_p_inference.accumulation import Deposits, merge_partials
from model_p_inference.atlas import build_atlas, sample_atlas
from model_p_inference.constants import (
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    LEVELS,
    VOXELS,
)
from model_p_inference.context import crop_context
from model_p_inference.graphs import LOGITS, graph_specs
from model_p_inference.manifest import GRAPHS, MANIFEST, load_manifest
from model_p_inference.tiles import TileLayout, plan_tiles
from numpy.typing import ArrayLike
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.constants import (
    FEATURE_CHANNELS,
    PATCH_SIZE,
    RAY_LENGTH,
    V6_RAY_GEOMETRY,
)
from ray_patch_inference.graph_preparation import OPSET
from ray_patch_inference.inputs import reference_patch_inputs
from ray_patch_inference.metadata import V6_METADATA
from ray_patch_inference.planning import V6_PATCH_SETTINGS, PatchPlan, build_patch_plans
from ray_patch_inference.preparation import RayContext, prepare_ray_context
from ray_patch_inference.schemas import RayPatchParameters
from ray_patch_inference.stitching import MaskMerger, mask_from_logits
from vessel_rays.geometry import FIXED_POINT_SCALE
from vessel_rays.sampling import physical_lengths

PROJECTION, HIDDEN, HALO = 2, 4, 16
STRIDES = ((2, 2, 2), (2, 2, 2))
EMBEDDING = "embedding"
# Rays per physical-prefix batch of the reference, bounding its sample positions.
_PREFIX_BATCH = 256


class _Graph:
    """Emit the nodes and initializers of one graph."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def __call__(self, op: str, *inputs: str, output: str | None = None, **attributes: Any) -> str:
        name = output or f"{op}_{len(self.nodes)}"
        self.nodes.append(helper.make_node(op, inputs, [name], **attributes))
        return name

    def constant(self, value: ArrayLike) -> str:
        name = f"constant_{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def weight(self, *shape: int, scale: float) -> str:
        return self.constant((self.rng.standard_normal(shape) * scale).astype(np.float32))

    def model(self, label: str) -> onnx.ModelProto:
        """Declare the contract's interface of ``label``; dynamic axes stay named."""
        spec = graph_specs(PROJECTION, HIDDEN)[label]

        def values(tensors: Sequence[Any]) -> list[onnx.ValueInfoProto]:
            return [
                helper.make_tensor_value_info(t.name, t.elem_type, list(t.shape)) for t in tensors
            ]

        graph = helper.make_graph(
            self.nodes, label, values(spec.inputs), values(spec.outputs), self.initializers
        )
        opsets = [helper.make_opsetid("", OPSET)]
        model = helper.make_model(
            graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
        )
        onnx.checker.check_model(model, full_check=True)
        return model


def _context_graph() -> onnx.ModelProto:
    g = _Graph(21)
    level = g(
        "Conv",
        CONTEXT_INPUT,
        g.weight(PROJECTION, 1, 3, 3, 3, scale=0.4),
        g.weight(PROJECTION, scale=0.1),
        pads=[1] * 6,
        output=LEVELS[0],
    )
    for stride, name in zip(STRIDES, LEVELS[1:], strict=True):
        weight = g.weight(PROJECTION, PROJECTION, 3, 3, 3, scale=0.3)
        level = g(
            "Conv",
            g("Relu", level),
            weight,
            g.weight(PROJECTION, scale=0.1),
            pads=[1] * 6,
            strides=list(stride),
            output=name,
        )
    return g.model("context.onnx")


def _scatter(
    g: _Graph,
    rows: str,
    updates: str,
    shape: Sequence[int],
    initial: float,
    reduction: str,
    output: str,
) -> str:
    """Deposit into ``VOXELS + 1`` rows; the last is the sink of samples that do not scatter."""
    target = g(
        "ConstantOfShape",
        g.constant(np.array([VOXELS + 1, *shape], np.int64)),
        value=helper.make_tensor("value", TensorProto.FLOAT, [1], [initial]),
    )
    deposited = g("ScatterElements", target, rows, updates, axis=0, reduction=reduction)
    return g(
        "Slice", deposited, g.constant([0]), g.constant([VOXELS]), g.constant([0]), output=output
    )


def _rays_graph() -> onnx.ModelProto:
    g = _Graph(22)
    hu = g("Unsqueeze", g("Mul", "ray_hu", g.constant(np.float32(1e-3))), g.constant([2]))
    context = g("Transpose", CONTEXT_FEATURES, perm=[0, 2, 1])
    sequence = g("Concat", "ray_features", hu, context, axis=2)
    geometry = g(
        "Unsqueeze", g("Concat", "origin_zyx_norm", "direction_zyx_norm", axis=1), g.constant([1])
    )
    width = len(FEATURE_CHANNELS) + 1 + len(LEVELS) * PROJECTION
    hidden = g(
        "Add",
        g(
            "Add",
            g("MatMul", sequence, g.weight(width, HIDDEN, scale=0.8)),
            g("MatMul", geometry, g.weight(6, HIDDEN, scale=0.8)),
        ),
        g.weight(HIDDEN, scale=0.2),
    )
    embedding = g("Sub", g("Sigmoid", hidden), g.constant(np.float32(0.5)), output=EMBEDDING)
    flat = g("Reshape", embedding, g.constant([-1, HIDDEN]))
    index = g("Reshape", "voxel_indices", g.constant([-1]))
    in_patch = g(
        "And",
        g("GreaterOrEqual", index, g.constant(np.int64(0))),
        g("Less", index, g.constant(np.int64(VOXELS))),
    )
    valid = g("And", g("Reshape", "ray_mask", g.constant([-1])), in_patch)
    safe = g("Where", valid, index, g.constant(np.int64(VOXELS)))
    rows = g("Expand", g("Unsqueeze", safe, g.constant([1])), g.constant([1, HIDDEN]))
    # Sums select zero for sink samples so that no padding value reaches the sink row.
    summed = g("Where", g("Unsqueeze", valid, g.constant([1])), flat, g.constant(np.float32(0)))
    _scatter(g, rows, summed, (HIDDEN,), 0.0, "add", CHUNK_OUTPUTS[0])
    _scatter(g, rows, flat, (HIDDEN,), -np.inf, "max", CHUNK_OUTPUTS[1])
    _scatter(g, safe, g("Cast", valid, to=TensorProto.FLOAT), (), 0.0, "add", CHUNK_OUTPUTS[2])
    return g.model("rays.onnx")


def _decoder_graph() -> onnx.ModelProto:
    g = _Graph(23)
    feature_sum, feature_max, feature_count = DECODER_INPUTS
    count = g("Unsqueeze", feature_count, g.constant([1]))
    occupied = g("Greater", count, g.constant(np.float32(0)))
    maximum = g("Where", occupied, feature_max, g.constant(np.float32(0)))
    log_count = g("Log", g("Add", count, g.constant(np.float32(1))))
    deposits = g("Concat", feature_sum, maximum, log_count, axis=1)
    volume = g("Unsqueeze", "ct_patch", g.constant([0]))
    smoothed = g("Conv", volume, g.weight(1, 1, 3, 3, 3, scale=0.2), pads=[1] * 6)
    ct = g("Reshape", smoothed, g.constant([VOXELS, 1]))
    latent = g(
        "Add",
        g("MatMul", deposits, g.weight(2 * HIDDEN + 1, 1, scale=0.5)),
        g("Mul", ct, g.constant(np.float32(0.5))),
    )
    positive = g("Add", g("Sigmoid", latent), g.constant(np.float32(0.25)))
    negative = g(
        "Sub",
        g.constant(np.float32(-0.25)),
        g("Sigmoid", g("Mul", ct, g.constant(np.float32(0.7)))),
    )
    logits = g("Where", occupied, positive, negative)
    g("Reshape", logits, g.constant([1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE]), output=LOGITS)
    return g.model("decoder.onnx")


def write_bundle(directory: Path) -> None:
    """Write ``manifest.json`` and the three graphs into an existing directory."""
    graphs = {
        "context.onnx": _context_graph(),
        "rays.onnx": _rays_graph(),
        "decoder.onnx": _decoder_graph(),
    }
    digests = {}
    for name, model in graphs.items():
        data = model.SerializeToString()
        (directory / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    alignment = [a * b for a, b in zip(*STRIDES, strict=True)]
    manifest = {
        "model_family": "ModelP",
        "feature_channels": list(FEATURE_CHANNELS),
        "refiner_kind": "synthetic",
        "decoder_inputs": "latents",
        "mask_loss": "none",
        "interval_support_mode": "prefix_valid",
        "ray_distribution": "exit_only",
        "bridge_ray_context": "post_moe",
        "group_norm_export": "none",
        "input_dataset_version": "synthetic",
        "input_recipe_sha256": "0" * 64,
        **V6_METADATA,
        "spatial_channels": [16, 32, 64],
        "spatial_projection_channels": PROJECTION,
        "spatial_strides": [list(stride) for stride in STRIDES],
        "halo_voxels": HALO,
        "grid_alignment_zyx": alignment,
        "membership_mode": "token",
        "ray_encoder_context": "local",
        "ray_context_graph": "none",
        "bridge_sample_support": "all",
        "bridge_pooling": "sum",
        "deepsets_hidden": HIDDEN,
        "checkpoint_sha256": "0" * 64,
        "graphs": digests,
    }
    (directory / MANIFEST).write_text(json.dumps(manifest))


@dataclass(frozen=True)
class Reference:
    """One request's rays, tiles and patches, each patch's logits in plan order and the mask."""

    context: RayContext
    layout: TileLayout
    plans: list[PatchPlan]
    lengths: np.ndarray
    logits: list[np.ndarray]
    mask: np.ndarray


def run(
    session: ort.InferenceSession, outputs: list[str] | None, inputs: Mapping[str, np.ndarray]
) -> list[np.ndarray]:
    """Run a CPU session; every output of these graphs is a dense array."""
    return cast(list[np.ndarray], session.run(outputs, dict(inputs)))


def cpu_sessions(directory: Path) -> Mapping[str, ort.InferenceSession]:
    """Open the bundle's graphs on one CPU thread without a memory arena, bounding memory."""
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = 1
    return {
        name: ort.InferenceSession(
            str(directory / name), sess_options=options, providers=["CPUExecutionProvider"]
        )
        for name in GRAPHS
    }


def reference_request(
    volume: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    parameters: RayPatchParameters,
    directory: Path,
    *,
    ray_chunk: int,
    tile_core: int,
) -> Reference:
    """Evaluate a request's patches chunk by chunk; the last chunk of a patch stays unpadded."""
    manifest = load_manifest(directory)
    sessions = cpu_sessions(directory)
    context = prepare_ray_context(
        polylines_zyx=parameters.polylines_zyx,
        volume=volume,
        geometry=V6_RAY_GEOMETRY,
        spacing_zyx=spacing_zyx,
    )
    settings = replace(V6_PATCH_SETTINGS, overlap=parameters.overlap)
    plans = build_patch_plans(context, settings, polylines_zyx=parameters.polylines_zyx)
    lattice = context.ray_lattice_fp
    lengths = np.concatenate(
        [
            physical_lengths(
                lattice[start : start + _PREFIX_BATCH], volume.shape, RAY_LENGTH, FIXED_POINT_SCALE
            )
            for start in range(0, len(lattice), _PREFIX_BATCH)
        ]
    )
    layout = plan_tiles(
        lattice[:, :3],
        lattice[:, 3:],
        lengths,
        core=tile_core,
        halo=manifest.halo_voxels,
        spatial_strides=manifest.spatial_strides,
        channels=manifest.spatial_projection_channels,
    )
    encoded = (
        run(
            sessions["context.onnx"],
            None,
            {
                CONTEXT_INPUT: crop_context(volume, layout.input_lower(slot), layout.input_shape)[
                    None, None
                ]
            },
        )
        for slot in range(layout.slots)
    )
    atlas = build_atlas(layout, encoded)
    depth, height, width = volume.shape
    merger, logits = MaskMerger((depth, height, width)), []
    for plan in plans:
        rays, origin_hu = lattice[plan.ray_indices], context.ray_origin_hu[plan.ray_indices]
        accumulated: Deposits | None = None
        ct_patch = np.empty(0, np.float32)
        for start in range(0, len(rays), ray_chunk):
            chunk = slice(start, start + ray_chunk)
            inputs = reference_patch_inputs(
                volume, rays[chunk], origin_hu[chunk], plan.center_zyx, plan.h0
            )
            ct_patch = inputs.pop("ct_patch")
            inputs[CONTEXT_FEATURES] = sample_atlas(atlas, layout, rays[chunk], inputs["ray_mask"])
            outputs = run(sessions["rays.onnx"], list(CHUNK_OUTPUTS), inputs)
            accumulated = merge_partials(accumulated, Deposits(*outputs))
        assert accumulated is not None
        deposits = (accumulated.total, accumulated.maximum, accumulated.count)
        decoder_inputs = {**dict(zip(DECODER_INPUTS, deposits, strict=True)), "ct_patch": ct_patch}
        (patch,) = run(sessions["decoder.onnx"], [LOGITS], decoder_inputs)
        logits.append(patch.reshape((PATCH_SIZE,) * 3))
        merger.aggregate(mask_from_logits(logits[-1]), plan.center_zyx)
    return Reference(context, layout, plans, lengths, logits, merger.finalize())
