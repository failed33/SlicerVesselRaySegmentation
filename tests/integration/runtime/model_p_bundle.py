"""A synthetic ModelP bundle that satisfies the serving contract.

The bundle has deterministic weights and no trained model. ``context.onnx`` holds
three convolutions with the manifest's strides and projection. ``rays.onnx`` embeds
each sample from its ray tensors, sampled context and ray geometry and deposits the
embeddings with the contract's safe sink row. ``decoder.onnx`` reads the merged
deposits and ``ct_patch``; occupied voxels get logits above 0.25 and empty voxels
below -0.25, so the binary mask is the deposit occupancy and compares exactly while
the logits carry every numerical step.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_p_inference.constants import (
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    LEVELS,
    VOXELS,
)
from model_p_inference.graphs import graph_specs
from model_p_inference.manifest import MANIFEST
from numpy.typing import ArrayLike
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.constants import FEATURE_CHANNELS, PATCH_SIZE
from ray_patch_inference.graph_contract import LOGITS
from ray_patch_inference.graph_preparation import OPSET
from ray_patch_inference.metadata import V6_METADATA

PROJECTION, HIDDEN, HALO = 2, 4, 16
STRIDES = ((2, 2, 2), (2, 2, 2))
EMBEDDING = "embedding"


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
    # Where, not a mask product: a non-finite embedding of a sink sample adds nothing.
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
