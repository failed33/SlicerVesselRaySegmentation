"""ModelP's bundle manifest and graph-shape rules on tiny synthetic graphs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from model_p_inference.constants import CHUNK_OUTPUTS, LEVELS, RAY_CHUNK_SIZE, VOXELS
from model_p_inference.graphs import (
    GraphSpec,
    context_dimensions,
    graph_specs,
    level_shapes,
    rays_dimensions,
    require_static,
    validate_graph,
)
from model_p_inference.manifest import GRAPHS, MANIFEST, load_manifest
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.constants import FEATURE_CHANNELS
from ray_patch_inference.graph_preparation import OPSET, prepare_graph
from ray_patch_inference.metadata import V6_METADATA

PROJECTION, HIDDEN = 2, 4
STRIDES = ((1, 2, 2), (2, 2, 2))


def _model(spec: GraphSpec, nodes: list[onnx.NodeProto], initializers=()) -> onnx.ModelProto:
    def values(tensors):
        return [helper.make_tensor_value_info(t.name, t.elem_type, list(t.shape)) for t in tensors]

    graph = helper.make_graph(
        nodes, "model_p", values(spec.inputs), values(spec.outputs), list(initializers)
    )
    opsets = [helper.make_opsetid("", OPSET)]
    return helper.make_model(
        graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
    )


def _graphs() -> dict[str, onnx.ModelProto]:
    specs = graph_specs(PROJECTION, HIDDEN)
    weights = [
        numpy_helper.from_array(np.ones((PROJECTION, 1, 3, 3, 3), np.float32), "w0"),
        numpy_helper.from_array(np.ones((PROJECTION, PROJECTION, 3, 3, 3), np.float32), "w1"),
    ]
    levels = [
        helper.make_node("Conv", ["ct_context", "w0"], ["level0"], pads=[1] * 6),
        *(
            helper.make_node(
                "Conv", [LEVELS[i], "w1"], [LEVELS[i + 1]], pads=[1] * 6, strides=list(stride)
            )
            for i, stride in enumerate(STRIDES)
        ),
    ]
    shapes = ((VOXELS, HIDDEN), (VOXELS, HIDDEN), (VOXELS,))
    deposit_shapes = [
        numpy_helper.from_array(np.array(shape), f"{name}_shape")
        for name, shape in zip(CHUNK_OUTPUTS, shapes, strict=True)
    ]
    deposits = [
        helper.make_node("ConstantOfShape", [shape.name], [name])
        for name, shape in zip(CHUNK_OUTPUTS, deposit_shapes, strict=True)
    ]
    logits = [helper.make_node("Unsqueeze", ["ct_patch", "axes"], ["mask_logits"])]
    axes = [numpy_helper.from_array(np.array([0]), "axes")]
    return {
        "context.onnx": _model(specs["context.onnx"], levels, weights),
        "rays.onnx": _model(specs["rays.onnx"], deposits, deposit_shapes),
        "decoder.onnx": _model(specs["decoder.onnx"], logits, axes),
    }


def _manifest(graphs: dict[str, bytes]) -> dict[str, Any]:
    return {
        "model_family": "ModelP",
        "feature_channels": list(FEATURE_CHANNELS),
        "refiner_kind": "unet",
        "decoder_inputs": "latents",
        "mask_loss": "dice_bce",
        "interval_support_mode": "prefix_valid",
        "ray_distribution": "exit_only",
        "bridge_ray_context": "post_moe",
        "group_norm_export": "centered_axiswise_fp32",
        "input_dataset_version": "6.1.0",
        "input_recipe_sha256": "a" * 64,
        **V6_METADATA,
        "spatial_channels": [16, 32, 64],
        "spatial_projection_channels": PROJECTION,
        "spatial_strides": [list(stride) for stride in STRIDES],
        "halo_voxels": 16,
        "grid_alignment_zyx": [2, 4, 4],
        "membership_mode": "token",
        "ray_encoder_context": "local",
        "ray_context_graph": "none",
        "bridge_sample_support": "all",
        "bridge_pooling": "sum",
        "deepsets_hidden": HIDDEN,
        "checkpoint_sha256": "b" * 64,
        "graphs": {name: hashlib.sha256(data).hexdigest() for name, data in graphs.items()},
    }


def test_tiny_exports_satisfy_the_specs_and_prepare_to_static_sessions():
    specs, graphs = graph_specs(PROJECTION, HIDDEN), _graphs()
    for name, model in graphs.items():
        validate_graph(model, specs[name], name)
    context_shape = (17, 19, 21)
    expected = level_shapes(context_shape, STRIDES)
    assert expected == [(17, 19, 21), (17, 10, 11), (9, 5, 6)]
    context = onnx.load_from_string(
        prepare_graph(graphs["context.onnx"], context_dimensions(context_shape))
    )
    require_static(context, "context")
    produced = [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in context.graph.output]
    assert produced == [[1, PROJECTION, *shape] for shape in expected]
    rays = onnx.load_from_string(
        prepare_graph(graphs["rays.onnx"], rays_dimensions(context_shape, STRIDES))
    )
    require_static(rays, "rays")
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in rays.graph.input}
    assert shapes["ray_features"] == [RAY_CHUNK_SIZE, 120, 2]
    assert [shapes[name][2:] for name in LEVELS] == [list(shape) for shape in expected]
    with pytest.raises(ValueError, match="not static"):
        require_static(graphs["rays.onnx"], "rays")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("rename", "inputs must be"),
        ("mask_dtype", "ray_mask must be BOOL"),
        ("static_chunk", "ray_features must be"),
        ("hidden", "chunk_sum must be"),
        ("level_axis", "level1 must be"),
        ("isnan", "IsNaN"),
    ],
)
def test_incompatible_rays_exports_fail_explicitly(change, message):
    model = _graphs()["rays.onnx"]
    inputs = {value.name: value for value in model.graph.input}
    if change == "rename":
        inputs["ray_hu"].name = "hu"
    elif change == "mask_dtype":
        inputs["ray_mask"].type.tensor_type.elem_type = TensorProto.UINT8
    elif change == "static_chunk":
        inputs["ray_features"].type.tensor_type.shape.dim[0].dim_value = RAY_CHUNK_SIZE
    elif change == "hidden":
        model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = HIDDEN + 1
    elif change == "level_axis":
        inputs["level1"].type.tensor_type.shape.dim[3].dim_param = "level0_h"
    else:
        model.graph.node.append(helper.make_node("IsNaN", ["ray_hu"], ["nan"]))
    with pytest.raises(ValueError, match=message):
        validate_graph(model, graph_specs(PROJECTION, HIDDEN)["rays.onnx"], "rays")


def _bundle(directory: Path) -> dict[str, Any]:
    data = {name: model.SerializeToString() for name, model in _graphs().items()}
    for name, content in data.items():
        (directory / name).write_bytes(content)
    manifest = _manifest(data)
    (directory / MANIFEST).write_text(json.dumps(manifest))
    return manifest


def test_manifest_loads_and_binds_graph_hashes(tmp_path):
    _bundle(tmp_path)
    manifest = load_manifest(tmp_path)
    assert manifest.deepsets_hidden == HIDDEN and manifest.spatial_strides == STRIDES
    assert sorted(manifest.graphs) == sorted(GRAPHS)
    (tmp_path / "rays.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="rays.onnx differs"):
        load_manifest(tmp_path)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("bridge_pooling", "mean", "bridge_pooling"),
        ("model_family", "ModelO", "model_family"),
        ("patch_overlap", "0.25", "patch_overlap"),
        ("ray_context_policy", None, "ray_context_policy"),
        ("feature_channels", ["position", "hu_normalized"], "feature_channels"),
        ("grid_alignment_zyx", [4, 4, 4], "cumulative spatial strides"),
        ("deepsets_hidden", "4", "deepsets_hidden"),
        ("graphs", {"rays.onnx": "c" * 64}, "graphs must hash"),
        ("checkpoint_sha256", "short", "checkpoint_sha256"),
        ("ray_chunk_size", 4096, "ray_chunk_size"),
    ],
)
def test_manifest_rejects_other_contracts(tmp_path, key, value, message):
    manifest = _bundle(tmp_path)
    if value is None:
        del manifest[key]
    else:
        manifest[key] = value
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        load_manifest(tmp_path)


@pytest.mark.parametrize(
    ("change", "required"),
    [
        ({}, 15),
        ({"spatial_strides": [[2, 2, 2]] * 2, "grid_alignment_zyx": [4, 4, 4]}, 15),
        ({"spatial_strides": [[1, 1, 1]] * 2, "grid_alignment_zyx": [1, 1, 1]}, 7),
    ],
)
def test_manifest_requires_a_halo_covering_the_encoder_support(tmp_path, change, required):
    manifest = {**_bundle(tmp_path), **change}
    for halo, accepted in ((1, False), (required - 1, False), (required, True)):
        (tmp_path / MANIFEST).write_text(json.dumps({**manifest, "halo_voxels": halo}))
        if accepted:
            assert load_manifest(tmp_path).halo_voxels == required
            continue
        with pytest.raises(ValueError, match=f"halo_voxels must be at least {required}"):
            load_manifest(tmp_path)
