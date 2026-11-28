"""ModelP's bundle manifest and graph-shape rules on tiny synthetic graphs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from model_p_inference.bundle import load_bundle
from model_p_inference.constants import (
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    LEVELS,
    RAY_CHUNK_SIZE,
    TILE_CORE,
    VOXELS,
)
from model_p_inference.graphs import CONTEXT_AXES, graph_specs
from model_p_inference.manifest import GRAPHS, MANIFEST, load_manifest
from model_p_inference.tiles import plan_tiles
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.constants import FEATURE_CHANNELS, RAY_LENGTH
from ray_patch_inference.graph_contract import (
    RAY_AXIS,
    GraphSpec,
    require_static,
    validate_graph,
)
from ray_patch_inference.graph_preparation import OPSET, prepare_graph
from ray_patch_inference.metadata import V6_METADATA
from ray_patch_inference.patch_execution import CudaExecution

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
    # One ray inside the first tile; core and halo are multiples of the strides (2, 4, 4).
    layout = plan_tiles(
        np.array([[65536, 65536, 65536]]),
        np.array([[0, 0, 65536]]),
        np.array([2]),
        core=4,
        halo=4,
        spatial_strides=STRIDES,
        channels=PROJECTION,
    )
    assert layout.level_shapes == ((12, 12, 12), (12, 6, 6), (6, 3, 3))
    (tile_input, *_) = layout.input_shape
    context = onnx.load_from_string(
        prepare_graph(graphs["context.onnx"], dict.fromkeys(CONTEXT_AXES, tile_input))
    )
    require_static(context, "context")
    produced = [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in context.graph.output]
    assert produced == [[1, PROJECTION, *shape] for shape in layout.level_shapes]
    rays = onnx.load_from_string(prepare_graph(graphs["rays.onnx"], {RAY_AXIS: RAY_CHUNK_SIZE}))
    require_static(rays, "rays")
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in rays.graph.input}
    assert shapes["ray_features"] == [RAY_CHUNK_SIZE, RAY_LENGTH, 2]
    assert shapes[CONTEXT_FEATURES] == [RAY_CHUNK_SIZE, len(LEVELS) * PROJECTION, RAY_LENGTH]
    with pytest.raises(ValueError, match="not static"):
        require_static(graphs["rays.onnx"], "rays")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("rename", "inputs must be"),
        ("mask_dtype", "ray_mask must be BOOL"),
        ("static_chunk", "ray_features must be"),
        ("hidden", "chunk_sum must be"),
        ("context_channels", "context_features must be"),
        ("context_samples", "context_features must be"),
        ("context_origin", "inputs must be"),
        ("isnan", "IsNaN"),
        ("grid_sample", "GridSample"),
    ],
)
def test_incompatible_rays_exports_fail_explicitly(change, message):
    model = _graphs()["rays.onnx"]
    inputs = {value.name: value for value in model.graph.input}
    context = inputs[CONTEXT_FEATURES].type.tensor_type.shape.dim
    if change == "rename":
        inputs["ray_hu"].name = "hu"
    elif change == "mask_dtype":
        inputs["ray_mask"].type.tensor_type.elem_type = TensorProto.UINT8
    elif change == "static_chunk":
        inputs["ray_features"].type.tensor_type.shape.dim[0].dim_value = RAY_CHUNK_SIZE
    elif change == "hidden":
        model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = HIDDEN + 1
    elif change == "context_channels":
        context[1].dim_value = len(LEVELS) * PROJECTION + 1
    elif change == "context_samples":
        context[2].dim_value = RAY_LENGTH // 2
    elif change == "context_origin":
        origin = helper.make_tensor_value_info("context_origin_zyx", TensorProto.FLOAT, [3])
        model.graph.input.append(origin)
    elif change == "isnan":
        model.graph.node.append(helper.make_node("IsNaN", ["ray_hu"], ["nan"]))
    else:
        model.graph.node.append(helper.make_node("GridSample", ["ray_hu", "ray_hu"], ["s"]))
    with pytest.raises(ValueError, match=message):
        validate_graph(model, graph_specs(PROJECTION, HIDDEN)["rays.onnx"], "rays")


def test_context_exports_keep_the_tile_input_a_runtime_choice():
    model = _graphs()["context.onnx"]
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 40
    with pytest.raises(ValueError, match="ct_context must be"):
        validate_graph(model, graph_specs(PROJECTION, HIDDEN)["context.onnx"], "context")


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
    ("change", "halos"),
    [
        ({}, ((1, "at least 15"), (14, "at least 15"), (15, "multiple"), (18, "multiple"))),
        (
            {"spatial_strides": [[2, 2, 2]] * 2, "grid_alignment_zyx": [4, 4, 4]},
            ((17, "multiple"),),
        ),
        (
            {"spatial_strides": [[1, 1, 1]] * 2, "grid_alignment_zyx": [1, 1, 1]},
            ((6, "at least 7"), (7, None)),
        ),
    ],
)
def test_manifest_requires_an_aligned_halo_covering_the_encoder_support(tmp_path, change, halos):
    manifest = {**_bundle(tmp_path), **change}
    for halo, message in ((16, None), *halos):
        (tmp_path / MANIFEST).write_text(json.dumps({**manifest, "halo_voxels": halo}))
        if message is None:
            assert load_manifest(tmp_path).halo_voxels == halo
            continue
        with pytest.raises(ValueError, match=message):
            load_manifest(tmp_path)


def test_bundle_prepares_every_session_for_the_execution_policy(tmp_path):
    _bundle(tmp_path)
    bundle = load_bundle(tmp_path, ray_chunk=40, tile_core=8)
    assert (bundle.ray_chunk, bundle.tile_core) == (40, 8)
    rays = onnx.load_from_string(bundle.rays)
    assert rays.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 40
    # A tile input is the core plus the manifest's halo of 16 on each side.
    context = onnx.load_from_string(bundle.context)
    assert [d.dim_value for d in context.graph.input[0].type.tensor_type.shape.dim] == [
        1,
        1,
        40,
        40,
        40,
    ]


def _rewrite(directory: Path, name: str, model: onnx.ModelProto) -> None:
    data = model.SerializeToString()
    (directory / name).write_bytes(data)
    manifest = json.loads((directory / MANIFEST).read_text())
    manifest["graphs"][name] = hashlib.sha256(data).hexdigest()
    (directory / MANIFEST).write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("hash", "rays.onnx differs"),
        ("rename", "decoder.onnx inputs must be"),
        ("shape", "mask_logits must be"),
        ("banned", "IsInf"),
        ("strides", "levels must be"),
        ("tile_core", "multiple of grid_alignment_zyx"),
    ],
)
def test_bundle_rejects_incompatible_graphs_and_policies(tmp_path, change, message):
    _bundle(tmp_path)
    graphs, tile_core = _graphs(), 8
    if change == "hash":
        (tmp_path / "rays.onnx").write_bytes(b"changed")
    elif change == "rename":
        graphs["decoder.onnx"].graph.input[0].name = "sums"
        _rewrite(tmp_path, "decoder.onnx", graphs["decoder.onnx"])
    elif change == "shape":
        graphs["decoder.onnx"].graph.output[0].type.tensor_type.shape.dim[2].dim_value = 24
        _rewrite(tmp_path, "decoder.onnx", graphs["decoder.onnx"])
    elif change == "banned":
        graphs["rays.onnx"].graph.node.append(helper.make_node("IsInf", ["ray_hu"], ["inf"]))
        _rewrite(tmp_path, "rays.onnx", graphs["rays.onnx"])
    elif change == "strides":
        # The first strided level also halves Z, which the manifest's (1, 2, 2) keeps.
        graphs["context.onnx"].graph.node[1].attribute[1].ints[:] = [2, 2, 2]
        _rewrite(tmp_path, "context.onnx", graphs["context.onnx"])
    else:
        tile_core = 6
    with pytest.raises(ValueError, match=message):
        load_bundle(tmp_path, ray_chunk=40, tile_core=tile_core)


def test_inference_rejects_a_bundle_before_reading_rays_or_opening_a_device(tmp_path, monkeypatch):
    import SimpleITK as sitk
    from model_p_inference import runtime
    from ray_patch_inference import driver
    from ray_patch_inference.schemas import RayPatchParameters

    def unexpected(*_args, **_kwargs):
        raise AssertionError("A rejected bundle must not reach ray preparation or a device")

    _bundle(tmp_path)
    (tmp_path / "context.onnx").write_bytes(b"changed")
    monkeypatch.setattr(driver, "prepare_ray_context", unexpected)
    monkeypatch.setattr(runtime, "_open_backend", unexpected)
    with pytest.raises(ValueError, match="context.onnx differs"):
        runtime.predict_model_p_image(
            sitk.GetImageFromArray(np.zeros((8,) * 3, np.float32)),
            tmp_path,
            RayPatchParameters(polylines_zyx=[[[2, 2, 2], [4, 4, 4]]]),
            runtime.ModelPExecution(CudaExecution(), RAY_CHUNK_SIZE, TILE_CORE),
        )
