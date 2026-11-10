"""Prepare a shipped ray-patch graph for the native and browser GPU paths.

Changes are held in memory. The trained artifact is never overwritten.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

import onnx
from onnx import TensorProto, helper

OPSET: Final[int] = 24


def prepare_graph(model: onnx.ModelProto, dimensions: Mapping[str, int]) -> bytes:
    """Convert to ``OPSET``, fix named dimensions, infer shapes and lower GroupNorm.

    Named dimensions absent from ``dimensions`` remain dynamic.
    """
    model = onnx.version_converter.convert_version(model, OPSET)
    for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param in dimensions:
                dim.dim_value = dimensions[dim.dim_param]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    _lower_group_norm(model, OPSET)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _axiswise_mean(
    emit: Callable[..., str], constant: Callable[[list[int]], str], values: str, rank: int
) -> str:
    # Small reductions, from the last spatial axis through channels per group,
    # match the centered FP32 checkpoint export without one long accumulation.
    for axis in range(rank - 1, 1, -1):
        values = emit("ReduceMean", values, constant([axis]), keepdims=1)
    return values


def _group_norm_nodes(
    node: onnx.NodeProto, tensor: onnx.TypeProto.Tensor, prefix: str
) -> list[onnx.NodeProto]:
    attributes = {value.name: helper.get_attribute_value(value) for value in node.attribute}
    dimensions = tensor.shape.dim
    channels = dimensions[1].dim_value if len(dimensions) >= 2 else 0
    groups = int(attributes.get("num_groups", 0))
    if groups <= 0 or channels <= 0 or channels % groups:
        raise ValueError("ModelO GroupNormalization requires known channels divisible by groups")
    if attributes.get("stash_type", TensorProto.FLOAT) != TensorProto.FLOAT:
        raise ValueError("ModelO GroupNormalization requires FP32 statistics")
    nodes: list[onnx.NodeProto] = []

    def emit(op: str, *inputs: str, **attrs) -> str:
        output = f"{prefix}{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    def constant(values: list[int] | list[float], dtype: int = TensorProto.INT64) -> str:
        return emit("Constant", value=helper.make_tensor("", dtype, [len(values)], values))

    input_shape = emit("Shape", node.input[0])
    batch = emit("Gather", input_shape, constant([0]), axis=0)
    spatial = emit("Gather", input_shape, constant(list(range(2, len(dimensions)))), axis=0)
    grouped_shape = emit("Concat", batch, constant([groups, channels // groups]), spatial, axis=0)
    fp32 = emit("Cast", node.input[0], to=TensorProto.FLOAT)
    grouped = emit("Reshape", fp32, grouped_shape)
    mean = _axiswise_mean(emit, constant, grouped, len(dimensions) + 1)
    centered = emit("Sub", grouped, mean)
    variance = _axiswise_mean(emit, constant, emit("Mul", centered, centered), len(dimensions) + 1)
    epsilon = constant([float(attributes.get("epsilon", 1e-5))], TensorProto.FLOAT)
    deviation = emit("Sqrt", emit("Add", variance, epsilon))
    inverse = emit("Reciprocal", deviation)
    normalized = emit("Reshape", emit("Mul", centered, inverse), input_shape)
    affine_shape = constant([1, channels] + [1] * (len(dimensions) - 2))
    scale = emit("Reshape", emit("Cast", node.input[1], to=TensorProto.FLOAT), affine_shape)
    bias = emit("Reshape", emit("Cast", node.input[2], to=TensorProto.FLOAT), affine_shape)
    affine = emit("Add", emit("Mul", normalized, scale), bias)
    nodes.append(
        helper.make_node("Cast", [affine], node.output, name=prefix + "output", to=tensor.elem_type)
    )
    return nodes


def _lower_group_norm(model: onnx.ModelProto, opset: int) -> None:
    """Use centered, axiswise FP32 statistics with unchanged affine parameters.

    The standard GroupNormalization/InstanceNormalization CPU kernels can lose
    accuracy on long spatial reductions. Native and browser paths use these
    same standard ONNX operations. No training framework is needed at runtime.
    """
    if opset < 21:
        raise ValueError("ModelO GroupNormalization lowering requires per-channel affine opset 21+")
    types = {
        value.name: value.type.tensor_type
        for value in [*model.graph.input, *model.graph.value_info]
    }
    names = {name for node in model.graph.node for name in [*node.input, *node.output]}
    names.update(value.name for value in [*model.graph.input, *model.graph.initializer])
    nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type != "GroupNormalization" or node.domain not in ("", "ai.onnx"):
            nodes.append(node)
            continue
        prefix = f"_model_o_group_norm_{index}/"
        while any(name.startswith(prefix) for name in names):
            prefix = "_" + prefix
        nodes.extend(_group_norm_nodes(node, types[node.input[0]], prefix))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Replaced operator intermediates may have stale inferred dimensions.
    del model.graph.value_info[:]
