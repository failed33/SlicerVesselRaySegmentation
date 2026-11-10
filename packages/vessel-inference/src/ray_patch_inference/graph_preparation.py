"""Prepare a shipped ray-patch graph for the native and browser GPU paths.

Changes are held in memory. The trained artifact is never overwritten.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from math import prod
from typing import Final

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET: Final[int] = 24


def prepare_graph(model: onnx.ModelProto, dimensions: Mapping[str, int]) -> bytes:
    """Convert to ``OPSET``, fix named dimensions, infer shapes, lower GroupNorm and ConvTranspose.

    Named dimensions absent from ``dimensions`` remain dynamic.
    """
    model = onnx.version_converter.convert_version(model, OPSET)
    for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param in dimensions:
                dim.dim_value = dimensions[dim.dim_param]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    _lower_group_norm(model, OPSET)
    _lower_conv_transpose(model)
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
    names = _tensor_names(model)
    nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type != "GroupNormalization" or node.domain not in ("", "ai.onnx"):
            nodes.append(node)
            continue
        prefix = _unique_prefix(names, f"_model_o_group_norm_{index}/")
        nodes.extend(_group_norm_nodes(node, types[node.input[0]], prefix))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Replaced operator intermediates may have stale inferred dimensions.
    del model.graph.value_info[:]


def _tensor_names(model: onnx.ModelProto) -> set[str]:
    names = {name for node in model.graph.node for name in [*node.input, *node.output]}
    names.update(value.name for value in [*model.graph.input, *model.graph.initializer])
    return names


def _unique_prefix(names: Set[str], prefix: str) -> str:
    while any(name.startswith(prefix) for name in names):
        prefix = "_" + prefix
    return prefix


def _conv_transpose_nodes(
    node: onnx.NodeProto, constants: Mapping[str, onnx.TensorProto], prefix: str
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    attributes = {value.name: helper.get_attribute_value(value) for value in node.attribute}
    parameters = [name for name in node.input[1:] if name]
    if any(name not in constants for name in parameters):
        raise ValueError(
            f"ConvTranspose {node.name!r} requires initializer weights and bias "
            "that are not graph inputs"
        )
    weight, *bias = (numpy_helper.to_array(constants[name]) for name in parameters)
    kernel = list(weight.shape[2:])
    rank = len(kernel)
    if (
        attributes.get("auto_pad", b"NOTSET") != b"NOTSET"
        or attributes.get("group", 1) != 1
        or "output_shape" in attributes
        or list(attributes.get("kernel_shape", kernel)) != kernel
        or list(attributes.get("strides", [1] * rank)) != kernel
        or any(attributes.get("pads", [0] * 2 * rank))
        or any(attributes.get("output_padding", [0] * rank))
        or list(attributes.get("dilations", [1] * rank)) != [1] * rank
    ):
        raise ValueError(
            f"ConvTranspose {node.name!r} is supported only with kernel equal to stride and "
            "no padding, output padding, dilation, groups or output shape"
        )
    channels = weight.shape[1]
    # Pointwise output channel (o, k...) holds kernel tap k of output channel o.
    pointwise = np.moveaxis(weight, 0, -1).reshape(channels * prod(kernel), -1, *[1] * rank)
    tensors = [numpy_helper.from_array(pointwise, prefix + "weight")]
    tensors += [numpy_helper.from_array(np.repeat(b, prod(kernel)), prefix + "bias") for b in bias]
    nodes: list[onnx.NodeProto] = []

    def emit(op: str, *inputs: str, output: str | None = None, **attrs) -> str:
        output = output or f"{prefix}{len(nodes)}"
        nodes.append(helper.make_node(op, inputs, [output], name=f"{prefix}{len(nodes)}", **attrs))
        return output

    def constant(values: list[int]) -> str:
        return emit(
            "Constant", value=helper.make_tensor("", TensorProto.INT64, [len(values)], values)
        )

    taps = emit("Conv", node.input[0], *(t.name for t in tensors), kernel_shape=[1] * rank)
    batch = emit("Shape", node.input[0], end=1)
    spatial = emit("Shape", node.input[0], start=2)
    split = emit(
        "Reshape", taps, emit("Concat", batch, constant([channels, *kernel]), spatial, axis=0)
    )
    # [N, C, k..., d...] -> [N, C, d0, k0, d1, k1, ...]: each tap follows its input voxel.
    interleaved = [
        axis for pair in zip(range(2 + rank, 2 + 2 * rank), range(2, 2 + rank)) for axis in pair
    ]
    moved = emit("Transpose", split, perm=[0, 1, *interleaved])
    shape = emit(
        "Concat", batch, constant([channels]), emit("Mul", spatial, constant(kernel)), axis=0
    )
    emit("Reshape", moved, shape, output=node.output[0])
    return nodes, tensors


def _lower_conv_transpose(model: onnx.ModelProto) -> None:
    """Replace ConvTranspose with kernel equal to stride by a pointwise Conv and depth-to-space.

    Without padding, dilation or groups each output voxel receives exactly one kernel tap,
    ``y[n, o, s*i + k] = b[o] + sum_c x[n, c, i] * w[c, o, k]``. A 1x1 Conv to
    ``C_out * prod(stride)`` channels computes these sums; Reshape and Transpose place
    the taps. ORT's WebGPU provider registers ConvTranspose only before opset 22.
    Initializers that are also graph inputs may be overridden at run time, so
    their values are not constants.
    """
    overridable = {value.name for value in model.graph.input}
    constants = {
        tensor.name: tensor for tensor in model.graph.initializer if tensor.name not in overridable
    }
    names = _tensor_names(model)
    nodes, replaced = [], set()
    for index, node in enumerate(model.graph.node):
        if node.op_type != "ConvTranspose" or node.domain not in ("", "ai.onnx"):
            nodes.append(node)
            continue
        prefix = _unique_prefix(names, f"_conv_transpose_{index}/")
        replacement, tensors = _conv_transpose_nodes(node, constants, prefix)
        nodes.extend(replacement)
        model.graph.initializer.extend(tensors)
        replaced.update(name for name in node.input[1:] if name)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # The rearranged copies replace the original weights unless the graph still reads them.
    for name in replaced - _referenced_names(model.graph):
        model.graph.initializer.remove(constants[name])


def _referenced_names(graph: onnx.GraphProto) -> set[str]:
    """Return the names a graph's outputs and nodes read, including in nested subgraphs."""
    names = {value.name for value in graph.output}
    for node in graph.node:
        names.update(node.input)
        for attribute in node.attribute:
            for subgraph in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                names |= _referenced_names(subgraph)
    return names
