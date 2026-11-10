"""Prepare a shipped ray-patch graph for the native and browser GPU paths.

Changes are held in memory. The trained artifact is never overwritten.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from math import prod
from typing import Any, Final

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET: Final[int] = 24
_INTEGERS: Final = frozenset({TensorProto.INT32, TensorProto.INT64})
# Returns the nodes that replace a node, or None to keep it.
Lowering = Callable[[onnx.NodeProto, str], list[onnx.NodeProto] | None]


def prepare_graph(model: onnx.ModelProto, dimensions: Mapping[str, int]) -> bytes:
    """Convert to ``OPSET``, fix named dimensions, infer shapes and lower four operators.

    GroupNormalization gets accurate statistics. ConvTranspose, MaxPool and integer
    reductions of booleans have no WebGPU kernel at ``OPSET``. Named dimensions absent
    from ``dimensions`` remain dynamic.
    """
    model = onnx.version_converter.convert_version(model, OPSET)
    for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param in dimensions:
                dim.dim_value = dimensions[dim.dim_param]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    _lower_boolean_reductions(model)
    _lower_group_norm(model, OPSET)
    _lower_conv_transpose(model)
    _lower_max_pool(model)
    # Replaced operator intermediates may have stale inferred dimensions.
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    return model.SerializeToString()


class _Nodes:
    """The single-output nodes that replace one node, named under its unique prefix."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.nodes: list[onnx.NodeProto] = []

    def emit(self, op: str, *inputs: str, output: str | None = None, **attributes: Any) -> str:
        name = f"{self.prefix}{len(self.nodes)}"
        output = output or name
        self.nodes.append(helper.make_node(op, inputs, [output], name=name, **attributes))
        return output

    def constant(self, values: list[int] | list[float], dtype: int = TensorProto.INT64) -> str:
        return self.emit("Constant", value=helper.make_tensor("", dtype, [len(values)], values))


def _replace_nodes(
    model: onnx.ModelProto, operators: Set[str], label: str, lower: Lowering
) -> None:
    names = _tensor_names(model)
    nodes = []
    for index, node in enumerate(model.graph.node):
        replacement = None
        if node.op_type in operators and node.domain in ("", "ai.onnx"):
            replacement = lower(node, _unique_prefix(names, f"_{label}_{index}/"))
        nodes.extend([node] if replacement is None else replacement)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def _attributes(node: onnx.NodeProto) -> dict[str, Any]:
    return {value.name: helper.get_attribute_value(value) for value in node.attribute}


def _element_types(model: onnx.ModelProto) -> dict[str, int]:
    return {
        value.name: value.type.tensor_type.elem_type
        for value in [*model.graph.input, *model.graph.value_info]
    }


def _lower_boolean_reductions(model: onnx.ModelProto) -> None:
    """Reduce booleans in FP32 instead of an integer type.

    Exporters write ``all`` and ``any`` as ReduceMin and ReduceMax over an integer
    Cast of the booleans. The WebGPU provider reduces no INT64 tensor. Zero and one
    are exact in FP32, so the reduction reads an FP32 Cast and its result is cast back.
    """
    types = _element_types(model)
    casts = {node.output[0]: node for node in model.graph.node if node.op_type == "Cast"}

    def lower(node: onnx.NodeProto, prefix: str) -> list[onnx.NodeProto] | None:
        cast = casts.get(node.input[0])
        integer = types.get(node.input[0])
        if cast is None or integer not in _INTEGERS or types.get(cast.input[0]) != TensorProto.BOOL:
            return None
        nodes = _Nodes(prefix)
        values = nodes.emit("Cast", cast.input[0], to=TensorProto.FLOAT)
        reduced = nodes.emit(node.op_type, values, *node.input[1:], **_attributes(node))
        nodes.emit("Cast", reduced, output=node.output[0], to=integer)
        return nodes.nodes

    _replace_nodes(model, {"ReduceMin", "ReduceMax"}, "boolean_reduction", lower)
    read = _referenced_names(model.graph)
    for name, cast in casts.items():
        if name not in read:
            model.graph.node.remove(cast)


def _axiswise_mean(nodes: _Nodes, values: str, rank: int) -> str:
    # Small reductions, from the last spatial axis through channels per group,
    # match the centered FP32 checkpoint export without one long accumulation.
    for axis in range(rank - 1, 1, -1):
        values = nodes.emit("ReduceMean", values, nodes.constant([axis]), keepdims=1)
    return values


def _group_norm_nodes(
    node: onnx.NodeProto, tensor: onnx.TypeProto.Tensor, prefix: str
) -> list[onnx.NodeProto]:
    attributes = _attributes(node)
    dimensions = tensor.shape.dim
    channels = dimensions[1].dim_value if len(dimensions) >= 2 else 0
    groups = int(attributes.get("num_groups", 0))
    if groups <= 0 or channels <= 0 or channels % groups:
        raise ValueError("GroupNormalization lowering requires known channels divisible by groups")
    if attributes.get("stash_type", TensorProto.FLOAT) != TensorProto.FLOAT:
        raise ValueError("GroupNormalization lowering requires FP32 statistics")
    nodes = _Nodes(prefix)
    emit, constant = nodes.emit, nodes.constant
    input_shape = emit("Shape", node.input[0])
    batch = emit("Gather", input_shape, constant([0]), axis=0)
    spatial = emit("Gather", input_shape, constant(list(range(2, len(dimensions)))), axis=0)
    grouped_shape = emit("Concat", batch, constant([groups, channels // groups]), spatial, axis=0)
    fp32 = emit("Cast", node.input[0], to=TensorProto.FLOAT)
    grouped = emit("Reshape", fp32, grouped_shape)
    mean = _axiswise_mean(nodes, grouped, len(dimensions) + 1)
    centered = emit("Sub", grouped, mean)
    variance = _axiswise_mean(nodes, emit("Mul", centered, centered), len(dimensions) + 1)
    epsilon = constant([float(attributes.get("epsilon", 1e-5))], TensorProto.FLOAT)
    deviation = emit("Sqrt", emit("Add", variance, epsilon))
    inverse = emit("Reciprocal", deviation)
    normalized = emit("Reshape", emit("Mul", centered, inverse), input_shape)
    affine_shape = constant([1, channels] + [1] * (len(dimensions) - 2))
    scale = emit("Reshape", emit("Cast", node.input[1], to=TensorProto.FLOAT), affine_shape)
    bias = emit("Reshape", emit("Cast", node.input[2], to=TensorProto.FLOAT), affine_shape)
    affine = emit("Add", emit("Mul", normalized, scale), bias)
    emit("Cast", affine, output=node.output[0], to=tensor.elem_type)
    return nodes.nodes


def _lower_group_norm(model: onnx.ModelProto, opset: int) -> None:
    """Use centered, axiswise FP32 statistics with unchanged affine parameters.

    The standard GroupNormalization/InstanceNormalization CPU kernels can lose
    accuracy on long spatial reductions. Native and browser paths use these
    same standard ONNX operations. No training framework is needed at runtime.
    """
    if opset < 21:
        raise ValueError("GroupNormalization lowering requires per-channel affine opset 21+")
    types = {
        value.name: value.type.tensor_type
        for value in [*model.graph.input, *model.graph.value_info]
    }
    _replace_nodes(
        model,
        {"GroupNormalization"},
        "group_norm",
        lambda node, prefix: _group_norm_nodes(node, types[node.input[0]], prefix),
    )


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
    attributes = _attributes(node)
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
    nodes = _Nodes(prefix)
    emit, constant = nodes.emit, nodes.constant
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
    return nodes.nodes, tensors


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
    replaced: set[str] = set()

    def lower(node: onnx.NodeProto, prefix: str) -> list[onnx.NodeProto]:
        nodes, tensors = _conv_transpose_nodes(node, constants, prefix)
        model.graph.initializer.extend(tensors)
        replaced.update(name for name in node.input[1:] if name)
        return nodes

    _replace_nodes(model, {"ConvTranspose"}, "conv_transpose", lower)
    # The rearranged copies replace the original weights unless the graph still reads them.
    for name in replaced - _referenced_names(model.graph):
        model.graph.initializer.remove(constants[name])


def _max_pool_nodes(node: onnx.NodeProto, prefix: str) -> list[onnx.NodeProto]:
    attributes = _attributes(node)
    kernel = list(attributes["kernel_shape"])
    rank = len(kernel)
    if (
        attributes.get("auto_pad", b"NOTSET") != b"NOTSET"
        or len(node.output) != 1
        or list(attributes.get("strides", [1] * rank)) != kernel
        or any(attributes.get("pads", [0] * 2 * rank))
        or list(attributes.get("dilations", [1] * rank)) != [1] * rank
        or attributes.get("ceil_mode", 0)
    ):
        raise ValueError(
            f"MaxPool {node.name!r} is supported only with kernel equal to stride and "
            "no padding, dilation, ceiling or indices"
        )
    nodes = _Nodes(prefix)
    emit, constant = nodes.emit, nodes.constant
    data = node.input[0]
    windows = emit("Div", emit("Shape", data, start=2), constant(kernel))
    # Floor division ignores the voxels after the last whole window.
    covered = emit(
        "Slice",
        data,
        constant([0] * rank),
        emit("Mul", windows, constant(kernel)),
        constant(list(range(2, 2 + rank))),
    )
    pairs = emit(
        "Concat",
        emit("Unsqueeze", windows, constant([1])),
        emit("Constant", value=helper.make_tensor("", TensorProto.INT64, [rank, 1], kernel)),
        axis=1,
    )
    # [N, C, w0, k0, w1, k1, ...]: each window's voxels lie along its own axis.
    shape = emit(
        "Concat", emit("Shape", data, end=2), emit("Reshape", pairs, constant([-1])), axis=0
    )
    emit(
        "ReduceMax",
        emit("Reshape", covered, shape),
        constant(list(range(3, 3 + 2 * rank, 2))),
        output=node.output[0],
        keepdims=0,
    )
    return nodes.nodes


def _lower_max_pool(model: onnx.ModelProto) -> None:
    """Replace MaxPool with kernel equal to stride by a Reshape and one ReduceMax.

    Without padding or dilation the windows partition the input, so each becomes
    its own axes and their maximum is the pooled value, bit for bit. ORT's WebGPU
    provider registers no MaxPool kernel at ``OPSET``.
    """
    _replace_nodes(model, {"MaxPool"}, "max_pool", _max_pool_nodes)


def _referenced_names(graph: onnx.GraphProto) -> set[str]:
    """Return the names a graph's outputs and nodes read, including in nested subgraphs."""
    names = {value.name for value in graph.output}
    for node in graph.node:
        names.update(node.input)
        for attribute in node.attribute:
            for subgraph in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                names |= _referenced_names(subgraph)
    return names
