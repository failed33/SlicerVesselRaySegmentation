"""Graph preparation's lowerings equal ONNX Runtime's CPU operators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.graph_preparation import OPSET, prepare_graph


def conv_transpose_model(
    data_shape: tuple[int, ...],
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    weight_input: bool = False,
    **attributes: Any,
) -> onnx.ModelProto:
    tensor = helper.np_dtype_to_tensor_dtype(weight.dtype)
    initializers = [numpy_helper.from_array(weight, "weight")]
    inputs = [helper.make_tensor_value_info("x", tensor, ["batch", *data_shape[1:]])]
    if weight_input:
        inputs.append(helper.make_tensor_value_info("weight", tensor, weight.shape))
        initializers.clear()
    names = ["x", "weight"]
    if bias is not None:
        initializers.append(numpy_helper.from_array(bias, "bias"))
        names.append("bias")
    graph = helper.make_graph(
        [helper.make_node("ConvTranspose", names, ["y"], name="up", **attributes)],
        "conv_transpose",
        inputs,
        [helper.make_value_info("y", onnx.TypeProto())],
        initializers,
    )
    opsets = [helper.make_opsetid("", OPSET)]
    model = helper.make_model(
        graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
    )
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def run(model: bytes, data: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    (result,) = session.run(None, {"x": data})
    assert isinstance(result, np.ndarray)
    return result


@pytest.mark.parametrize(
    ("data_shape", "kernel", "dtype", "with_bias"),
    [
        ((1, 8, 3, 4, 5), (2, 2, 2), np.float32, True),
        ((2, 12, 6, 6, 6), (2, 2, 2), np.float32, True),
        ((1, 5, 3, 4, 5), (1, 2, 3), np.float32, False),
        ((1, 6, 3, 4, 5), (2, 2, 2), np.float16, True),
        ((3, 4, 7), (3,), np.float32, True),
    ],
)
def test_lowered_conv_transpose_equals_cpu_conv_transpose(data_shape, kernel, dtype, with_bias):
    rng = np.random.default_rng(len(data_shape) * sum(kernel))
    channels = 4
    weight = rng.standard_normal((data_shape[1], channels, *kernel)).astype(dtype)
    bias = rng.standard_normal(channels).astype(dtype) if with_bias else None
    data = rng.standard_normal(data_shape).astype(dtype)
    model = conv_transpose_model(data_shape, weight, bias, strides=list(kernel))
    prepared = prepare_graph(model, {})
    lowered = onnx.load_from_string(prepared)
    assert "ConvTranspose" not in {node.op_type for node in lowered.graph.node}
    # The rearranged copies replace the original weight and bias.
    assert {tensor.name for tensor in lowered.graph.initializer}.isdisjoint({"weight", "bias"})
    expected = run(model.SerializeToString(), data)
    actual = run(prepared, data)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    if dtype is np.float32:
        np.testing.assert_array_equal(actual, expected)
    else:
        # Half-precision kernels accumulate in a provider-specific order.
        tolerance = 8 * np.spacing(np.abs(expected).max())
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def read_by_node(graph: onnx.GraphProto, weight: onnx.ValueInfoProto) -> None:
    graph.node.append(helper.make_node("Identity", ["weight"], ["weight_copy"]))
    graph.output.append(helper.make_value_info("weight_copy", weight.type))


def read_as_graph_output(graph: onnx.GraphProto, weight: onnx.ValueInfoProto) -> None:
    graph.output.append(weight)


def read_by_subgraph(graph: onnx.GraphProto, weight: onnx.ValueInfoProto) -> None:
    def branch(name: str) -> onnx.GraphProto:
        identity = helper.make_node("Identity", ["weight"], [name])
        return helper.make_graph([identity], name, [], [helper.make_value_info(name, weight.type)])

    graph.input.append(helper.make_tensor_value_info("condition", onnx.TensorProto.BOOL, []))
    graph.node.append(
        helper.make_node(
            "If",
            ["condition"],
            ["weight_copy"],
            then_branch=branch("then"),
            else_branch=branch("else"),
        )
    )
    graph.output.append(helper.make_value_info("weight_copy", weight.type))


@pytest.mark.parametrize("read", [read_by_node, read_as_graph_output, read_by_subgraph])
def test_shared_weights_remain_for_their_other_users(read):
    weight = np.arange(4 * 4 * 8, dtype=np.float32).reshape(4, 4, 2, 2, 2)
    model = conv_transpose_model((1, 4, 2, 3, 2), weight, None, strides=[2, 2, 2])
    read(model.graph, helper.make_tensor_value_info("weight", onnx.TensorProto.FLOAT, weight.shape))
    lowered = onnx.load_from_string(prepare_graph(model, {}))
    assert "weight" in {tensor.name for tensor in lowered.graph.initializer}
    session = ort.InferenceSession(lowered.SerializeToString(), providers=["CPUExecutionProvider"])
    inputs = {"x": np.zeros((1, 4, 2, 3, 2), np.float32), "condition": np.array(True)}
    names = {value.name for value in session.get_inputs()}
    _, shared = session.run(None, {name: inputs[name] for name in names})
    assert isinstance(shared, np.ndarray)
    np.testing.assert_array_equal(shared, weight)


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_overridable_conv_transpose_parameters_fail_explicitly(parameter):
    # A graph input of the same name lets the caller override the initializer.
    weight = np.ones((4, 2, 2, 2, 2), np.float32)
    model = conv_transpose_model((1, 4, 2, 3, 4), weight, np.ones(2, np.float32), strides=[2] * 3)
    initializer = next(tensor for tensor in model.graph.initializer if tensor.name == parameter)
    model.graph.input.append(
        helper.make_tensor_value_info(parameter, initializer.data_type, initializer.dims)
    )
    with pytest.raises(ValueError, match="not graph inputs"):
        prepare_graph(model, {})


@pytest.mark.parametrize(
    "change",
    [
        {"strides": [1, 1, 1]},
        {"strides": [2, 2, 2], "pads": [1, 0, 0, 0, 0, 0]},
        {"strides": [2, 2, 2], "output_padding": [1, 0, 0]},
        {"strides": [2, 2, 2], "dilations": [2, 1, 1]},
        {"strides": [2, 2, 2], "group": 2},
        {"strides": [2, 2, 2], "auto_pad": "SAME_UPPER"},
        {"strides": [2, 2, 2], "output_shape": [4, 6, 8]},
    ],
)
def test_other_conv_transpose_forms_fail_explicitly(change):
    weight = np.ones((4, 2, 2, 2, 2), np.float32)
    model = conv_transpose_model((1, 4, 2, 3, 4), weight, None, **change)
    with pytest.raises(ValueError, match="kernel equal to stride"):
        prepare_graph(model, {})


def test_conv_transpose_weights_must_be_initializers():
    weight = np.ones((4, 2, 2, 2, 2), np.float32)
    model = conv_transpose_model((1, 4, 2, 3, 4), weight, None, weight_input=True, strides=[2] * 3)
    with pytest.raises(ValueError, match="initializer weights"):
        prepare_graph(model, {})


def single_input_model(
    nodes: list[onnx.NodeProto], data: np.ndarray, initializers: Sequence[onnx.TensorProto] = ()
) -> onnx.ModelProto:
    """A graph that maps input ``x``, with a dynamic batch, to output ``y``."""
    tensor = helper.np_dtype_to_tensor_dtype(data.dtype)
    graph = helper.make_graph(
        nodes,
        "lowering",
        [helper.make_tensor_value_info("x", tensor, ["batch", *data.shape[1:]])],
        [helper.make_value_info("y", onnx.TypeProto())],
        initializers,
    )
    opsets = [helper.make_opsetid("", OPSET)]
    model = helper.make_model(
        graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
    )
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def operators(prepared: bytes) -> list[str]:
    return [node.op_type for node in onnx.load_from_string(prepared).graph.node]


@pytest.mark.parametrize(
    ("data_shape", "kernel", "dtype"),
    [
        ((1, 12, 6, 8, 4), (2, 2, 2), np.float32),
        # Floor division ignores the last voxel of an odd axis.
        ((2, 3, 5, 6, 7), (2, 2, 2), np.float32),
        ((1, 3, 7, 6, 9), (3, 1, 2), np.float16),
        ((1, 4, 9, 5), (2, 2), np.float32),
        ((3, 4, 7), (3,), np.float32),
    ],
)
def test_lowered_max_pool_equals_cpu_max_pool(data_shape, kernel, dtype):
    data = np.random.default_rng(sum(data_shape)).standard_normal(data_shape).astype(dtype)
    pool = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=kernel, strides=kernel)
    model = single_input_model([pool], data)
    prepared = prepare_graph(model, {})
    assert "MaxPool" not in operators(prepared)
    expected = run(model.SerializeToString(), data)
    actual = run(prepared, data)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "change",
    [
        {"strides": [1, 1, 1]},
        {"pads": [1, 0, 0, 0, 0, 0]},
        {"dilations": [2, 1, 1]},
        {"ceil_mode": 1},
        {"auto_pad": "SAME_UPPER"},
    ],
)
def test_other_max_pool_forms_fail_explicitly(change):
    attributes = {"kernel_shape": [2, 2, 2], "strides": [2, 2, 2]} | change
    pool = helper.make_node("MaxPool", ["x"], ["y"], name="pool", **attributes)
    model = single_input_model([pool], np.ones((1, 2, 4, 4, 4), np.float32))
    with pytest.raises(ValueError, match="kernel equal to stride"):
        prepare_graph(model, {})


def boolean_reduction_model(data: np.ndarray, integer: int) -> onnx.ModelProto:
    """``all`` over channels and ``any`` over samples, as exporters cast and reduce them."""
    axis = numpy_helper.from_array(np.array([1]), "axis")
    return single_input_model(
        [
            helper.make_node("Greater", ["x", "zero"], ["positive"]),
            helper.make_node("Cast", ["positive"], ["positive_int"], to=integer),
            helper.make_node("ReduceMin", ["positive_int", "axis"], ["all_int"], keepdims=0),
            helper.make_node("Cast", ["all_int"], ["all"], to=TensorProto.BOOL),
            helper.make_node("Cast", ["all"], ["any_input"], to=integer),
            helper.make_node("ReduceMax", ["any_input", "axis"], ["any_int"], keepdims=1),
            helper.make_node("Mul", ["any_int", "any_input"], ["y"]),
        ],
        data,
        [axis, numpy_helper.from_array(np.zeros((), np.float32), "zero")],
    )


@pytest.mark.parametrize("integer", [TensorProto.INT64, TensorProto.INT32])
def test_boolean_reductions_run_in_fp32_with_their_integer_results(integer):
    rng = np.random.default_rng(integer)
    data = rng.standard_normal((6, 3, 5)).astype(np.float32)
    data[2] = -1.0
    model = boolean_reduction_model(data, integer)
    prepared = prepare_graph(model, {})
    lowered = onnx.load_from_string(prepared)
    produced = {name: node for node in lowered.graph.node for name in node.output}
    for node in lowered.graph.node:
        if node.op_type in ("ReduceMin", "ReduceMax"):
            (target,) = (a.i for a in produced[node.input[0]].attribute if a.name == "to")
            assert target == TensorProto.FLOAT
    # The integer Cast that fed only the ``all`` reduction is gone; the other is still read.
    assert "positive_int" not in produced
    assert "any_input" in produced
    expected = run(model.SerializeToString(), data)
    actual = run(prepared, data)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert expected.any() and not expected.all()
    assert prepare_graph(lowered, {}) == prepared


def test_integer_reductions_of_other_values_stay_integer():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    model = single_input_model(
        [
            helper.make_node("Cast", ["x"], ["integers"], to=TensorProto.INT64),
            helper.make_node("ReduceMax", ["integers", "axis"], ["y"], keepdims=0),
        ],
        data,
        [numpy_helper.from_array(np.array([1]), "axis")],
    )
    assert operators(prepare_graph(model, {})) == ["Cast", "ReduceMax"]
