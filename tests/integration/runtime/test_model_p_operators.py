"""ModelP's operator patterns on the device providers that will serve it.

Each synthetic graph holds one pattern of the ModelP mask path at the shipped opset;
the CPU provider computes the reference. Dawn runs when DAWN_ORT_NATIVE_ASSETS names
a native asset set; CUDA runs when NVIDIA CUDA Python finds a device. Both use the
production session policy, disable CPU fallback and require every node on the device.
"""

from __future__ import annotations

import itertools
import os
import re
import sys
import traceback
import unittest
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import partial, reduce
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnxruntime as ort
from cuda_ort import cuda_device_available, initialize_cuda
from cuda_ort.host import CudaHost
from dawn_ort import DawnHost, DeviceTensor, GpuSession
from dawn_ort.host import Buffer
from dawn_ort.platforms import platform_config
from model_o_inference.cuda_runtime import create_cuda_session
from model_o_inference.graph import DAWN_PROVIDER_OPTIONS
from numpy.typing import ArrayLike
from onnx import TensorProto, helper, numpy_helper
from ray_patch_inference.graph_preparation import OPSET, prepare_graph

_ASSETS = os.environ.get("DAWN_ORT_NATIVE_ASSETS")
_WEBGPU, _CUDA = "WebGpuExecutionProvider", "CUDAExecutionProvider"
# Device float results against the CPU provider; integer and bool results are exact.
_RTOL, _ATOL = 1e-4, 1e-5
# Patterns a provider does not support, with the observed failure. All others are
# required. A listed pattern that starts to pass fails too, so support changes surface.
# With CPU fallback disabled, ORT rejects these sessions ("assigned to the default CPU
# EP, but fallback to CPU EP has been explicitly disabled"); a diagnostic session
# with fallback names the nodes. Observed on Metal; the provider registers no kernel
# for them ("webgpu kernel not found in registries"): GridSample only as 4D before
# opset 20, ConvTranspose only before opset 22, IsNaN, IsInf and Or not at all.
# Production ships the Gather trilinear form, the comparison finite guard and the
# ConvTranspose lowering of graph preparation instead.
KNOWN_UNSUPPORTED: Mapping[str, Mapping[str, str]] = {
    _WEBGPU: {
        "grid_sample": "[('CPUExecutionProvider', 'GridSample')]",
        "conv_transpose3d_unprepared": "[('CPUExecutionProvider', 'ConvTranspose')]",
        "moe_finite_guard_isnan": "[('CPUExecutionProvider', 'IsInf'), "
        "('CPUExecutionProvider', 'IsNaN'), ('CPUExecutionProvider', 'Or')]",
    },
    _CUDA: {},
}

Arrays = Mapping[str, np.ndarray]
Runner = Callable[[bytes, Arrays, Arrays], dict[str, np.ndarray]]


class _Graph:
    """Emit single-output nodes and initializers of one pattern graph."""

    def __init__(self, **inputs: np.ndarray) -> None:
        self.inputs = inputs
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def __call__(self, op: str, *inputs: str, **attributes: Any) -> str:
        output = f"{op}_{len(self.nodes)}"
        self.nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    def constant(self, value: ArrayLike) -> str:
        name = f"constant_{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def model(self, *outputs: str, prepare: bool = True) -> bytes:
        """Infer output types and prepare the graph as production prepares exports.

        ``prepare=False`` keeps operators that preparation lowers, to record their support.
        """
        graph = helper.make_graph(
            self.nodes,
            "model_p_pattern",
            [
                helper.make_tensor_value_info(
                    name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
                )
                for name, value in self.inputs.items()
            ],
            [helper.make_value_info(name, onnx.TypeProto()) for name in outputs],
            self.initializers,
        )
        opsets = [helper.make_opsetid("", OPSET)]
        # The newest IR version of the installed onnx can exceed the pinned runtime's.
        ir_version = helper.find_min_ir_version_for(opsets)
        model = onnx.shape_inference.infer_shapes(
            helper.make_model(graph, opset_imports=opsets, ir_version=ir_version), strict_mode=True
        )
        return prepare_graph(model, {}) if prepare else model.SerializeToString()


@dataclass(frozen=True)
class Pattern:
    model: bytes
    inputs: Arrays
    # The CPU reference graph, when it is not the pattern itself.
    reference: bytes | None = None


def _grid_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    # About a third of the points lie outside [-1, 1] in at least one axis.
    return {
        "features": rng.standard_normal((1, 8, 6, 7, 5), np.float32),
        "grid": rng.uniform(-1.3, 1.3, (1, 16, 12, 1, 3)).astype(np.float32),
    }


def grid_sample() -> Pattern:
    g = _Graph(**_grid_inputs())
    sampled = g(
        "GridSample", "features", "grid", mode="linear", align_corners=0, padding_mode="zeros"
    )
    return Pattern(g.model(sampled), g.inputs)


def gather_trilinear() -> Pattern:
    """GridSample's sampling as eight Gather corner lookups with trilinear weights."""
    inputs = _grid_inputs()
    _, channels, *spatial = inputs["features"].shape
    g = _Graph(**inputs)
    # Grid components are x, y, z over W, H, D; align_corners=0 maps ±1 to voxel edges.
    size = np.array(spatial[::-1])
    points = g("Reshape", "grid", g.constant([-1, 3]))
    shifted = g("Add", points, g.constant(np.float32(1)))
    voxel = g(
        "Sub",
        g("Mul", shifted, g.constant(size.astype(np.float32) / 2)),
        g.constant(np.float32(0.5)),
    )
    lower = g("Floor", voxel)
    upper_weight = g("Sub", voxel, lower)
    lower_weight = g("Sub", g.constant(np.float32(1)), upper_weight)
    lower_index = g("Cast", lower, to=TensorProto.INT64)
    strides = g.constant(np.array([1, spatial[2], spatial[1] * spatial[2]]))
    flat = g("Reshape", "features", g.constant([1, channels, -1]))
    corners = []
    for corner in itertools.product((0, 1), repeat=3):
        index = g("Add", lower_index, g.constant(np.array(corner)))
        inside = g(
            "And",
            g("GreaterOrEqual", index, g.constant(0)),
            g("Less", index, g.constant(size)),
        )
        axis_weights = g("Where", g.constant(np.array(corner, bool)), upper_weight, lower_weight)
        # Corners outside the volume contribute zero, as GridSample's zero padding.
        weights = g("Mul", axis_weights, g("Cast", inside, to=TensorProto.FLOAT))
        weight = g("ReduceProd", weights, g.constant([1]), keepdims=0)
        offsets = g("Mul", g("Where", inside, index, g.constant(0)), strides)
        offset = g("ReduceSum", offsets, g.constant([1]), keepdims=0)
        corners.append(g("Mul", g("Gather", flat, offset, axis=2), weight))
    # Chained Add, as torch exports a sum of terms; WebGPU has no Sum kernel.
    sampled = reduce(partial(g, "Add"), corners)
    sampled_shape = g.constant([1, channels, *inputs["grid"].shape[1:-1]])
    output = g("Reshape", sampled, sampled_shape)
    return Pattern(g.model(output), inputs, reference=grid_sample().model)


def channel_layer_norm() -> Pattern:
    """The context encoder's ``LayerNorm(values.movedim(1, -1)).movedim(-1, 1)``."""
    rng = np.random.default_rng(2)
    g = _Graph(values=rng.standard_normal((1, 16, 4, 5, 6), np.float32))
    scale = g.constant(rng.uniform(0.5, 1.5, 16).astype(np.float32))
    bias = g.constant(rng.standard_normal(16, np.float32))
    last = g("Transpose", "values", perm=[0, 2, 3, 4, 1])
    normalized = g("LayerNormalization", last, scale, bias, axis=-1, epsilon=1e-5)
    return Pattern(g.model(g("Transpose", normalized, perm=[0, 4, 1, 2, 3])), g.inputs)


def convolution(
    op: str,
    shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    prepare: bool = True,
    **attributes: Any,
) -> Pattern:
    rng = np.random.default_rng(3)
    g = _Graph(x=rng.standard_normal(shape, np.float32))
    outputs = weight_shape[1] if op == "ConvTranspose" else weight_shape[0]
    weight = g.constant(rng.standard_normal(weight_shape, np.float32) / 4)
    output = g(op, "x", weight, g.constant(rng.standard_normal(outputs, np.float32)), **attributes)
    reference = g.model(output, prepare=False) if prepare and op == "ConvTranspose" else None
    return Pattern(g.model(output, prepare=prepare), g.inputs, reference)


def moe_finite_guard(comparison: bool) -> Pattern:
    """Router validity: ``ray_mask & isfinite(hidden).all(dim=1)``, zeroing other samples.

    Exports emit ``|x| <= float32 max``: NaN fails every comparison and infinities
    exceed the bound. IsNaN, IsInf and Or are the raw form.
    """
    rng = np.random.default_rng(4)
    hidden = rng.standard_normal((16, 8, 10), np.float32)
    rays, samples = [0, 3, 7], [2, 5, 9]
    hidden[rays, [1, 0, 4], samples] = np.nan, np.inf, -np.inf
    ray_mask = rng.random((16, 10)) < 0.8
    # Only the guard can zero these unmasked samples.
    ray_mask[rays, samples] = True
    g = _Graph(hidden=hidden, ray_mask=ray_mask)
    if comparison:
        largest = g.constant(np.finfo(np.float32).max)
        finite = g("LessOrEqual", g("Abs", "hidden"), largest)
    else:
        finite = g("Not", g("Or", g("IsNaN", "hidden"), g("IsInf", "hidden")))
    all_finite = g("ReduceMin", g("Cast", finite, to=TensorProto.FLOAT), g.constant([1]))
    mask = g("Unsqueeze", "ray_mask", g.constant([1]))
    valid = g("And", mask, g("Cast", all_finite, to=TensorProto.BOOL))
    reference = moe_finite_guard(comparison=False).model if comparison else None
    return Pattern(
        g.model(g("Where", valid, "hidden", g.constant(np.float32(0)))), g.inputs, reference
    )


def moe_routing() -> Pattern:
    """Top-1 ArgMax routing and the selected expert's Gather and batched rank-3 MatMul."""
    rng = np.random.default_rng(5)
    rays, channels, length, experts, bottleneck = 16, 8, 10, 12, 4
    g = _Graph(hidden=rng.standard_normal((rays, channels, length), np.float32))
    context = g("ReduceMean", "hidden", g.constant([2]), keepdims=0)
    router = g.constant(rng.standard_normal((channels, experts), np.float32))
    bias = g.constant(rng.standard_normal(experts, np.float32))
    selected = g("ArgMax", g("Add", g("MatMul", context, router), bias), axis=-1, keepdims=0)
    down = rng.standard_normal((experts, bottleneck, channels), np.float32)
    expert = g("Gather", g.constant(down), selected, axis=0)
    return Pattern(g.model(selected, g("MatMul", expert, "hidden")), g.inputs)


def scatter(reduction: str, initial: float) -> Pattern:
    """Deposit samples with duplicate indices into rows + 1 rows; the last is the sink."""
    rng = np.random.default_rng(6)
    rows, samples, hidden = 512, 2048, 16
    indices = rng.integers(0, rows, samples)
    indices[rng.random(samples) < 0.1] = rows
    g = _Graph(updates=rng.standard_normal((samples, hidden), np.float32), indices=indices)
    target = g.constant(np.full((rows + 1, hidden), initial, np.float32))
    expanded = g(
        "Expand", g("Unsqueeze", "indices", g.constant([1])), g.constant([samples, hidden])
    )
    deposited = g("ScatterElements", target, expanded, "updates", axis=0, reduction=reduction)
    kept = g("Slice", deposited, g.constant([0]), g.constant([rows]), g.constant([0]))
    return Pattern(g.model(kept), g.inputs)


def masked_statistics() -> Pattern:
    """Router context: masked mean, max and valid fraction, concatenated, Sigmoid."""
    rng = np.random.default_rng(7)
    g = _Graph(
        hidden=rng.standard_normal((16, 48, 24), np.float32),
        ray_mask=rng.random((16, 24)) < 0.7,
    )
    mask = g("Unsqueeze", "ray_mask", g.constant([1]))
    samples = g.constant([2])
    zero = g("Where", mask, "hidden", g.constant(np.float32(0)))
    lowest = g("Where", mask, "hidden", g.constant(np.finfo(np.float32).min))
    mean = g("ReduceMean", zero, samples, keepdims=0)
    maximum = g("ReduceMax", lowest, samples, keepdims=0)
    fraction = g("ReduceMean", g("Cast", "ray_mask", to=TensorProto.FLOAT), g.constant([1]))
    return Pattern(g.model(g("Sigmoid", g("Concat", mean, maximum, fraction, axis=1))), g.inputs)


def deposit_features() -> Pattern:
    """rho input: Where(count > 0, max, 0), Log(1 + count), Concat and the count gate."""
    rng = np.random.default_rng(8)
    rows, hidden = 512, 16
    counts = rng.integers(0, 4, rows).astype(np.float32)
    maximum = rng.standard_normal((rows, hidden), np.float32)
    maximum[counts == 0] = -np.inf
    g = _Graph(sums=rng.standard_normal((rows, hidden), np.float32), maximum=maximum, counts=counts)
    one, zero = g.constant(np.float32(1)), g.constant(np.float32(0))
    column = g("Unsqueeze", "counts", g.constant([1]))
    occupied = g("Greater", column, zero)
    features = g(
        "Concat",
        "sums",
        g("Where", occupied, "maximum", zero),
        g("Log", g("Add", column, one)),
        axis=1,
    )
    return Pattern(g.model(g("Mul", g("Sigmoid", features), g("Min", column, one))), g.inputs)


def casts() -> Pattern:
    """Voxel indices to uint32 and back, masks and indices to float, bool and int64."""
    rng = np.random.default_rng(9)
    indices = rng.integers(0, 48**3, (16, 24))
    # Off-patch samples carry -1, which wraps to the largest uint32.
    indices[:, -4:] = -1
    g = _Graph(voxel_indices=indices, ray_mask=rng.random((16, 24)) < 0.7)
    unsigned = g("Cast", "voxel_indices", to=TensorProto.UINT32)
    mask = g("Cast", "ray_mask", to=TensorProto.FLOAT)
    return Pattern(
        g.model(
            unsigned,
            g("Cast", unsigned, to=TensorProto.INT64),
            g("Cast", unsigned, to=TensorProto.FLOAT),
            g("Cast", "ray_mask", to=TensorProto.UINT32),
            g("Cast", "ray_mask", to=TensorProto.INT64),
            g("Cast", mask, to=TensorProto.BOOL),
        ),
        g.inputs,
    )


PATTERNS: Mapping[str, Callable[[], Pattern]] = {
    "grid_sample": grid_sample,
    "gather_trilinear": gather_trilinear,
    "channel_layer_norm": channel_layer_norm,
    "conv3d_stride2": partial(
        convolution, "Conv", (1, 8, 7, 6, 5), (16, 8, 3, 3, 3), strides=[2] * 3, pads=[1] * 6
    ),
    "conv3d_pointwise": partial(convolution, "Conv", (1, 16, 4, 5, 6), (8, 16, 1, 1, 1)),
    "conv1d_kernel5": partial(convolution, "Conv", (6, 8, 24), (16, 8, 5), pads=[2, 2]),
    # Preparation lowers it to a pointwise Conv, Reshape and Transpose.
    "conv_transpose3d": partial(
        convolution, "ConvTranspose", (1, 8, 3, 4, 5), (8, 4, 2, 2, 2), strides=[2] * 3
    ),
    "conv_transpose3d_unprepared": partial(
        convolution,
        "ConvTranspose",
        (1, 8, 3, 4, 5),
        (8, 4, 2, 2, 2),
        prepare=False,
        strides=[2] * 3,
    ),
    "moe_finite_guard": partial(moe_finite_guard, comparison=True),
    "moe_finite_guard_isnan": partial(moe_finite_guard, comparison=False),
    "moe_routing": moe_routing,
    "scatter_add": partial(scatter, "add", 0.0),
    "scatter_max": partial(scatter, "max", -np.inf),
    "masked_statistics": masked_statistics,
    "deposit_features": deposit_features,
    "casts": casts,
}


def _cpu(model: bytes, inputs: Arrays) -> list[np.ndarray]:
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return cast(list[np.ndarray], session.run(None, dict(inputs)))


def expected_outputs(pattern: Pattern) -> dict[str, np.ndarray]:
    names = [output.name for output in onnx.load_from_string(pattern.model).graph.output]
    reference = _cpu(pattern.reference or pattern.model, pattern.inputs)
    return dict(zip(names, reference, strict=True))


def _assert_device_only(session: ort.InferenceSession, provider: str) -> None:
    elsewhere = sorted(
        (group.ep_name, node.op_type)
        for group in session.get_provider_graph_assignment_info()
        if group.ep_name != provider
        for node in group.get_nodes()
    )
    if elsewhere:
        raise AssertionError(f"Nodes outside {provider}: {elsewhere}")


def _fallback_policy(options: ort.SessionOptions, cpu_fallback: bool) -> ort.SessionOptions:
    options.add_session_config_entry("session.disable_cpu_ep_fallback", str(int(not cpu_fallback)))
    return options


def _dawn_session(host: DawnHost, model: bytes, *, cpu_fallback: bool) -> GpuSession:
    """GpuSession's default policy, recording node placement."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    options = _fallback_policy(options, cpu_fallback)
    return GpuSession(host, model, options=options, provider_options=DAWN_PROVIDER_OPTIONS)


def _run_dawn(
    host: DawnHost, model: bytes, inputs: Arrays, expected: Arrays
) -> dict[str, np.ndarray]:
    with ExitStack() as owned:

        def allocate(values: Arrays) -> dict[str, Buffer]:
            buffers = {name: host.empty(value.shape, value.dtype) for name, value in values.items()}
            for buffer in buffers.values():
                owned.callback(buffer.close)
            return buffers

        def tensors(buffers: Mapping[str, Buffer], values: Arrays) -> dict[str, DeviceTensor]:
            return {
                name: DeviceTensor(buffer, values[name].shape, values[name].dtype)
                for name, buffer in buffers.items()
            }

        sources, targets = allocate(inputs), allocate(expected)
        for name, buffer in sources.items():
            host.upload(buffer, inputs[name])
        try:
            session = _dawn_session(host, model, cpu_fallback=False)
        except Exception:
            # Name the nodes the provider leaves to the CPU.
            with closing(_dawn_session(host, model, cpu_fallback=True)) as diagnosis:
                _assert_device_only(diagnosis.native_session, _WEBGPU)
            raise
        owned.callback(session.close)
        _assert_device_only(session.native_session, _WEBGPU)
        session.bind(tensors(sources, inputs), outputs=tensors(targets, expected))
        session.submit()
        return {
            name: host.read(buffer, expected[name].dtype).reshape(expected[name].shape)
            for name, buffer in targets.items()
        }


def _run_cuda(
    host: CudaHost, model: bytes, inputs: Arrays, expected: Arrays
) -> dict[str, np.ndarray]:
    def open_session(cpu_fallback: bool) -> ort.InferenceSession:
        return create_cuda_session(
            host, model, _fallback_policy(ort.SessionOptions(), cpu_fallback)
        )

    try:
        session = open_session(cpu_fallback=False)
    except Exception:
        # Name the nodes the provider leaves to the CPU.
        _assert_device_only(open_session(cpu_fallback=True), _CUDA)
        raise
    _assert_device_only(session, _CUDA)
    outputs = cast(list[np.ndarray], session.run(list(expected), dict(inputs)))
    return dict(zip(expected, outputs, strict=True))


def _released(run: Runner) -> Runner:
    """Release a failed run's ORT objects while their device and provider still exist.

    Releasing them from a retained traceback, including a rejected session's in the
    exception context, after the host or provider library is gone crashes the process.
    """

    def checked(model: bytes, inputs: Arrays, expected: Arrays) -> dict[str, np.ndarray]:
        try:
            return run(model, inputs, expected)
        except Exception as error:
            failure: BaseException | None = error
            while failure is not None:
                traceback.clear_frames(failure.__traceback__)
                failure = failure.__context__
            raise

    return checked


@contextmanager
def dawn_runner(assets: Path) -> Iterator[Runner]:
    """Run patterns on caller-owned buffers of one Dawn device."""
    with ExitStack() as resources:
        library = assets / platform_config(sys.platform).provider_library
        ort.register_execution_provider_library("model_p_operators", str(library))
        resources.callback(ort.unregister_execution_provider_library, "model_p_operators")
        host = DawnHost(assets / "webgpu.py")
        resources.callback(host.close)
        yield _released(partial(_run_dawn, host))


@contextmanager
def cuda_runner() -> Iterator[Runner]:
    """Run patterns with the production CUDA session policy on the host's stream."""
    initialize_cuda()
    with closing(CudaHost()) as host:
        yield _released(partial(_run_cuda, host))


def assert_matches(actual: Arrays, expected: Arrays) -> None:
    for name, value in expected.items():
        if value.dtype.kind == "f":
            np.testing.assert_allclose(actual[name], value, rtol=_RTOL, atol=_ATOL, err_msg=name)
        else:
            np.testing.assert_array_equal(actual[name], value, err_msg=name)


class ModelPOperatorTest(unittest.TestCase):
    def test_replacements_equal_their_reference_on_cpu(self) -> None:
        # Gather trilinear, the comparison finite guard and the lowered ConvTranspose.
        for name, build in PATTERNS.items():
            pattern = build()
            if pattern.reference is None:
                continue
            with self.subTest(pattern=name):
                actual = _cpu(pattern.model, pattern.inputs)
                expected = _cpu(pattern.reference, pattern.inputs)
                for value, reference in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(value, reference, rtol=_RTOL, atol=_ATOL)

    @unittest.skipIf(_ASSETS is None, "Set DAWN_ORT_NATIVE_ASSETS to run Dawn operator acceptance")
    def test_webgpu_provider(self) -> None:
        assert _ASSETS is not None
        with dawn_runner(Path(_ASSETS).resolve()) as run:
            self._accept(_WEBGPU, run)

    @unittest.skipUnless(cuda_device_available(), "No CUDA device")
    def test_cuda_provider(self) -> None:
        with cuda_runner() as run:
            self._accept(_CUDA, run)

    def _accept(self, provider: str, run: Runner) -> None:
        for name, build in PATTERNS.items():
            with self.subTest(provider=provider, pattern=name):
                pattern = build()
                expected = expected_outputs(pattern)
                failure = KNOWN_UNSUPPORTED[provider].get(name)
                if failure is None:
                    assert_matches(run(pattern.model, pattern.inputs, expected), expected)
                    continue
                with self.assertRaisesRegex(AssertionError, re.escape(failure)):
                    assert_matches(run(pattern.model, pattern.inputs, expected), expected)


if __name__ == "__main__":
    unittest.main()
