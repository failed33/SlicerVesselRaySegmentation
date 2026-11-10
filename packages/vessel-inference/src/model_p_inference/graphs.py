"""ModelP's three-graph contract: tensor names, dtypes and the shapes each session fixes.

Exports keep three kinds of named dynamic axes, which sessions fix before graph
preparation: ``n_rays`` in rays.onnx (the runtime's ``RAY_CHUNK_SIZE``),
``context_d/h/w`` in context.onnx (the request's static context box) and
``level{i}_d/h/w`` on rays.onnx's level inputs (the context graph's outputs). Every
other declared dimension is static.

The WebGPU provider lacks IsNaN, IsInf, Or, Sum and 5D GridSample at the shipped
opset. Exports therefore test finiteness as ``LessOrEqual(Abs(x), float32 max)``:
NaN fails every comparison and infinities exceed the bound, without NaN
self-comparison or ``x - x``, which fast-math shader compilers may fold. Sums are
chained ``Add`` and context sampling is Gather-based trilinear interpolation.
Graph preparation lowers ConvTranspose.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import onnx
from onnx import TensorProto
from ray_patch_inference.shader_contract import output_specs

from .constants import (
    CHUNK_OUTPUTS,
    CONTEXT_INPUT,
    CONTEXT_ORIGIN,
    DECODER_INPUTS,
    LEVELS,
    RAY_CHUNK_SIZE,
    VOXELS,
)

UNSUPPORTED_OPERATORS: Final = frozenset({"GridSample", "IsNaN", "IsInf", "Or", "Sum"})
LOGITS: Final[str] = "mask_logits"
CONTEXT_AXES: Final[tuple[str, ...]] = ("context_d", "context_h", "context_w")
RAY_AXIS: Final[str] = "n_rays"

# A static size, a named dynamic axis or any dimension.
Dimension = int | str | None
Triple = tuple[int, int, int]


@dataclass(frozen=True)
class TensorSpec:
    name: str
    elem_type: int
    shape: tuple[Dimension, ...]


@dataclass(frozen=True)
class GraphSpec:
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]


def _level_axes(level: int) -> tuple[str, str, str]:
    return f"level{level}_d", f"level{level}_h", f"level{level}_w"


def _tensor_type(dtype: object) -> int:
    return {"float32": TensorProto.FLOAT, "bool": TensorProto.BOOL, "int64": TensorProto.INT64}[
        str(dtype)
    ]


def graph_specs(projection_channels: int, hidden: int) -> Mapping[str, GraphSpec]:
    """Return the declared interface of context.onnx, rays.onnx and decoder.onnx."""
    patch = output_specs(1)
    rays = tuple(
        TensorSpec(spec.name, _tensor_type(spec.dtype), (RAY_AXIS, *spec.shape[1:]))
        for spec in patch
        if spec.name != "ct_patch"
    )
    (ct_patch,) = (
        TensorSpec(spec.name, _tensor_type(spec.dtype), spec.shape)
        for spec in patch
        if spec.name == "ct_patch"
    )
    float32 = TensorProto.FLOAT
    deposits = ((VOXELS, hidden), (VOXELS, hidden), (VOXELS,))
    return {
        "context.onnx": GraphSpec(
            (TensorSpec(CONTEXT_INPUT, float32, (1, 1, *CONTEXT_AXES)),),
            tuple(
                TensorSpec(name, float32, (1, projection_channels, None, None, None))
                for name in LEVELS
            ),
        ),
        "rays.onnx": GraphSpec(
            (
                *rays,
                *(
                    TensorSpec(name, float32, (1, projection_channels, *_level_axes(level)))
                    for level, name in enumerate(LEVELS)
                ),
                TensorSpec(CONTEXT_ORIGIN, float32, (3,)),
            ),
            tuple(
                TensorSpec(name, float32, shape)
                for name, shape in zip(CHUNK_OUTPUTS, deposits, strict=True)
            ),
        ),
        "decoder.onnx": GraphSpec(
            (
                *(
                    TensorSpec(name, float32, shape)
                    for name, shape in zip(DECODER_INPUTS, deposits, strict=True)
                ),
                ct_patch,
            ),
            (TensorSpec(LOGITS, float32, (1, 1, *ct_patch.shape[1:])),),
        ),
    }


def validate_graph(model: onnx.ModelProto, spec: GraphSpec, label: str) -> None:
    """Require the spec's ordered inputs and outputs and no WebGPU-unsupported operator."""
    for kind, values, expected in (
        ("inputs", model.graph.input, spec.inputs),
        ("outputs", model.graph.output, spec.outputs),
    ):
        names = [value.name for value in values]
        if names != [tensor.name for tensor in expected]:
            raise ValueError(f"ModelP {label} {kind} must be {[t.name for t in expected]}")
        for value, tensor in zip(values, expected, strict=True):
            declared = value.type.tensor_type
            shape = [dim.dim_param or dim.dim_value for dim in declared.shape.dim]
            if (
                declared.elem_type != tensor.elem_type
                or len(shape) != len(tensor.shape)
                or any(e is not None and d != e for d, e in zip(shape, tensor.shape, strict=True))
            ):
                raise ValueError(
                    f"ModelP {label} {tensor.name} must be "
                    f"{TensorProto.DataType.Name(tensor.elem_type)} {list(tensor.shape)}, "
                    f"got {TensorProto.DataType.Name(declared.elem_type)} {shape}"
                )
    operators = {node.op_type for node in model.graph.node} & UNSUPPORTED_OPERATORS
    if operators:
        raise ValueError(f"ModelP {label} uses operators the WebGPU provider lacks: {operators}")


def level_shapes(context_shape: Sequence[int], strides: Sequence[Sequence[int]]) -> list[Triple]:
    """Return each level's grid: stride-s convolutions with kernel 3 and padding 1 give ceil(n / s)."""
    shapes, current = [], tuple(context_shape)
    for stride in ((1, 1, 1), *strides):
        current = tuple(-(-size // step) for size, step in zip(current, stride, strict=True))
        shapes.append(current)
    return [(z, y, x) for z, y, x in shapes]


def context_dimensions(context_shape: Sequence[int]) -> dict[str, int]:
    """Fix context.onnx to one request's static context box."""
    return dict(zip(CONTEXT_AXES, context_shape, strict=True))


def rays_dimensions(
    context_shape: Sequence[int], strides: Sequence[Sequence[int]]
) -> dict[str, int]:
    """Fix rays.onnx to the runtime chunk and one request's context levels."""
    dimensions = {RAY_AXIS: RAY_CHUNK_SIZE}
    for level, shape in enumerate(level_shapes(context_shape, strides)):
        dimensions.update(zip(_level_axes(level), shape, strict=True))
    return dimensions


def require_static(model: onnx.ModelProto, label: str) -> None:
    """Require a prepared session graph whose inputs and outputs are fully static."""
    for value in [*model.graph.input, *model.graph.output]:
        dimensions = value.type.tensor_type.shape.dim
        if any(dim.dim_param or dim.dim_value < 1 for dim in dimensions):
            raise ValueError(f"ModelP {label} {value.name} is not static after preparation")
