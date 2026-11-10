"""ModelP's three-graph contract: tensor names, dtypes and the shapes each session fixes.

Exports keep two kinds of named dynamic axes, which sessions fix before graph
preparation: ``n_rays`` in rays.onnx (the runtime's ray chunk, ``RAY_CHUNK_SIZE`` by
default) and ``context_d/h/w`` in context.onnx (the runtime's tile input, core plus
twice ``halo_voxels``, see ``tiles.TileLayout``). Every other declared dimension is
static, so neither runtime choice is a model contract.

The WebGPU provider lacks IsNaN, IsInf, Or, Sum and 5D GridSample at the shipped
opset. Exports therefore test finiteness as ``LessOrEqual(Abs(x), float32 max)``:
NaN fails every comparison and infinities exceed the bound, without NaN
self-comparison or ``x - x``, which fast-math shader compilers may fold. Sums are
chained ``Add``. The sampling kernel, not rays.onnx, samples the context, and graph
preparation lowers ConvTranspose, MaxPool and the integer reductions of ``all`` and
``any``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import onnx
from onnx import TensorProto, helper
from ray_patch_inference.constants import RAY_LENGTH
from ray_patch_inference.shader_contract import output_specs

from .constants import (
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    LEVELS,
    VOXELS,
)

UNSUPPORTED_OPERATORS: Final = frozenset({"GridSample", "IsNaN", "IsInf", "Or", "Sum"})
LOGITS: Final[str] = "mask_logits"
CONTEXT_AXES: Final[tuple[str, ...]] = ("context_d", "context_h", "context_w")
RAY_AXIS: Final[str] = "n_rays"

# A static size, a named dynamic axis or any dimension.
Dimension = int | str | None


@dataclass(frozen=True)
class TensorSpec:
    name: str
    elem_type: int
    shape: tuple[Dimension, ...]


@dataclass(frozen=True)
class GraphSpec:
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]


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
                TensorSpec(
                    CONTEXT_FEATURES,
                    float32,
                    (RAY_AXIS, len(LEVELS) * projection_channels, RAY_LENGTH),
                ),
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


def context_dimensions(tile_input: int) -> dict[str, int]:
    """Fix context.onnx to the cubic tile input of ``tile_input`` voxels per axis."""
    return dict.fromkeys(CONTEXT_AXES, tile_input)


def rays_dimensions(ray_chunk: int) -> dict[str, int]:
    """Fix rays.onnx to the runtime ray chunk."""
    return {RAY_AXIS: ray_chunk}


def bound_tensors(spec: GraphSpec, ray_chunk: int) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """Return the shape and dtype of each rays.onnx or decoder.onnx tensor a session binds.

    Their only named axis is the ray axis.
    """
    return {
        tensor.name: (
            tuple(dim if isinstance(dim, int) else ray_chunk for dim in tensor.shape),
            np.dtype(helper.tensor_dtype_to_np_dtype(tensor.elem_type)),
        )
        for tensor in (*spec.inputs, *spec.outputs)
    }


def require_static(model: onnx.ModelProto, label: str) -> None:
    """Require a prepared session graph whose inputs and outputs are fully static."""
    for value in [*model.graph.input, *model.graph.output]:
        dimensions = value.type.tensor_type.shape.dim
        if any(dim.dim_param or dim.dim_value < 1 for dim in dimensions):
            raise ValueError(f"ModelP {label} {value.name} is not static after preparation")
