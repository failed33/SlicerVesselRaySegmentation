"""The declared interface of a shipped ray-patch graph, checked before graph preparation.

Exports name the ray axis of the patch kernel's tensors ``RAY_AXIS``; sessions fix it
to their ray count when they prepare the graph. Every graph returns ``LOGITS`` for one
patch.

The WebGPU provider lacks Sum and 5D GridSample at the shipped opset, and before ONNX
Runtime 1.32 also IsNaN, IsInf and Or. Exports therefore test finiteness as ``LessOrEqual(Abs(x), float32 max)``:
NaN fails every comparison and infinities exceed the bound, without NaN
self-comparison or ``x - x``, which fast-math shader compilers may fold. Sums are
chained ``Add``. Graph preparation lowers ConvTranspose, MaxPool and the integer
reductions of ``all`` and ``any``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import onnx
from onnx import TensorProto, helper

from .constants import PATCH_SIZE
from .shader_contract import output_specs

UNSUPPORTED_OPERATORS: Final = frozenset({"GridSample", "IsNaN", "IsInf", "Or", "Sum"})
RAY_AXIS: Final[str] = "n_rays"
LOGITS: Final[str] = "mask_logits"
LOGITS_SHAPE: Final[tuple[int, ...]] = (1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)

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


PATCH_LOGITS: Final = TensorSpec(LOGITS, TensorProto.FLOAT, LOGITS_SHAPE)


def patch_tensors() -> tuple[TensorSpec, ...]:
    """Return the patch kernel's seven tensors in kernel order, ending with ``ct_patch``.

    Every tensor but ``ct_patch`` holds one row per ray along ``RAY_AXIS``.
    """
    return tuple(
        TensorSpec(
            spec.name,
            helper.np_dtype_to_tensor_dtype(spec.dtype),
            spec.shape if spec.name == "ct_patch" else (RAY_AXIS, *spec.shape[1:]),
        )
        for spec in output_specs(1)
    )


def validate_graph(model: onnx.ModelProto, spec: GraphSpec, label: str) -> None:
    """Require the spec's ordered inputs and outputs and no WebGPU-unsupported operator."""
    for kind, values, expected in (
        ("inputs", model.graph.input, spec.inputs),
        ("outputs", model.graph.output, spec.outputs),
    ):
        names = [value.name for value in values]
        if names != [tensor.name for tensor in expected]:
            raise ValueError(f"{label} {kind} must be {[t.name for t in expected]}")
        for value, tensor in zip(values, expected, strict=True):
            declared = value.type.tensor_type
            shape = [dim.dim_param or dim.dim_value for dim in declared.shape.dim]
            if (
                declared.elem_type != tensor.elem_type
                or len(shape) != len(tensor.shape)
                or any(e is not None and d != e for d, e in zip(shape, tensor.shape, strict=True))
            ):
                raise ValueError(
                    f"{label} {tensor.name} must be "
                    f"{TensorProto.DataType.Name(tensor.elem_type)} {list(tensor.shape)}, "
                    f"got {TensorProto.DataType.Name(declared.elem_type)} {shape}"
                )
    operators = {node.op_type for node in model.graph.node} & UNSUPPORTED_OPERATORS
    if operators:
        raise ValueError(f"{label} uses operators the WebGPU provider lacks: {operators}")


def require_static(model: onnx.ModelProto, label: str) -> None:
    """Require a prepared session graph whose inputs and outputs are fully static."""
    for value in [*model.graph.input, *model.graph.output]:
        dimensions = value.type.tensor_type.shape.dim
        if any(dim.dim_param or dim.dim_value < 1 for dim in dimensions):
            raise ValueError(f"{label} {value.name} is not static after preparation")
