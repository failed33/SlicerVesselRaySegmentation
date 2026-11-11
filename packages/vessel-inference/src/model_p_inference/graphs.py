"""ModelP's three-graph contract: tensor names, dtypes and the shapes each session fixes.

Exports keep two kinds of named dynamic axes, which sessions fix before graph
preparation: ``RAY_AXIS`` in rays.onnx (the runtime's ray chunk, ``RAY_CHUNK_SIZE`` by
default) and ``context_d/h/w`` in context.onnx (the runtime's tile input, core plus
twice ``halo_voxels``, see ``tiles.TileLayout``). Every other declared dimension is
static, so neither runtime choice is a model contract. The sampling kernel, not
rays.onnx, samples the context.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
from onnx import TensorProto, helper
from ray_patch_inference.constants import RAY_LENGTH
from ray_patch_inference.graph_contract import (
    PATCH_LOGITS,
    RAY_AXIS,
    GraphSpec,
    TensorSpec,
    patch_tensors,
)

from .constants import (
    CHUNK_OUTPUTS,
    CONTEXT_FEATURES,
    CONTEXT_INPUT,
    DECODER_INPUTS,
    LEVELS,
    VOXELS,
)

CONTEXT_AXES: Final[tuple[str, ...]] = ("context_d", "context_h", "context_w")


def graph_specs(projection_channels: int, hidden: int) -> Mapping[str, GraphSpec]:
    """Return the declared interface of context.onnx, rays.onnx and decoder.onnx."""
    *rays, ct_patch = patch_tensors()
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
            (PATCH_LOGITS,),
        ),
    }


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
