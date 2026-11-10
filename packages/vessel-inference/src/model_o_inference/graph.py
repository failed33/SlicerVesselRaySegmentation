"""Validate the shipped ModelO graph and prepare it for the selected GPU path.

Changes are held in memory. The trained artifact is never overwritten.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import onnx
from onnx import TensorProto
from ray_patch_inference.constants import (
    CONTEXT_MARGIN_VOXELS,
    FEATURE_CHANNELS,
    GATHER_MARGIN_VOXELS,
    PATCH_OVERLAP,
    PATCH_SIZE,
)
from ray_patch_inference.graph_preparation import prepare_graph
from ray_patch_inference.shader_contract import output_specs

from .constants import OUTPUT_NAME

if TYPE_CHECKING:
    from dawn_ort import DawnHost, GpuSession

# Sampling and planner contract of v6 training; exports must declare each value.
MODEL_METADATA: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ray_context_policy": "full_physical",
        "origin_sampling_policy": "max_spacing",
        "origin_hu_policy": "trilinear",
        "source_grid": "native",
        "patch_overlap": str(PATCH_OVERLAP),
        "context_margin_voxels": str(CONTEXT_MARGIN_VOXELS),
        "gather_margin_voxels": str(GATHER_MARGIN_VOXELS),
    }
)
DAWN_PROVIDER_OPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "preferredLayout": "NCHW",
        "enableInt64": "1",
        # Ray intermediates exceed the bucket cache's 160 MiB limit.
        "storageBufferCacheMode": "simple",
    }
)


def prepare_model_o(path: str, n_rays: int | None) -> bytes:
    """Prepare identical graph bytes for native and browser runtime paths.

    ``None`` retains dynamic ray dimensions for the metadata-fallback probe.
    """
    model = onnx.load(path)
    validate_model_o(model, n_rays)
    return prepare_graph(model, {} if n_rays is None else {"n_rays": n_rays})


def validate_model_o(model: onnx.ModelProto, n_rays: int | None) -> None:
    """Reject incompatible exports before allocating GPU buffers or a session."""
    inputs = {value.name: value for value in model.graph.input}
    specs = output_specs(n_rays or 1)
    if set(inputs) != {spec.name for spec in specs}:
        raise ValueError("ModelO export does not match the seven required input tensors")
    types = {"float32": TensorProto.FLOAT, "bool": TensorProto.BOOL, "int64": TensorProto.INT64}
    for spec in specs:
        tensor = inputs[spec.name].type.tensor_type
        dimensions = tensor.shape.dim
        if tensor.elem_type != types[str(spec.dtype)] or len(dimensions) != len(spec.shape):
            raise ValueError(f"ModelO {spec.name} type/rank does not match the runtime")
        for axis, (actual, expected) in enumerate(zip(dimensions, spec.shape, strict=True)):
            if axis == 0 and spec.name != "ct_patch" and (actual.dim_param or n_rays is None):
                continue
            if actual.dim_value != expected:
                raise ValueError(
                    f"ModelO {spec.name} axis {axis}: expected {expected}, got {actual.dim_value}. "
                    f"Required ray features: {FEATURE_CHANNELS}"
                )
    outputs = list(model.graph.output)
    if len(outputs) != 1 or outputs[0].name != OUTPUT_NAME:
        raise ValueError("ModelO export must return only mask_logits")
    tensor = outputs[0].type.tensor_type
    if tensor.elem_type != TensorProto.FLOAT or [d.dim_value for d in tensor.shape.dim] != [
        1,
        1,
        PATCH_SIZE,
        PATCH_SIZE,
        PATCH_SIZE,
    ]:
        raise ValueError("ModelO mask_logits must be float32 [1,1,48,48,48]")
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    if "feature_channels" not in metadata:
        raise ValueError("ModelO export must declare its ordered feature_channels metadata")
    if json.loads(metadata["feature_channels"]) != list(FEATURE_CHANNELS):
        raise ValueError("ModelO feature channel order does not match normalized HU, position")
    for field, expected in MODEL_METADATA.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"ModelO {field}={metadata.get(field)!r} is unsupported; "
                f"runtime requires {expected!r}"
            )


def create_model_o_session(host: DawnHost, path: str, n_rays: int) -> GpuSession:
    from dawn_ort import GpuSession

    return GpuSession(host, prepare_model_o(path, n_rays), provider_options=DAWN_PROVIDER_OPTIONS)
