"""Validate the shipped ModelO graph and prepare it for the selected device.

ModelO reads the patch kernel's seven tensors and returns the patch logits. Changes
are held in memory. The trained artifact is never overwritten.
"""

from __future__ import annotations

import json
from typing import Final

import onnx
from ray_patch_inference.constants import FEATURE_CHANNELS
from ray_patch_inference.graph_contract import (
    PATCH_LOGITS,
    RAY_AXIS,
    GraphSpec,
    patch_tensors,
    validate_graph,
)
from ray_patch_inference.graph_preparation import prepare_graph
from ray_patch_inference.metadata import require_v6_metadata

GRAPH: Final = GraphSpec(patch_tensors(), (PATCH_LOGITS,))


def prepare_model_o(path: str, n_rays: int | None) -> bytes:
    """Prepare identical graph bytes for native and browser runtime paths.

    ``None`` retains the dynamic ray axis for the metadata-fallback probe.
    """
    model = onnx.load(path)
    validate_model_o(model)
    return prepare_graph(model, {} if n_rays is None else {RAY_AXIS: n_rays})


def validate_model_o(model: onnx.ModelProto) -> None:
    """Reject incompatible exports before allocating device buffers or a session."""
    validate_graph(model, GRAPH, "ModelO")
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    if "feature_channels" not in metadata:
        raise ValueError("ModelO export must declare its ordered feature_channels metadata")
    if json.loads(metadata["feature_channels"]) != list(FEATURE_CHANNELS):
        raise ValueError("ModelO feature channel order does not match normalized HU, position")
    require_v6_metadata(metadata, "ModelO")
