"""The v6 sampling and planner contract that every ray-patch export declares."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from .constants import CONTEXT_MARGIN_VOXELS, GATHER_MARGIN_VOXELS, PATCH_OVERLAP

# String values, as ONNX metadata stores them; exports must declare each one.
V6_METADATA: Final[Mapping[str, str]] = MappingProxyType(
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


def require_v6_metadata(metadata: Mapping[str, object], model: str) -> None:
    """Reject a missing or different declaration of any v6 contract value."""
    for field, expected in V6_METADATA.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"{model} {field}={metadata.get(field)!r} is unsupported; "
                f"runtime requires {expected!r}"
            )
