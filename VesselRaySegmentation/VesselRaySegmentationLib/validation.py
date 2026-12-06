"""What each workflow step needs before it can run, stated once.

A ``missing_*`` function names the first missing input, or returns "" when there is none. The
panel shows that message as the tooltip of an unavailable action, and the operations raise
it through ``require`` when they are called anyway.
"""

from __future__ import annotations

from typing import Any

from .monai.contracts import ConnectionSettings, ModelDescriptor
from .vessels import centerlines


def require(missing: str) -> None:
    if missing:
        raise ValueError(missing)


def missing_connection(endpoint: str, timeout_seconds: float, token: str) -> str:
    if not endpoint.strip():
        return "Enter the server URL."
    try:
        ConnectionSettings(endpoint.strip(), timeout_seconds, token)
    except ValueError as error:
        return str(error)
    return ""


def missing_volume(volume: Any) -> str:
    if volume is None:
        return "Select a CT volume."
    if volume.GetParentTransformNode():
        return "Harden the CT volume's transform."
    return ""


def missing_centerline(centerline: Any) -> str:
    return "" if centerline is not None else "Select the centerlines."


def missing_hardening(segmentation: Any) -> str:
    """A segmentation that receives or supplies voxels must lie in the world frame."""
    transformed = segmentation is not None and segmentation.GetParentTransformNode()
    return "Harden the segmentation's transform." if transformed else ""


def missing_centerline_source(segmentation: Any) -> str:
    if segmentation is None:
        return "Select a vessel segmentation."
    return missing_hardening(segmentation)


def _missing_model(models: list[ModelDescriptor], kind: str) -> str:
    return "" if models else f"Initialize to choose a {kind} model."


def missing_presegmentation(models: list[ModelDescriptor], volume: Any, output: Any = None) -> str:
    return (
        _missing_model(models, "presegmentation")
        or missing_volume(volume)
        or missing_hardening(output)
    )


def missing_centerline_extraction(segmentation: Any) -> str:
    if not centerlines.vmtk_available():
        return "Install the SlicerVMTK extension to generate centerlines."
    return missing_centerline_source(segmentation)


def missing_refinement(
    models: list[ModelDescriptor], centerline: Any, volume: Any, output: Any = None
) -> str:
    """``output`` is the segmentation that receives the result; None creates one."""
    return (
        _missing_model(models, "refinement")
        or missing_centerline(centerline)
        or missing_volume(volume)
        or missing_hardening(output)
    )
