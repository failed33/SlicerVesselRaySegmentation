"""What the workflow reports to the user, stated once so that every host shows the same texts."""

from __future__ import annotations

from collections.abc import Sized
from typing import Any

from .monai.contracts import ServerUnreachableError
from .vessels.centerlines import NetworkExtraction

# What a step reports while it works on the host's thread, outside a request.
CHECKING_TOOLS = "Checking packages and extensions"
IMPORTING_RESULT = "Importing result"
GENERATING_CENTERLINES = "Generating centerlines"
# What initialization reports, one line for each check; a server failure follows its line.
PACKAGES_INSTALLED = "Python packages: installed"
VMTK_AVAILABLE = "VMTK: available"
VMTK_UNAVAILABLE = "VMTK: not installed; centerlines must be drawn or imported"
VMTK_AWAITS_RESTART = "VMTK: installed; restart Slicer to generate centerlines"
VMTK_INSTALL_FAILED = "VMTK: not installed; install SlicerVMTK from the Extensions Manager"
# What a step reports when a cancel or discard stopped it before it had a result.
CANCELLED_BEFORE_SUBMISSION = "Cancelled before submission."
DISCARDED_BEFORE_IMPORT = "Result discarded before import."
SCENE_CLOSED = "Scene closed. The pending result will be discarded."
RESULT_DISCARDED = "Result discarded. The server request was not cancelled."


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"


def server_connection_failed(error: BaseException) -> str:
    if isinstance(error, ServerUnreachableError):
        return "Server unreachable. Check the URL and server status."
    return f"Server: not connected\n{error}"


def models_found(presegmentation_models: Sized, refinement_models: Sized) -> str:
    presegmentation = _count(
        len(presegmentation_models), "presegmentation model", "presegmentation models"
    )
    refinement = _count(len(refinement_models), "refinement model", "refinement models")
    return f"Server: connected, {presegmentation} and {refinement}"


def created(node: Any) -> str:
    return f"Created {node.GetName()}."


def added(segmentation: Any, segment_id: str) -> str:
    """Name the segment that received a result, or the segmentation that received new ones."""
    target = segmentation.GetSegmentation().GetSegment(segment_id) if segment_id else segmentation
    return f"Added to {target.GetName()}."


def inference_finished(elapsed: str, outcome: str) -> str:
    """``elapsed`` is the duration as the host shows it; each host picks its own format.

    ``outcome`` says where the result went: ``created`` or ``added``.
    """
    return f"Finished in {elapsed}. {outcome}"


def centerlines_extracted(extraction: NetworkExtraction) -> str:
    missing = extraction.failed_components + extraction.empty_components
    text = f"Created {_count(extraction.curve_count, 'centerline branch', 'centerline branches')}."
    if missing:
        text += f" {_count(missing, 'vessel part', 'vessel parts')} without centerlines."
    return text
