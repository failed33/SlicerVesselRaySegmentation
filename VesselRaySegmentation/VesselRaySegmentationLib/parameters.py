"""Workflow selections saved with the scene.

The server URL is a per-user setting and the access token is never stored.
"""

from typing import TYPE_CHECKING, Annotated, Optional, Union

from slicer import (
    vtkMRMLMarkupsCurveNode,
    vtkMRMLMarkupsLineNode,
    vtkMRMLScalarVolumeNode,
    vtkMRMLSegmentationNode,
)
from slicer.parameterNodeWrapper import WithinRange, parameterNodeWrapper

from .monai.contracts import DEFAULT_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from slicer import vtkMRMLScriptedModuleNode


@parameterNodeWrapper
class VesselRaySegmentationParameterNode:
    ctVolume: vtkMRMLScalarVolumeNode
    presegmentedSegmentation: vtkMRMLSegmentationNode
    presegmentedSegmentID: str
    vesselSegmentation: vtkMRMLSegmentationNode
    vesselSegmentID: str
    refinedSegmentation: vtkMRMLSegmentationNode
    refinedSegmentID: str
    centerlines: Optional[Union[vtkMRMLMarkupsCurveNode, vtkMRMLMarkupsLineNode]]  # noqa: UP007
    timeoutSeconds: Annotated[int, WithinRange(1, 86400)] = DEFAULT_TIMEOUT_SECONDS

    if TYPE_CHECKING:
        # parameterNodeWrapper installs this constructor at runtime.
        def __init__(self, parameterNode: vtkMRMLScriptedModuleNode) -> None: ...
