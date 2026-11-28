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

if TYPE_CHECKING:
    from slicer import vtkMRMLScriptedModuleNode


@parameterNodeWrapper
class VesselRaySegmentationParameterNode:
    ctVolume: vtkMRMLScalarVolumeNode
    presegmentation: vtkMRMLSegmentationNode
    presegmentationSegmentID: str
    cleanedSegmentation: vtkMRMLSegmentationNode
    cleanedSegmentID: str
    centerlines: Optional[Union[vtkMRMLMarkupsCurveNode, vtkMRMLMarkupsLineNode]]  # noqa: UP007
    timeoutSeconds: Annotated[int, WithinRange(1, 86400)] = 900

    if TYPE_CHECKING:
        # parameterNodeWrapper installs this constructor at runtime.
        def __init__(self, parameterNode: vtkMRMLScriptedModuleNode) -> None: ...
