"""Workflow operations on native MRML nodes: capture, import, copies and centerlines.

Input rules are stated once here as ``missing_*`` functions: the panel shows their message
while an action is unavailable, and the operations raise it when called anyway.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleLogic

from .monai.contracts import ConnectionSettings, ModelDescriptor
from .monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from .parameters import VesselRaySegmentationParameterNode
from .vessels import centerlines
from .vessels.centerlines import NetworkExtraction

PROVENANCE_ATTRIBUTE = "VesselRaySegmentation.Provenance"
SOURCE_ATTRIBUTE = "VesselRaySegmentation.SourceARG"


def missing_volume(volume: Any) -> str:
    if volume is None:
        return "Select a CT volume in step 1."
    if volume.GetParentTransformNode():
        return "Harden the CT volume's transform."
    return ""


def missing_segment(segmentation: Any, segment_id: str, name: str) -> str:
    return "" if segmentation is not None and segment_id else f"Select a {name}."


def missing_centerline_source(segmentation: Any, segment_id: str) -> str:
    missing = missing_segment(segmentation, segment_id, "cleaned segmentation")
    if not missing and segmentation.GetParentTransformNode():
        return "Harden the segmentation's transform."
    return missing


def _require(missing: str) -> None:
    if missing:
        raise ValueError(missing)


def _volume_contents(volume: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read the live voxels and untransformed IJK-to-RAS grid of a scalar volume."""
    import slicer
    import vtk

    matrix = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(matrix)
    return slicer.util.arrayFromVolume(volume), slicer.util.arrayFromVTKMatrix(matrix)


def source_is_unchanged(snapshot: VolumeSnapshot) -> bool:
    """Whether the submitted volume still holds the captured voxels and grid."""
    import slicer

    node = slicer.mrmlScene.GetNodeByID(snapshot.source_id)
    if node is None or node.GetParentTransformNode() or node.GetImageData() is None:
        return False
    return snapshot.matches(*_volume_contents(node), (node.GetID(), snapshot.source_name))


class VesselRaySegmentationLogic(ScriptedLoadableModuleLogic):
    """Call on Slicer's UI thread; requests and results are detached from the scene."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshot: VolumeSnapshot | None = None

    def getParameterNode(self) -> VesselRaySegmentationParameterNode:
        return VesselRaySegmentationParameterNode(super().getParameterNode())

    @staticmethod
    def select_models(
        models: dict[str, ModelDescriptor],
    ) -> tuple[list[ModelDescriptor], list[ModelDescriptor]]:
        """Split presegmentation and refinement models; unknown input profiles are unsupported."""
        return (
            [model for model in models.values() if model.input_profile == "image"],
            [model for model in models.values() if model.input_profile == "polylines"],
        )

    def capture(self, volume: Any) -> VolumeSnapshot:
        """Copy the CT, returning the previous snapshot object while the volume is unchanged.

        Image sessions are reused per snapshot object, so an unchanged CT is not uploaded again.
        """
        _require(missing_volume(volume))
        contents = _volume_contents(volume)
        source = (volume.GetID(), volume.GetName())
        if self.snapshot is None or not self.snapshot.matches(*contents, source):
            self.snapshot = VolumeSnapshot.capture(*contents, source)
        return self.snapshot

    def request(
        self, volume: Any, model: ModelDescriptor, connection: ConnectionSettings, centerline: Any
    ) -> InferenceRequest:
        """Capture the inputs ``model`` declares; polylines are read in the CT's voxel grid."""
        import slicer

        if model.input_profile not in {"image", "polylines"}:
            raise ValueError(f"Unsupported model: {model.title}")
        snapshot = self.capture(volume)
        if model.input_profile == "image":
            return InferenceRequest(
                snapshot, connection, model.name, {}, "image", "Presegmentation"
            )
        if centerline is None:
            raise ValueError("Select the centerlines.")
        hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        polylines = centerlines.collect_polylines(
            hierarchy.GetItemByDataNode(centerline), snapshot.geometry.ijk_to_ras()
        )
        return InferenceRequest(
            snapshot,
            connection,
            model.name,
            {"polylines_zyx": polylines},
            "polylines",
            "Refined segmentation",
        )

    @staticmethod
    def import_result(result: InferenceResult) -> Any:
        """Add the labels as a new segmentation on the submitted grid, with provenance.

        Raises before changing the scene when the submitted volume changed meanwhile.
        """
        import slicer
        import vtk

        if not source_is_unchanged(result.request.snapshot):
            raise ValueError(
                "The submitted volume changed or was removed. Result discarded; run again."
            )
        labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        segmentation = None
        try:
            matrix = vtk.vtkMatrix4x4()
            slicer.util.updateVTKMatrixFromArray(
                matrix, result.request.snapshot.geometry.ijk_to_ras()
            )
            labelmap.SetIJKToRASMatrix(matrix)
            slicer.util.updateVolumeFromArray(labelmap, result.mask)
            segmentation = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLSegmentationNode", result.request.output_name
            )
            segmentation.CreateDefaultDisplayNodes()
            if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
                labelmap, segmentation
            ):
                raise ValueError("Could not import the returned segmentation")
            segmentation.SetAttribute(PROVENANCE_ATTRIBUTE, result.provenance())
            return segmentation
        except Exception:
            if segmentation is not None:
                slicer.mrmlScene.RemoveNode(segmentation)
            raise
        finally:
            slicer.mrmlScene.RemoveNode(labelmap)

    @staticmethod
    def prepare_cleanup(segmentation: Any, segment_id: str) -> Any:
        """Copy the segment into a new editable segmentation; the original stays unchanged."""
        import slicer

        _require(missing_segment(segmentation, segment_id, "presegmentation"))
        output = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLSegmentationNode", "Cleaned segmentation"
        )
        try:
            output.CreateDefaultDisplayNodes()
            output.SetAndObserveTransformNodeID(segmentation.GetTransformNodeID())
            copy = output.GetSegmentation()
            copy.CopyConversionParameters(segmentation.GetSegmentation())
            if not copy.CopySegmentFromSegmentation(segmentation.GetSegmentation(), segment_id):
                raise ValueError("Could not copy the presegmentation")
            output.SetAttribute(SOURCE_ATTRIBUTE, segmentation.GetID())
            return output
        except Exception:
            slicer.mrmlScene.RemoveNode(output)
            raise

    @staticmethod
    def centerlines_available() -> bool:
        import slicer

        return hasattr(slicer.modules, "extractcenterline")

    @staticmethod
    def extract_centerlines(segmentation: Any, segment_id: str) -> tuple[Any, NetworkExtraction]:
        """Add one Markups curve per VMTK branch below a new parent curve, and return both."""
        import slicer

        if not VesselRaySegmentationLogic.centerlines_available():
            raise RuntimeError(
                "Automatic centerlines require the SlicerVMTK extension. "
                "Install it, or create and edit Markups curves manually."
            )
        _require(missing_centerline_source(segmentation, segment_id))
        extraction = centerlines.extract_networks(segmentation, segment_id)
        if not extraction.curve_count:
            raise ValueError("No centerlines found. Check the cleaned segmentation.")
        root = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Vessel centerlines")
        centerlines.add_network_curves(extraction.network, root)
        return root, extraction

    @staticmethod
    def create_centerline() -> Any:
        """Create an editable, empty native curve; the user supplies its geometry."""
        import slicer

        curve = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Vessel centerline")
        curve.CreateDefaultDisplayNodes()
        curve.SetCurveTypeToLinear()
        return curve

    def cleanup(self) -> None:
        self.snapshot = None
