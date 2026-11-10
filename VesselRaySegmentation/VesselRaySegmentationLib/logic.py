"""Coordinate the production workflow using native scene objects."""

from __future__ import annotations

from slicer.ScriptedLoadableModule import ScriptedLoadableModuleLogic

from . import scene
from .monai.contracts import ConnectionSettings, ModelDescriptor
from .monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from .parameters import VesselRaySegmentationParameterNode
from .vessels import centerlines


class VesselRaySegmentationLogic(ScriptedLoadableModuleLogic):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot: VolumeSnapshot | None = None

    def getParameterNode(self) -> VesselRaySegmentationParameterNode:
        return VesselRaySegmentationParameterNode(super().getParameterNode())

    @staticmethod
    def select_models(
        models: dict[str, ModelDescriptor],
    ) -> tuple[list[ModelDescriptor], list[ModelDescriptor]]:
        """Use endpoint metadata; unknown model profiles are unsupported."""
        return (
            [model for model in models.values() if model.input_profile == "image"],
            [model for model in models.values() if model.input_profile == "polylines"],
        )

    def _snapshot(self, volume) -> VolumeSnapshot:
        import slicer
        import vtk

        if volume is None or volume.GetParentTransformNode():
            return scene.capture_volume(volume)
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        if self.snapshot and self.snapshot.matches(
            slicer.util.arrayFromVolume(volume),
            slicer.util.arrayFromVTKMatrix(matrix),
            (volume.GetID(), volume.GetName()),
        ):
            return self.snapshot
        self.snapshot = scene.capture_volume(volume)
        return self.snapshot

    def request(
        self, volume, model: ModelDescriptor, connection: ConnectionSettings, centerline_node=None
    ) -> InferenceRequest:
        import slicer

        snapshot = self._snapshot(volume)
        parameters = {}
        if model.input_profile == "polylines":
            if centerline_node is None:
                raise ValueError("Select the centerlines")
            hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
            parameters["polylines_zyx"] = centerlines.collect_polylines(
                hierarchy.GetItemByDataNode(centerline_node), snapshot.geometry.ijk_to_ras()
            )
        elif model.input_profile != "image":
            raise ValueError(f"Unsupported model: {model.title}")
        return InferenceRequest(
            snapshot,
            connection,
            model.name,
            parameters,
            model.input_profile,
            "Presegmentation" if model.input_profile == "image" else "Refined segmentation",
        )

    @staticmethod
    def import_result(result: InferenceResult):
        if not scene.source_is_unchanged(result.request.snapshot):
            raise ValueError(
                "The submitted volume changed or was removed. Result discarded; run again."
            )
        return scene.import_result(result)

    @staticmethod
    def prepare_cleanup(segmentation, segment_id: str):
        return scene.prepare_cleanup(segmentation, segment_id)

    @staticmethod
    def centerlines_available() -> bool:
        import slicer

        return hasattr(slicer.modules, "extractcenterline")

    @staticmethod
    def extract_centerlines(segmentation, segment_id: str):
        import slicer

        if not VesselRaySegmentationLogic.centerlines_available():
            raise RuntimeError(
                "Automatic centerlines require the SlicerVMTK extension. "
                "Install it, or create and edit Markups curves manually."
            )
        if segmentation is None or not segment_id:
            raise ValueError("Select the cleaned segmentation")
        if segmentation.GetParentTransformNode():
            raise ValueError("Harden the cleaned segmentation transform before extraction")
        extraction = centerlines.extract_networks(segmentation, segment_id)
        if not extraction.summary["curve_count"]:
            raise ValueError("No centerlines found. Check the cleaned segmentation.")
        root = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Vessel centerlines")
        centerlines.add_network_curves(extraction.network, root)
        return root, extraction.summary

    @staticmethod
    def create_centerline():
        """Create an editable, empty native curve; the user supplies its geometry."""
        import slicer

        curve = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Vessel centerline")
        curve.CreateDefaultDisplayNodes()
        curve.SetCurveTypeToLinear()
        return curve

    def cleanup(self) -> None:
        self.snapshot = None
