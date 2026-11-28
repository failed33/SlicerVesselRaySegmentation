"""Workflow operations on native MRML nodes: capture, import, copies and centerlines.

They need MRML and VTK only, not the application: the scene is passed in, so any host with
Slicer's MRML runs them. Input rules are stated once here as ``missing_*`` functions: the panel shows their message
while an action is unavailable, and the operations raise it when called anyway. What a step
reports while it works and once it is done is stated here too, so every host shows the same texts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .monai.contracts import ConnectionSettings, ModelDescriptor
from .monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from .vessels import centerlines
from .vessels.centerlines import NetworkExtraction

PROVENANCE_ATTRIBUTE = "VesselRaySegmentation.Provenance"
SOURCE_ATTRIBUTE = "VesselRaySegmentation.SourceARG"
# What a step reports while it works on the host's thread, outside a request.
IMPORTING_RESULT = "Importing result"
GENERATING_CENTERLINES = "Generating centerlines"


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"


def missing_connection(endpoint: str, timeout_seconds: float, token: str) -> str:
    if not endpoint.strip():
        return "Enter the server URL."
    try:
        ConnectionSettings(endpoint.strip(), timeout_seconds, token)
    except ValueError as error:
        return str(error)
    return ""


def _missing_model(models: list[ModelDescriptor], kind: str) -> str:
    return "" if models else f"Refresh models to choose a {kind} model."


def _missing_centerline(centerline: Any) -> str:
    return "" if centerline is not None else "Select the centerlines."


def missing_volume(volume: Any) -> str:
    if volume is None:
        return "Select a CT volume."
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


def missing_presegmentation(models: list[ModelDescriptor], volume: Any) -> str:
    return _missing_model(models, "presegmentation") or missing_volume(volume)


def missing_centerline_extraction(segmentation: Any, segment_id: str) -> str:
    if not VesselRaySegmentationLogic.centerlines_available():
        return "Install the SlicerVMTK extension to generate centerlines."
    return missing_centerline_source(segmentation, segment_id)


def missing_refinement(models: list[ModelDescriptor], centerline: Any, volume: Any) -> str:
    return (
        _missing_model(models, "refinement")
        or _missing_centerline(centerline)
        or missing_volume(volume)
    )


def models_found(
    image_models: list[ModelDescriptor], polyline_models: list[ModelDescriptor]
) -> str:
    return (
        f"Connected. {_count(len(image_models), 'presegmentation model', 'presegmentation models')} and "
        f"{_count(len(polyline_models), 'refinement model', 'refinement models')}."
    )


def created(node: Any) -> str:
    return f"Created {node.GetName()}."


def inference_finished(elapsed: str, segmentation: Any) -> str:
    """``elapsed`` is the duration as the host shows it; each host picks its own format."""
    return f"Finished in {elapsed}. {created(segmentation)}"


def centerlines_extracted(extraction: NetworkExtraction) -> str:
    missing = extraction.failed_components + extraction.empty_components
    text = f"Created {_count(extraction.curve_count, 'centerline branch', 'centerline branches')}."
    if missing:
        text += f" {_count(missing, 'vessel part', 'vessel parts')} without centerlines."
    return text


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


def source_is_unchanged(scene: Any, snapshot: VolumeSnapshot) -> bool:
    """Whether the submitted volume still holds the captured voxels and grid."""
    node = scene.GetNodeByID(snapshot.source_id)
    if node is None or node.GetParentTransformNode() or node.GetImageData() is None:
        return False
    return snapshot.matches(*_volume_contents(node), (node.GetID(), snapshot.source_name))


class VesselRaySegmentationLogic:
    """The workflow in one scene; call on the thread that owns it.

    Requests and results are detached from the scene.
    """

    def __init__(self, scene: Any) -> None:
        self.scene = scene
        self.snapshot: VolumeSnapshot | None = None

    @staticmethod
    def select_models(
        models: dict[str, ModelDescriptor],
    ) -> tuple[list[ModelDescriptor], list[ModelDescriptor]]:
        """Group supported input profiles and offer ModelP first for refinement."""
        return (
            [model for model in models.values() if model.input_profile == "image"],
            sorted(
                (model for model in models.values() if model.input_profile == "polylines"),
                key=lambda model: model.name != "model_p",
            ),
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
        if model.input_profile not in {"image", "polylines"}:
            raise ValueError(f"Unsupported model: {model.title}")
        snapshot = self.capture(volume)
        if model.input_profile == "image":
            return InferenceRequest(
                snapshot, connection, model.name, {}, "image", "Presegmentation", model.labels
            )
        _require(_missing_centerline(centerline))
        polylines = centerlines.collect_polylines(
            self.scene,
            centerlines.subject_hierarchy_item(centerline),
            snapshot.geometry.ijk_to_ras(),
        )
        return InferenceRequest(
            snapshot,
            connection,
            model.name,
            {"polylines_zyx": polylines},
            "polylines",
            "Refined segmentation",
            model.labels,
        )

    def import_result(self, result: InferenceResult) -> Any:
        """Add the labels as a new segmentation on the submitted grid, with provenance.

        Raises before changing the scene when the submitted volume changed meanwhile.
        """
        import slicer
        import vtk

        if not source_is_unchanged(self.scene, result.request.snapshot):
            raise ValueError(
                "The submitted volume changed or was removed. Result discarded; run again."
            )
        labelmap = self.scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        segmentation = None
        try:
            matrix = vtk.vtkMatrix4x4()
            slicer.util.updateVTKMatrixFromArray(
                matrix, result.request.snapshot.geometry.ijk_to_ras()
            )
            labelmap.SetIJKToRASMatrix(matrix)
            slicer.util.updateVolumeFromArray(labelmap, result.mask)
            segmentation = self.scene.AddNewNodeByClass(
                "vtkMRMLSegmentationNode", self.scene.GenerateUniqueName(result.request.output_name)
            )
            segmentation.CreateDefaultDisplayNodes()
            if not slicer.vtkSlicerSegmentationsModuleLogic.ImportLabelmapToSegmentationNode(
                labelmap, segmentation
            ):
                raise ValueError("Could not import the returned segmentation")
            # The import names a segment after the temporary labelmap; the model's labels
            # name each label value, as MONAI Label's own module names its segments.
            names = dict(result.request.labels)
            segments = segmentation.GetSegmentation()
            for index in range(segments.GetNumberOfSegments()):
                segment = segments.GetNthSegment(index)
                if segment.GetLabelValue() in names:
                    segment.SetName(names[segment.GetLabelValue()])
            segmentation.SetAttribute(PROVENANCE_ATTRIBUTE, result.provenance())
            return segmentation
        except Exception:
            if segmentation is not None:
                self.scene.RemoveNode(segmentation)
            raise
        finally:
            self.scene.RemoveNode(labelmap)

    def prepare_cleanup(self, segmentation: Any, segment_id: str) -> Any:
        """Copy the segment into a new editable segmentation; the original stays unchanged.

        The copy is shown in place of the original: the original's display is hidden, as
        the Data module's eye hides it, so the user can show it again there.
        """
        _require(missing_segment(segmentation, segment_id, "presegmentation"))
        output = self.scene.AddNewNodeByClass(
            "vtkMRMLSegmentationNode", self.scene.GenerateUniqueName("Cleaned segmentation")
        )
        try:
            output.CreateDefaultDisplayNodes()
            output.SetAndObserveTransformNodeID(segmentation.GetTransformNodeID())
            copy = output.GetSegmentation()
            copy.CopyConversionParameters(segmentation.GetSegmentation())
            if not copy.CopySegmentFromSegmentation(segmentation.GetSegmentation(), segment_id):
                raise ValueError("Could not copy the presegmentation")
            output.SetAttribute(SOURCE_ATTRIBUTE, segmentation.GetID())
        except Exception:
            self.scene.RemoveNode(output)
            raise
        if (display := segmentation.GetDisplayNode()) is not None:
            display.SetVisibility(False)
        return output

    @staticmethod
    def centerlines_available() -> bool:
        return centerlines.network_extraction() is not None

    def extract_centerlines(
        self, segmentation: Any, segment_id: str
    ) -> tuple[Any, NetworkExtraction]:
        """Add one Markups curve per VMTK branch below a new parent curve, and return both."""
        if not VesselRaySegmentationLogic.centerlines_available():
            raise RuntimeError(
                "Automatic centerlines require VMTK, which the SlicerVMTK extension provides. "
                "Install it, or create and edit Markups curves manually."
            )
        _require(missing_centerline_source(segmentation, segment_id))
        extraction = centerlines.extract_networks(segmentation, segment_id)
        if not extraction.curve_count:
            raise ValueError("No centerlines found. Check the cleaned segmentation.")
        root = self.scene.AddNewNodeByClass(
            "vtkMRMLMarkupsCurveNode", self.scene.GenerateUniqueName("Vessel centerlines")
        )
        centerlines.add_network_curves(extraction.network, root)
        return root, extraction

    def create_centerline(self) -> Any:
        """Create an editable, empty native curve; the user supplies its geometry."""
        curve = self.scene.AddNewNodeByClass(
            "vtkMRMLMarkupsCurveNode", self.scene.GenerateUniqueName("Vessel centerline")
        )
        curve.CreateDefaultDisplayNodes()
        curve.SetCurveTypeToLinear()
        return curve

    def cleanup(self) -> None:
        self.snapshot = None
