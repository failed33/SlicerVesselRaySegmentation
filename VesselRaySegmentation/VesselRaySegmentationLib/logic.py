"""Workflow operations on native MRML nodes: capture, import and centerlines.

They need MRML and VTK only, not the application: the scene is passed in, so any host with
Slicer's MRML runs them. ``validation`` states what each operation needs and ``messages``
what a host reports about it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from .monai.contracts import ConnectionSettings, InputProfile, ModelDescriptor
from .monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from .validation import (
    missing_centerline,
    missing_centerline_source,
    missing_hardening,
    missing_volume,
    require,
)
from .vessels import centerlines, markups
from .vessels.centerlines import NetworkExtraction

PROVENANCE_ATTRIBUTE = "VesselRaySegmentation.Provenance"
PREFERRED_REFINEMENT_MODEL = "model_p"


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


def _add_to_segment(labelmap: Any, segmentation: Any, segment_id: str) -> None:
    """Union a binary labelmap volume into one segment, as Segment Editor's Add does."""
    import slicer

    logic = slicer.vtkSlicerSegmentationsModuleLogic
    image = logic.CreateOrientedImageDataFromVolumeNode(labelmap)
    image.UnRegister(None)  # the factory returns an owning reference that Python also counts
    if not logic.SetBinaryLabelmapToSegment(
        image, segmentation, segment_id, logic.MODE_MERGE_MAX, image.GetExtent()
    ):
        raise ValueError("Could not add the result to the selected segment")


def _add_segments(labelmap: Any, segmentation: Any, labels: tuple[tuple[int, str], ...]) -> None:
    """Import each label value as a new segment that carries the model's name for it.

    The import names a segment after the temporary labelmap; the model's labels name each
    label value, as MONAI Label's own module names its segments.
    """
    import slicer

    segments = segmentation.GetSegmentation()
    first_new = segments.GetNumberOfSegments()
    if not slicer.vtkSlicerSegmentationsModuleLogic.ImportLabelmapToSegmentationNode(
        labelmap, segmentation
    ):
        raise ValueError("Could not import the returned segmentation")
    names = dict(labels)
    for index in range(first_new, segments.GetNumberOfSegments()):
        segment = segments.GetNthSegment(index)
        if segment.GetLabelValue() in names:
            segment.SetName(names[segment.GetLabelValue()])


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
        """Prefer named foreground segments for presegmentation and ModelP for refinement."""
        return (
            sorted(
                (m for m in models.values() if m.input_profile == InputProfile.IMAGE),
                key=lambda model: sum(value > 0 for value, _ in model.labels),
                reverse=True,
            ),
            sorted(
                (m for m in models.values() if m.input_profile == InputProfile.POLYLINES),
                key=lambda model: model.name != PREFERRED_REFINEMENT_MODEL,
            ),
        )

    def capture(self, volume: Any) -> VolumeSnapshot:
        """Copy the CT, returning the previous snapshot object while the volume is unchanged.

        Image sessions are reused per snapshot object, so an unchanged CT is not uploaded again.
        """
        require(missing_volume(volume))
        contents = _volume_contents(volume)
        source = (volume.GetID(), volume.GetName())
        if self.snapshot is None or not self.snapshot.matches(*contents, source):
            self.snapshot = VolumeSnapshot.capture(*contents, source)
        return self.snapshot

    def request(
        self, volume: Any, model: ModelDescriptor, connection: ConnectionSettings, centerline: Any
    ) -> InferenceRequest:
        """Capture the inputs ``model`` declares; polylines are read in the CT's voxel grid."""
        if model.input_profile is None or model.input_profile not in tuple(InputProfile):
            raise ValueError(f"Unsupported model: {model.title}")
        snapshot = self.capture(volume)
        parameters = {}
        title = "Presegmentation"
        if model.input_profile == InputProfile.POLYLINES:
            require(missing_centerline(centerline))
            item = markups.subject_hierarchy_item(centerline)
            parameters["polylines_zyx"] = markups.collect_polylines(
                self.scene, item, snapshot.geometry.ijk_to_ras()
            )
            title = "Refined segmentation"
        return InferenceRequest(
            snapshot, connection, model.name, parameters, model.input_profile, title, model.labels
        )

    def import_result(
        self, result: InferenceResult, segmentation: Any = None, segment_id: str = ""
    ) -> Any:
        """Add the labels on the submitted grid and return the segmentation that holds them.

        They are added to the voxels of ``segment_id``; its other segments stay unchanged.
        Without it they become new segments of ``segmentation``, and without that of a new
        segmentation, which records provenance.

        Raises before changing the scene when the submitted volume changed meanwhile.
        """
        request = result.request
        if not source_is_unchanged(self.scene, request.snapshot):
            raise ValueError(
                "The submitted volume changed or was removed. Result discarded; run again."
            )
        if segmentation is not None and segmentation.GetScene() != self.scene:
            raise ValueError(
                "The selected segmentation was removed. Select an output and run again."
            )
        if segment_id and (
            segmentation is None or not segmentation.GetSegmentation().GetSegment(segment_id)
        ):
            raise ValueError("The selected segment was removed. Select an output and run again.")
        require(missing_hardening(segmentation))
        if segment_id:
            with self._labelmap(request.snapshot, (result.mask > 0).astype(np.uint8)) as labelmap:
                _add_to_segment(labelmap, segmentation, segment_id)
            return segmentation
        with self._labelmap(request.snapshot, result.mask) as labelmap:
            if segmentation is None:
                return self._create_segmentation(labelmap, result)
            _add_segments(labelmap, segmentation, request.labels)
            return segmentation

    @contextmanager
    def _labelmap(self, snapshot: VolumeSnapshot, labels: np.ndarray) -> Iterator[Any]:
        """A labelmap volume of ``labels`` on the submitted grid, in the scene while it is used."""
        import slicer
        import vtk

        labelmap = self.scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        try:
            matrix = vtk.vtkMatrix4x4()
            slicer.util.updateVTKMatrixFromArray(matrix, snapshot.geometry.ijk_to_ras())
            labelmap.SetIJKToRASMatrix(matrix)
            slicer.util.updateVolumeFromArray(labelmap, labels)
            yield labelmap
        finally:
            self.scene.RemoveNode(labelmap)

    def _create_segmentation(self, labelmap: Any, result: InferenceResult) -> Any:
        """A new segmentation of the labels; a failed import leaves none behind."""
        segmentation = self.scene.AddNewNodeByClass(
            "vtkMRMLSegmentationNode", self.scene.GenerateUniqueName(result.request.output_name)
        )
        try:
            segmentation.CreateDefaultDisplayNodes()
            segmentation.SetAttribute(PROVENANCE_ATTRIBUTE, result.provenance())
            _add_segments(labelmap, segmentation, result.request.labels)
        except Exception:
            self.scene.RemoveNode(segmentation)
            raise
        return segmentation

    @staticmethod
    def centerlines_available() -> bool:
        return centerlines.vmtk_available()

    def extract_centerlines(
        self, segmentation: Any, segment_id: str = ""
    ) -> tuple[Any, NetworkExtraction]:
        """Add one Markups curve per VMTK branch below a new parent curve, and return both.

        Without a segment ID, all segments are traced as one vessel.
        """
        if not centerlines.vmtk_available():
            raise RuntimeError(
                "Automatic centerlines require VMTK, which the SlicerVMTK extension provides. "
                "Install it, or create and edit Markups curves manually."
            )
        require(missing_centerline_source(segmentation))
        extraction = centerlines.extract_networks(segmentation, segment_id)
        if not extraction.curve_count:
            raise ValueError("No centerlines found. Check the vessel segmentation.")
        root = self.scene.AddNewNodeByClass(
            "vtkMRMLMarkupsCurveNode", self.scene.GenerateUniqueName("Vessel centerlines")
        )
        markups.add_network_curves(extraction.network, root)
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
