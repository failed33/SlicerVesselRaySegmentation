"""MRML snapshots, editable segmentation copies and native editing panels."""

from __future__ import annotations

from typing import Any

from .monai.images import VolumeSnapshot

ISLANDS_EFFECT = "Vessel islands"  # Segment Editor selects effects by name


def capture_volume(volume: Any) -> VolumeSnapshot:
    import slicer
    import vtk

    if volume is None or not volume.IsA("vtkMRMLScalarVolumeNode"):
        raise ValueError("Select the input CT volume")
    if volume.GetParentTransformNode():
        raise ValueError("Harden or resample the CT transform before inference")
    matrix = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(matrix)
    return VolumeSnapshot.capture(
        slicer.util.arrayFromVolume(volume),
        slicer.util.arrayFromVTKMatrix(matrix),
        (volume.GetID(), volume.GetName()),
    )


def source_is_unchanged(snapshot: VolumeSnapshot) -> bool:
    """Check the live source only on the UI thread before accepting its response."""
    import slicer
    import vtk

    node = slicer.mrmlScene.GetNodeByID(snapshot.source_id)
    if node is None or node.GetParentTransformNode() or node.GetImageData() is None:
        return False
    matrix = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(matrix)
    return snapshot.matches(
        slicer.util.arrayFromVolume(node),
        slicer.util.arrayFromVTKMatrix(matrix),
        (node.GetID(), snapshot.source_name),
    )


def import_result(result: Any) -> Any:
    """Materialize only a finished, geometry-validated response on the UI thread."""
    import slicer
    import vtk

    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
    segmentation = None
    try:
        matrix = vtk.vtkMatrix4x4()
        slicer.util.updateVTKMatrixFromArray(matrix, result.request.snapshot.geometry.ijk_to_ras())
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
        segmentation.SetAttribute("VesselRaySegmentation.Provenance", result.provenance())
        return segmentation
    except Exception:
        if segmentation is not None:
            slicer.mrmlScene.RemoveNode(segmentation)
        raise
    finally:
        slicer.mrmlScene.RemoveNode(labelmap)


def prepare_cleanup(segmentation: Any, segment_id: str) -> Any:
    """Copy the presegmentation into a separate editable segmentation; keep the original."""
    import slicer

    if segmentation is None or not segment_id:
        raise ValueError("Select the presegmentation")
    output = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Cleaned segmentation")
    try:
        output.CreateDefaultDisplayNodes()
        output.SetAndObserveTransformNodeID(segmentation.GetTransformNodeID())
        copy = output.GetSegmentation()
        copy.CopyConversionParameters(segmentation.GetSegmentation())
        if not copy.CopySegmentFromSegmentation(segmentation.GetSegmentation(), segment_id):
            raise ValueError("Could not copy the presegmentation")
        output.SetAttribute("VesselRaySegmentation.SourceARG", segmentation.GetID())
        return output
    except Exception:
        slicer.mrmlScene.RemoveNode(output)
        raise


def open_segment_editor(segmentation: Any, volume: Any, segment_id: str) -> None:
    """Select the segment in Segment Editor with island removal active.

    SlicerWeb ports a fixed set of desktop effects, so it opens native Islands there.
    """
    import sys

    import slicer

    if segmentation is None or not segment_id:
        raise ValueError("Create or select a cleaned segmentation first")
    if sys.platform == "emscripten":
        from slicerweb import segment_editor

        from .browser import open_panel

        open_panel("SegmentEditor")
        segment_editor.editor().setup(segmentation.GetID(), volume.GetID() if volume else None)
        segment_editor.editor().selectSegment(segment_id)
        segment_editor.segmentEditorSetEffectParameter(
            "Islands", "Operation", "REMOVE_SMALL_ISLANDS"
        )
        segment_editor.editor().setEffect("Islands")
        return
    if slicer.util.mainWindow() is not None:
        slicer.util.selectModule("SegmentEditor")
    widget = slicer.modules.segmenteditor.widgetRepresentation().self()
    widget.editor.setSegmentationNode(segmentation)
    widget.editor.setSourceVolumeNode(volume)
    widget.editor.setCurrentSegmentID(segment_id)
    widget.editor.setActiveEffectByName(ISLANDS_EFFECT)
