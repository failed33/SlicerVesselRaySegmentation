"""Server setup → presegmentation → cleanup → centerlines → refinement."""

import sys
from pathlib import Path

import numpy as np
import slicer
import vtk
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin
from VesselRaySegmentationLib import VesselRaySegmentationLogic
from VesselRaySegmentationLib.monai.contracts import ConnectionSettings, ModelDescriptor
from VesselRaySegmentationLib.monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from VesselRaySegmentationLib.parameters import VesselRaySegmentationParameterNode
from VesselRaySegmentationLib.widgets import WorkflowPanel


class VesselRaySegmentation(ScriptedLoadableModule):
    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.parent.title = "Vessel Ray Segmentation"
        self.parent.categories = ["Vascular Modeling"]
        self.parent.dependencies = ["Markups", "Segmentations", "SegmentEditor"]
        self.parent.contributors = ["Moritz Kirschner"]
        self.parent.helpText = "Presegment the vessels, clean up a copy, generate or edit centerlines, then refine the segmentation. Generating centerlines requires the SlicerVMTK extension."
        self.parent.acknowledgementText = "Inspiration from nnunet-interactive"
        if sys.platform != "emscripten":  # SlicerWeb opens its native Islands effect instead
            slicer.app.connect("startupCompleted()", register_islands_effect)


def register_islands_effect() -> None:
    import qSlicerSegmentationsEditorEffectsPythonQt as effects

    effect = effects.qSlicerSegmentEditorScriptedEffect(None)
    source = Path(__file__).parent / "SegmentEditorVesselIslandsLib/SegmentEditorEffect.py"
    effect.setPythonSource(source.as_posix())
    effect.self().register()


class VesselRaySegmentationWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Slicer's scripted-module widget: .ui layout, scene-saved parameter node, workflow."""

    def __init__(self, parent=None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self._parameterNode = None
        self._parameterNodeGuiTag = None

    def setup(self) -> None:
        super().setup()
        uiWidget = slicer.util.loadUI(self.resourcePath("UI/VesselRaySegmentation.ui"))
        self.layout.addWidget(uiWidget)
        self.ui = slicer.util.childWidgetVariables(uiWidget)
        uiWidget.setMRMLScene(slicer.mrmlScene)
        self.logic = VesselRaySegmentationLogic(slicer.mrmlScene)
        self.workflow = WorkflowPanel(self.ui, self.logic)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
        self.initializeParameterNode()

    def cleanup(self) -> None:
        self.removeObservers()
        self.setParameterNode(None)
        self.workflow.cleanup()

    def enter(self) -> None:
        self.initializeParameterNode()

    def exit(self) -> None:
        self.setParameterNode(None)

    def onSceneStartClose(self, _caller, _event) -> None:
        self.setParameterNode(None)
        self.workflow.scene_closing()

    def onSceneEndClose(self, _caller, _event) -> None:
        if self.parent.isEntered:
            self.initializeParameterNode()

    def getParameterNode(self) -> VesselRaySegmentationParameterNode:
        """The module's parameter node, Slicer's singleton for this module in the scene."""
        owner = ScriptedLoadableModuleLogic()
        owner.moduleName = self.moduleName
        return VesselRaySegmentationParameterNode(owner.getParameterNode())

    def initializeParameterNode(self) -> None:
        parameterNode = self.getParameterNode()
        self.setParameterNode(parameterNode)
        if not parameterNode.ctVolume:
            parameterNode.ctVolume = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLScalarVolumeNode")

    def setParameterNode(self, parameterNode) -> None:
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
        self._parameterNode = parameterNode
        if parameterNode:
            self._parameterNodeGuiTag = parameterNode.connectGui(self.ui)
        self.workflow.bind(parameterNode)


class VesselRaySegmentationTest(ScriptedLoadableModuleTest):
    """Identical real MRML and widget checks in desktop Slicer and SlicerWeb."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        for name in (
            "test_component_cleanup_preserves_prediction",
            "test_volume_file_geometry",
            "test_centerline_snapshot_keeps_world_geometry",
            "test_model_profiles",
            "test_widget_has_production_workflow",
            "test_missing_vmtk_is_explicit",
            "test_editor_uses_selected_segment",
        ):
            self.setUp()
            getattr(self, name)()

    def _prediction(self):
        array = np.zeros((8, 9, 10), dtype=np.int16)
        matrix = np.eye(4)
        angle = np.pi / 5
        matrix[:3, :3] = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        ) * [0.5, 1.0, 2.0]
        matrix[:3, 3] = [10.0, -20.0, 30.0]
        volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "CT fixture")
        slicer.util.updateVolumeFromArray(volume, array)
        geometry = vtk.vtkMatrix4x4()
        slicer.util.updateVTKMatrixFromArray(geometry, matrix)
        volume.SetIJKToRASMatrix(geometry)
        snapshot = VesselRaySegmentationLogic(slicer.mrmlScene).capture(volume)
        request = InferenceRequest(snapshot, ConnectionSettings(), "arg_fixture", {}, "image")
        mask = np.zeros(array.shape, dtype=np.uint8)
        mask[1:4, 1:4, 1:4] = 1
        mask[6, 7, 8] = 1
        result = InferenceResult(mask, request, {"test_only": True})
        return VesselRaySegmentationLogic(slicer.mrmlScene).import_result(result), result

    def test_component_cleanup_preserves_prediction(self) -> None:
        import sys

        from VesselRaySegmentationLib.vessels.islands import find_islands

        original, result = self._prediction()
        segment_id = original.GetSegmentation().GetNthSegmentID(0)
        reference = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        slicer.util.updateVolumeFromArray(reference, result.request.snapshot.array)
        matrix = vtk.vtkMatrix4x4()
        slicer.util.updateVTKMatrixFromArray(matrix, result.request.snapshot.geometry.ijk_to_ras())
        reference.SetIJKToRASMatrix(matrix)
        cleaned = VesselRaySegmentationLogic(slicer.mrmlScene).prepare_cleanup(original, segment_id)
        self.assertNotEqual(original.GetID(), cleaned.GetID())
        cleaned_id = cleaned.GetSegmentation().GetNthSegmentID(0)

        def mask(node, segment):
            return slicer.util.arrayFromSegmentBinaryLabelmap(node, segment, reference)

        np.testing.assert_array_equal(mask(cleaned, cleaned_id), result.mask)
        islands = find_islands(result.mask > 0)
        self.assertEqual(sorted(islands.sizes[1:]), [1, 27])
        self.assertEqual(int(islands.keep(2).sum()), 27)
        self.assertEqual(islands.scale.size(islands.scale.fraction(27)), 27)
        _starts, heights = islands.histogram(48)
        self.assertAlmostEqual(float(heights.max()), np.log10(28))
        self.assertAlmostEqual(float(heights[0]), np.log10(2), msg="the speck stays visible")
        corner = np.zeros((3, 3, 3), bool)
        corner[0, 0, 0] = corner[1, 1, 1] = True
        self.assertEqual(len(find_islands(corner).sizes), 2, "corner contacts form one island")
        if sys.platform == "emscripten":
            return  # SlicerWeb cannot load scripted effects; it opens native Islands
        WorkflowPanel.open_segment_editor(cleaned, reference, cleaned_id)
        editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor
        effect = editor.activeEffect()
        self.assertEqual(effect.name, "Vessel islands")
        islands_effect = effect.self()
        self.assertFalse(islands_effect.applyButton.enabled)
        islands_effect.minimumSizeSpinBox.value = 2  # preview
        self.assertEqual(int(mask(cleaned, cleaned_id).sum()), 27)
        self.assertTrue(islands_effect.applyButton.enabled)
        editor.setActiveEffect(None)  # leaving without Apply restores the islands
        np.testing.assert_array_equal(mask(cleaned, cleaned_id), result.mask)
        editor.setActiveEffect(effect)
        islands_effect.minimumSizeSpinBox.value = 3
        islands_effect.applyButton.click()
        editor.setActiveEffect(None)
        self.assertEqual(int(mask(cleaned, cleaned_id).sum()), 27)
        np.testing.assert_array_equal(mask(original, segment_id), result.mask)
        editor.undo()  # one undo step returns to the unfiltered copy
        np.testing.assert_array_equal(mask(cleaned, cleaned_id), result.mask)

    def test_volume_file_geometry(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from VesselRaySegmentationLib.logic import source_is_unchanged

        _prediction, result = self._prediction()
        snapshot = VolumeSnapshot.capture(
            result.mask,
            result.request.snapshot.geometry.ijk_to_ras(),
            ("mask", "mask fixture"),
        )
        with TemporaryDirectory() as temporary:
            for suffix in (".nrrd", ".nii.gz"):
                path = Path(temporary) / ("mask" + suffix)
                snapshot.write_image(path)
                np.testing.assert_array_equal(result.request.snapshot.read_mask(path), result.mask)
            shifted = np.array(snapshot.geometry.ijk_to_ras(), copy=True)
            shifted[0, 3] += 1
            wrong = VolumeSnapshot.capture(result.mask, shifted, ("wrong", "wrong geometry"))
            wrong.write_image(path)
            with self.assertRaisesRegex(ValueError, "physical geometry"):
                result.request.snapshot.read_mask(path)
        volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Editable CT")
        slicer.util.updateVolumeFromArray(volume, np.zeros((3, 4, 5), np.int16))
        captured = VesselRaySegmentationLogic(slicer.mrmlScene).capture(volume)
        self.assertTrue(source_is_unchanged(slicer.mrmlScene, captured))
        slicer.util.arrayFromVolume(volume)[0, 0, 0] = 1
        self.assertFalse(source_is_unchanged(slicer.mrmlScene, captured))
        request = InferenceRequest(captured, ConnectionSettings(), "fixture", {}, "image")
        nodes_before = slicer.mrmlScene.GetNumberOfNodes()
        with self.assertRaisesRegex(ValueError, "submitted volume changed"):
            VesselRaySegmentationLogic(slicer.mrmlScene).import_result(
                InferenceResult(np.ones(captured.geometry.shape_zyx, np.uint8), request, {})
            )
        self.assertEqual(slicer.mrmlScene.GetNumberOfNodes(), nodes_before)

    def test_centerline_snapshot_keeps_world_geometry(self) -> None:
        from VesselRaySegmentationLib.vessels.centerlines import collect_polylines

        logic = VesselRaySegmentationLogic(slicer.mrmlScene)
        root = logic.create_centerline()
        curve = logic.create_centerline()
        curve.AddControlPoint(vtk.vtkVector3d(1.25, 2.5, 3.75))
        curve.AddControlPoint(vtk.vtkVector3d(5.25, 2.5, 3.75))
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        matrix = vtk.vtkMatrix4x4()
        matrix.SetElement(0, 3, 10)
        transform.SetMatrixTransformToParent(matrix)
        curve.SetAndObserveTransformNodeID(transform.GetID())
        hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        root_id = hierarchy.GetItemByDataNode(root)
        hierarchy.SetItemParent(hierarchy.GetItemByDataNode(curve), root_id)
        polylines = collect_polylines(slicer.mrmlScene, root_id, np.eye(4))
        self.assertEqual(len(polylines), 1)
        np.testing.assert_allclose(polylines[0][0], [3.75, 2.5, 11.25])
        np.testing.assert_allclose(polylines[0][-1], [3.75, 2.5, 15.25])

    def test_model_profiles(self) -> None:
        models = {
            name: ModelDescriptor(name, name, "", (), profile)
            for name, profile in [
                ("arg", "image"),
                ("model_o", "polylines"),
                ("model_p", "polylines"),
                ("unknown", "other"),
            ]
        }
        arg, refinement = VesselRaySegmentationLogic.select_models(models)
        self.assertEqual([model.name for model in arg], ["arg"])
        self.assertEqual([model.name for model in refinement], ["model_p", "model_o"])
        del models["model_p"]
        _, refinement = VesselRaySegmentationLogic.select_models(models)
        self.assertEqual([model.name for model in refinement], ["model_o"])

    def test_widget_has_production_workflow(self) -> None:
        module = slicer.app.moduleManager().module("VesselRaySegmentation")
        self.assertIsNotNone(module, "The installed production module must be discovered")
        representation = module.widgetRepresentation()
        widget = representation.self() if hasattr(representation, "self") else representation
        self.assertIsNone(getattr(module, "_setupError", None))
        self.assertIsInstance(widget.logic, VesselRaySegmentationLogic)
        panel = widget.workflow
        self.assertEqual(panel.arg_button.text, "Run presegmentation")
        self.assertEqual(panel.model_o_button.text, "Run refinement")
        # Each action is enabled only by valid inputs and says what is missing.
        endpoint = panel.endpoint.text
        try:
            panel.endpoint.text = "ftp://server"
            self.assertFalse(panel.refresh_button.enabled)
            self.assertIn("http://", panel.refresh_button.toolTip)
            panel.endpoint.text = "http://127.0.0.1:8000"
            self.assertTrue(panel.refresh_button.enabled)
        finally:
            panel.endpoint.text = endpoint
        missing = "Refresh models to choose a presegmentation model."
        self.assertFalse(panel.arg_button.enabled)
        self.assertIn(missing, panel.arg_button.toolTip)
        self.assertEqual(panel.steps[1].feedback.status.text, missing)
        self.assertTrue(panel.steps[1].feedback.discard_button.isHidden())
        self.assertFalse(panel.cleanup_button.enabled)
        widget.initializeParameterNode()
        prediction, _result = self._prediction()
        segment_id = prediction.GetSegmentation().GetNthSegmentID(0)
        panel.arg_segment.setCurrentNode(prediction)
        panel.arg_segment.setCurrentSegmentID(segment_id)
        self.assertTrue(panel.cleanup_button.enabled)
        # Selections are saved with the scene and restored from it.
        parameters = widget.getParameterNode()
        self.assertEqual(parameters.presegmentation.GetID(), prediction.GetID())
        self.assertEqual(parameters.presegmentationSegmentID, segment_id)
        parameters.cleanedSegmentation = prediction
        parameters.cleanedSegmentID = segment_id
        widget.setParameterNode(parameters)
        self.assertEqual(panel.cleaned_segment.currentNode().GetID(), prediction.GetID())
        self.assertEqual(panel.cleaned_segment.currentSegmentID(), segment_id)
        panel.timeout.value = 120
        self.assertEqual(parameters.timeoutSeconds, 120)
        if not panel.logic.centerlines_available():
            self.assertIn("SlicerVMTK", panel.extract_button.toolTip)

    def test_missing_vmtk_is_explicit(self) -> None:
        if not VesselRaySegmentationLogic.centerlines_available():
            with self.assertRaisesRegex(RuntimeError, "SlicerVMTK"):
                VesselRaySegmentationLogic(slicer.mrmlScene).extract_centerlines(None, "")

    def test_editor_uses_selected_segment(self) -> None:
        import sys

        segmentation, _result = self._prediction()
        selected = segmentation.GetSegmentation().AddEmptySegment("edited", "Selected vessel")
        WorkflowPanel.open_segment_editor(segmentation, None, selected)
        if sys.platform == "emscripten":
            from slicerweb import segment_editor

            actual = segment_editor.editor().logic.GetCurrentSegmentID()
        else:
            actual = (
                slicer.modules.segmenteditor.widgetRepresentation().self().editor.currentSegmentID()
            )
        self.assertEqual(actual, selected)
