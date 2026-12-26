"""Server setup → presegmentation → centerlines → refinement."""

import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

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
from VesselRaySegmentationLib.logic import VesselRaySegmentationLogic, source_is_unchanged
from VesselRaySegmentationLib.messages import added
from VesselRaySegmentationLib.monai.contracts import ConnectionSettings, ModelDescriptor
from VesselRaySegmentationLib.monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from VesselRaySegmentationLib.parameters import VesselRaySegmentationParameterNode
from VesselRaySegmentationLib.ui.host import host_tasks
from VesselRaySegmentationLib.vessels import centerlines
from VesselRaySegmentationLib.vessels.islands import ISLANDS_EFFECT, find_islands
from VesselRaySegmentationLib.vessels.markups import collect_polylines
from VesselRaySegmentationLib.widgets import WorkflowPanel


class VesselRaySegmentation(ScriptedLoadableModule):
    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.parent.title = "Vessel Ray Segmentation"
        self.parent.categories = ["Vascular Modeling"]
        self.parent.dependencies = ["Markups", "Segmentations", "SegmentEditor"]
        self.parent.contributors = ["Moritz Kirschner"]
        self.parent.helpText = "Presegment the vessels, generate or edit centerlines, then refine the segmentation. Generating centerlines requires the SlicerVMTK extension."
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
        # Each collapsible section owns its form. Share the native label width across them.
        if sys.platform != "emscripten":  # SlicerWeb aligns form rows in its responsive layout.
            labels = [label for name, label in vars(self.ui).items() if name.endswith("Label")]
            width = max(label.sizeHint.width() for label in labels)
            for label in labels:
                label.setMinimumWidth(width)
        self.logic = VesselRaySegmentationLogic(slicer.mrmlScene)
        self.workflow = WorkflowPanel(self.ui, self.logic, host_tasks())
        uiWidget.setMRMLScene(slicer.mrmlScene)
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
            "test_islands_effect_previews_and_applies",
            "test_volume_file_geometry",
            "test_centerline_snapshot_keeps_world_geometry",
            "test_result_is_added_to_the_selected_segment",
            "test_all_segments_trace_as_one_vessel",
            "test_model_profiles",
            "test_widget_has_production_workflow",
            "test_missing_vmtk_is_explicit",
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

    def test_islands_effect_previews_and_applies(self) -> None:
        segmentation, result = self._prediction()
        segment_id = segmentation.GetSegmentation().GetNthSegmentID(0)
        reference = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        slicer.util.updateVolumeFromArray(reference, result.request.snapshot.array)
        matrix = vtk.vtkMatrix4x4()
        slicer.util.updateVTKMatrixFromArray(matrix, result.request.snapshot.geometry.ijk_to_ras())
        reference.SetIJKToRASMatrix(matrix)

        def mask():
            return slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, reference)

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
            return  # SlicerWeb cannot load scripted effects
        editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor
        editor.setSegmentationNode(segmentation)
        editor.setSourceVolumeNode(reference)
        editor.setCurrentSegmentID(segment_id)
        editor.setActiveEffectByName(ISLANDS_EFFECT)
        effect = editor.activeEffect()
        self.assertEqual(effect.name, "Vessel islands")
        islands_effect = effect.self()
        self.assertFalse(islands_effect.applyButton.enabled)
        islands_effect.minimumSizeSpinBox.value = 2  # preview
        self.assertEqual(int(mask().sum()), 27)
        self.assertTrue(islands_effect.applyButton.enabled)
        editor.setActiveEffect(None)  # leaving without Apply restores the islands
        np.testing.assert_array_equal(mask(), result.mask)
        editor.setActiveEffect(effect)
        islands_effect.minimumSizeSpinBox.value = 3
        islands_effect.applyButton.click()
        editor.setActiveEffect(None)
        self.assertEqual(int(mask().sum()), 27)
        editor.undo()  # one undo step returns to the unfiltered segment
        np.testing.assert_array_equal(mask(), result.mask)

    def test_volume_file_geometry(self) -> None:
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

    def test_result_is_added_to_the_selected_segment(self) -> None:
        logic = VesselRaySegmentationLogic(slicer.mrmlScene)
        segmentation, result = self._prediction()
        segments = segmentation.GetSegmentation()
        presegmented = segments.GetNthSegmentID(0)
        target = segments.AddEmptySegment("", "R-M1")
        volume = slicer.mrmlScene.GetNodeByID(result.request.snapshot.source_id)

        def mask(segment_id):
            return slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, volume)

        overlapping = np.zeros_like(result.mask)
        overlapping[2:5, 2:5, 2:5] = 1
        labelled = np.zeros_like(result.mask)
        labelled[5, 6, 7] = 3
        for refinement in (overlapping, labelled):
            output = logic.import_result(
                InferenceResult(refinement, result.request, {}), segmentation, target
            )
            self.assertEqual(output.GetID(), segmentation.GetID())
        np.testing.assert_array_equal(mask(target), (overlapping | labelled) > 0)
        np.testing.assert_array_equal(mask(presegmented), result.mask)
        self.assertEqual(segments.GetNumberOfSegments(), 2)
        self.assertEqual(added(segmentation, target), "Added to R-M1.")
        # Without a segment, the labels become new segments of the selected segmentation.
        labelled[1:3, 0, 0] = 36
        request = replace(result.request, labels=((3, "L-P1P2"), (36, "L-ICA-C1-C5")))
        logic.import_result(InferenceResult(labelled, request, {}), segmentation)
        self.assertEqual(segments.GetNumberOfSegments(), 4)
        self.assertEqual(segments.GetNthSegment(2).GetName(), "L-P1P2")
        self.assertEqual(segments.GetNthSegment(3).GetName(), "L-ICA-C1-C5")
        np.testing.assert_array_equal(mask(segments.GetNthSegmentID(2)), labelled == 3)
        np.testing.assert_array_equal(mask(segments.GetNthSegmentID(3)), labelled == 36)
        np.testing.assert_array_equal(mask(presegmented), result.mask)
        self.assertEqual(added(segmentation, ""), f"Added to {segmentation.GetName()}.")
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        segmentation.SetAndObserveTransformNodeID(transform.GetID())
        with self.assertRaisesRegex(ValueError, "Harden the segmentation"):
            logic.import_result(InferenceResult(labelled, request, {}), segmentation, target)

    def test_all_segments_trace_as_one_vessel(self) -> None:
        segmentation, result = self._prediction()
        labels = np.zeros_like(result.mask)
        labels[1:4, 1:4, 4:7] = 2  # continues the prediction's vessel along x
        request = replace(result.request, labels=((2, "R-M1"),))
        logic = VesselRaySegmentationLogic(slicer.mrmlScene)
        logic.import_result(InferenceResult(labels, request, {}), segmentation)
        segments = segmentation.GetSegmentation()
        self.assertEqual(segments.GetNumberOfSegments(), 2)

        def parts(segment_id):
            surface = centerlines.bridged_surface(segmentation, segment_id)
            return len(list(centerlines.surface_components(surface)))

        # The prediction is a vessel and a speck; the second segment joins the vessel.
        self.assertEqual([parts(segments.GetNthSegmentID(index)) for index in range(2)], [2, 1])
        self.assertEqual(parts(""), 2)
        for index in range(2):
            segments.GetNthSegment(index).RemoveAllRepresentations()
        self.assertEqual(centerlines.bridged_surface(segmentation, "").GetNumberOfPoints(), 0)

    def test_model_profiles(self) -> None:
        models = {
            name: ModelDescriptor(
                name,
                name,
                "",
                ((1, "R-M1"), (2, "L-M1")) if name == "ta36" else ((1, "vessel"),),
                profile,
            )
            for name, profile in [
                ("arg", "image"),
                ("ta36", "image"),
                ("model_o", "polylines"),
                ("model_p", "polylines"),
                ("unknown", "other"),
            ]
        }
        presegmentation, refinement = VesselRaySegmentationLogic.select_models(models)
        self.assertEqual([model.name for model in presegmentation], ["ta36", "arg"])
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
        presegmentation, extraction = panel.presegmentation_step, panel.centerlines_step
        self.assertEqual(presegmentation.button.text, "Run presegmentation")
        self.assertEqual(panel.refinement_step.button.text, "Run refinement")
        # Each action is enabled only by valid inputs and says what is missing.
        endpoint = panel.endpoint.text
        try:
            panel.endpoint.text = "ftp://server"
            self.assertFalse(panel.setup_step.button.enabled)
            self.assertIn("http://", panel.setup_step.button.toolTip)
            panel.endpoint.text = "http://127.0.0.1:8000"
            self.assertTrue(panel.setup_step.button.enabled)
        finally:
            panel.endpoint.text = endpoint
        missing = "Initialize to choose a presegmentation model."
        self.assertFalse(presegmentation.button.enabled)
        self.assertIn(missing, presegmentation.button.toolTip)
        self.assertFalse(panel.presegmentation_model.enabled)
        self.assertTrue(presegmentation.feedback.status.isHidden())
        self.assertTrue(presegmentation.feedback.discard_button.isHidden())
        widget.initializeParameterNode()
        prediction, result = self._prediction()
        # The form defines which nodes are selectable even before the workflow binds.
        form = slicer.util.loadUI(widget.resourcePath("UI/VesselRaySegmentation.ui"))
        try:
            form.setMRMLScene(slicer.mrmlScene)
            ui = slicer.util.childWidgetVariables(form)
            for selector in (
                ui.presegmentedSegmentationSelector,
                ui.vesselSegmentationSelector,
                ui.refinedSegmentationSelector,
            ):
                with self.subTest(selector=selector.objectName):
                    self.assertTrue(selector.noneEnabled)
                    self.assertEqual(
                        [selector.nodeFromIndex(i) for i in range(selector.nodeCount())],
                        [prediction],
                    )
        finally:
            form.setMRMLScene(None)
            form.deleteLater()
        segment_id = prediction.GetSegmentation().GetNthSegmentID(0)
        # A segmentation is traced as a whole unless one of its segments is chosen.
        panel.vessel_segment.setCurrentNode(prediction)
        self.assertEqual(panel.vessel_segment.segment_combo.currentText, "All segments")
        self.assertEqual(panel.vessel_segment.currentSegmentID(), "")
        if panel.logic.centerlines_available():
            self.assertTrue(extraction.button.enabled)
        # Segments added or renamed later are listed without reselecting the segmentation.
        added_id = prediction.GetSegmentation().AddEmptySegment("", "R-M1")
        self.assertTrue(panel.vessel_segment.stale)
        panel.vessel_segment.setCurrentSegmentID(added_id)
        self.assertEqual(panel.vessel_segment.segment_combo.currentText, "R-M1")
        prediction.GetSegmentation().GetSegment(added_id).SetName("L-M1")
        self.assertEqual(panel.vessel_segment.currentSegmentID(), added_id)
        self.assertEqual(panel.vessel_segment.segment_combo.currentText, "L-M1")
        prediction.GetSegmentation().RemoveSegment(added_id)
        self.assertEqual(panel.vessel_segment.currentSegmentID(), "")
        self.assertEqual(panel.refined_segment.segment_combo.currentText, "Create new segment")
        panel.vessel_segment.setCurrentSegmentID(segment_id)
        # Selections are saved with the scene and restored from it.
        parameters = widget.getParameterNode()
        self.assertEqual(parameters.vesselSegmentation.GetID(), prediction.GetID())
        self.assertEqual(parameters.vesselSegmentID, segment_id)
        parameters.refinedSegmentation = prediction
        parameters.refinedSegmentID = segment_id
        widget.setParameterNode(parameters)
        self.assertEqual(panel.refined_segment.currentNode().GetID(), prediction.GetID())
        self.assertEqual(panel.refined_segment.currentSegmentID(), segment_id)
        destination = panel.presegmented_segment
        self.assertEqual(destination.segment_combo.currentText, "Create segments from labels")
        destination.setCurrentNode(prediction)
        destination.setCurrentSegmentID(segment_id)
        self.assertEqual(parameters.presegmentedSegmentation.GetID(), prediction.GetID())
        self.assertEqual(parameters.presegmentedSegmentID, segment_id)
        self.assertEqual(
            panel._place_result(prediction, segment_id, result), added(prediction, segment_id)
        )
        self.assertEqual(panel.vessel_segment.currentSegmentID(), segment_id)
        self.assertEqual(prediction.GetSegmentation().GetNumberOfSegments(), 1)
        if sys.platform != "emscripten":
            labels = [
                widget.ui.presegmentationModelLabel,
                widget.ui.vesselSegmentationLabel,
                widget.ui.accessTokenLabel,
            ]
            self.assertEqual(len({label.minimumWidth for label in labels}), 1)
            self.assertGreater(labels[0].minimumWidth, 0)
            feedback = panel.setup_step.feedback
            feedback.finish("Server unreachable.")
            minimum_width = feedback.widget.minimumSizeHint.width()
            try:
                feedback.finish("Check the server URL. " * 20 + "https://server/" + "x" * 128)
                self.assertEqual(feedback.widget.minimumSizeHint.width(), minimum_width)
                self.assertGreater(
                    feedback.status.heightForWidth(240), feedback.status.heightForWidth(480)
                )
            finally:
                feedback.finish("")
        panel.timeout.value = 120
        self.assertEqual(parameters.timeoutSeconds, 120)
        if not panel.logic.centerlines_available():
            self.assertIn("SlicerVMTK", extraction.button.toolTip)

    def test_missing_vmtk_is_explicit(self) -> None:
        if not VesselRaySegmentationLogic.centerlines_available():
            with self.assertRaisesRegex(RuntimeError, "SlicerVMTK"):
                VesselRaySegmentationLogic(slicer.mrmlScene).extract_centerlines(None, "")
