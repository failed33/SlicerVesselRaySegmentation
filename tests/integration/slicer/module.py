"""Run the installed module's identical tests in desktop Slicer and SlicerWeb."""

from __future__ import annotations

import asyncio
import io
import re
import sys
import time
import unittest
from pathlib import Path

import slicer


def test_installed_module(package_root: str) -> dict[str, object]:
    import VesselRaySegmentation as module

    loaded = Path(module.__file__).resolve()
    if not loaded.is_relative_to(Path(package_root).resolve()):
        raise AssertionError(f"Module loaded outside the installed package: {loaded}")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(module.VesselRaySegmentationTest)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print(log.getvalue(), flush=True)
    if result.testsRun != 7 or not result.wasSuccessful():
        raise AssertionError(log.getvalue())
    return {
        "status": "passed",
        "tests_run": result.testsRun,
        "module_path": str(loaded),
        "slicer_version": str(slicer.app.applicationVersion),
        "automatic_centerlines": test_automatic_centerlines(slicer.mrmlScene),
    }


def test_automatic_centerlines(scene) -> dict:
    """Require tube and branch coverage where VMTK is installed.

    Where SlicerVMTK's ExtractCenterline logic is installed too, every surface's network
    must equal the one that logic computes.
    """
    import numpy as np
    from VesselRaySegmentationLib import VesselRaySegmentationLogic
    from VesselRaySegmentationLib.monai.contracts import ConnectionSettings
    from VesselRaySegmentationLib.monai.images import InferenceRequest, InferenceResult
    from VesselRaySegmentationLib.vessels.centerlines import _markup_nodes, collect_polylines

    logic = VesselRaySegmentationLogic(scene)
    if not logic.centerlines_available():
        return {
            "status": "unavailable",
            "dependency": "VMTK (SlicerVMTK)",
            "alternative": "native editable Markups curves",
        }
    z, y, x = np.indices((48, 48, 48))
    tube = ((x - 24) ** 2 + (y - 24) ** 2 <= 9) & (z >= 8) & (z <= 40)
    branch = ((z - 24) ** 2 + (y - 24) ** 2 <= 4) & (x >= 24) & (x <= 40)
    mask = (tube | branch).astype(np.uint8)
    volume = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Tube fixture")
    slicer.util.updateVolumeFromArray(volume, mask)
    snapshot = logic.capture(volume)
    request = InferenceRequest(snapshot, ConnectionSettings(), "fixture", {}, "image")
    segmentation = logic.import_result(InferenceResult(mask, request, {}))
    segment_id = segmentation.GetSegmentation().GetNthSegmentID(0)
    curve, extraction = logic.extract_centerlines(segmentation, segment_id)
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    lines = collect_polylines(scene, hierarchy.GetItemByDataNode(curve), np.eye(4))
    for branch_curve in _markup_nodes(scene, hierarchy.GetItemByDataNode(curve)):
        branch_lines = collect_polylines(
            scene, hierarchy.GetItemByDataNode(branch_curve), np.eye(4)
        )
        if branch_lines != lines:
            raise AssertionError("Selecting a branch must submit the complete centerline group")
    coverage = float(np.ptp(np.concatenate([np.asarray(line)[:, 0] for line in lines])))
    if coverage < 25 or extraction.curve_count < 2 or extraction.failed_components:
        raise AssertionError(
            f"VMTK did not cover the tube and its branch: {coverage} mm, {extraction.components}"
        )
    parity = _slicervmtk_parity(segmentation, segment_id)
    hierarchy.RemoveItem(hierarchy.GetItemByDataNode(curve))
    scene.RemoveNode(segmentation)
    return {
        "status": "passed",
        "coverage_mm": coverage,
        "curve_count": extraction.curve_count,
        "method": "VMTK approximate network",
        "slicervmtk_parity": parity,
    }


def _slicervmtk_parity(segmentation, segment_id: str) -> str:
    """Compare each surface's network with SlicerVMTK's ExtractCenterlineLogic, if installed."""
    try:
        from ExtractCenterline import ExtractCenterlineLogic
    except ImportError:
        return "not checked: SlicerVMTK's ExtractCenterline is not installed"
    import numpy as np
    from VesselRaySegmentationLib.vessels import centerlines
    from vtk.util.numpy_support import vtk_to_numpy

    def arrays(network):
        lines = network.GetLines()
        return (
            vtk_to_numpy(network.GetPoints().GetData()),
            vtk_to_numpy(lines.GetOffsetsArray()),
            vtk_to_numpy(lines.GetConnectivityArray()),
            vtk_to_numpy(network.GetPointData().GetArray("Radius")),
        )

    reference = ExtractCenterlineLogic()
    surfaces = list(
        centerlines._surface_components(centerlines._bridged_surface(segmentation, segment_id))
    )
    for surface in surfaces:
        prepared = reference.preprocess(surface, surface.GetNumberOfPoints(), 4.0, False)
        expected = arrays(reference.extractNetwork(prepared, None))
        actual = arrays(centerlines.surface_network(surface))
        if not all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)):
            raise AssertionError("The network differs from SlicerVMTK's ExtractCenterlineLogic")
    return f"identical to SlicerVMTK's ExtractCenterlineLogic on {len(surfaces)} surfaces"


def _panel():
    module = slicer.app.moduleManager().module("VesselRaySegmentation")
    representation = module.widgetRepresentation()
    widget = representation.self() if hasattr(representation, "self") else representation
    return widget.workflow


async def _pump_until(panel, ready, failure: str) -> None:
    deadline = asyncio.get_running_loop().time() + 45
    while not ready():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(failure + ": " + str(panel.feedback.status.text))
        if sys.platform != "emscripten":
            slicer.app.processEvents()
        await asyncio.sleep(0.01)


async def _settled(panel) -> None:
    await _pump_until(panel, lambda: not panel.pending, "Hosted workflow stalled")


def _assert_idle(panel, outcome: str) -> None:
    """Request-only feedback disappears, its timers stop and every workflow control unlocks."""
    feedback = panel.feedback
    status = str(feedback.status.text)
    assert outcome in status, status
    assert feedback.progress.isHidden() and feedback.detail.isHidden(), status
    assert not feedback.discard_button.enabled, status
    assert all(control.enabled for control in panel.controls), status
    assert panel.refresh_button.text == "Refresh models", status
    assert panel.arg_button.text == "Run presegmentation", status
    assert panel.model_o_button.text == "Run refinement", status


async def _assert_waiting(panel) -> None:
    """A pending native request keeps feedback visible and workflow controls locked."""
    feedback = panel.feedback
    await _pump_until(
        panel,
        lambda: "Processing: 1 / 2" in str(feedback.status.text),
        "Held request showed no patch progress",
    )
    status = str(feedback.status.text)
    assert not feedback.progress.isHidden() and feedback.progress.maximum == 2, status
    assert feedback.progress.value == 1 and feedback.discard_button.text == "Cancel", status
    assert feedback.discard_button.enabled and not panel.model_o_button.enabled, status
    assert panel.model_o_button.text == "Running refinement...", status


def _workflow_scene(panel):
    import numpy as np
    import vtk

    slicer.mrmlScene.Clear(0)
    array = np.full((8, 9, 10), -1000, dtype=np.int16)
    array[1:4, 1:4, 1:4] = 400
    array[6, 7, 8] = 400
    volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Workflow CT")
    slicer.util.updateVolumeFromArray(volume, array)
    matrix = vtk.vtkMatrix4x4()
    matrix.SetElement(0, 0, 0.5)
    matrix.SetElement(2, 2, 2.0)
    matrix.SetElement(0, 3, 10.0)
    matrix.SetElement(1, 3, -20.0)
    volume.SetIJKToRASMatrix(matrix)
    panel.volume.setCurrentNode(volume)
    return volume


def _segment_mask(node, volume):
    return slicer.util.arrayFromSegmentBinaryLabelmap(
        node, node.GetSegmentation().GetNthSegmentID(0), volume
    )


def _workflow_cleanup(panel, volume):
    import numpy as np

    raw = panel.arg_segment.currentNode()
    if raw is None:
        raise AssertionError("ARG result missing: " + str(panel.feedback.status.text))
    expected = np.array(_segment_mask(raw, volume), copy=True)
    assert int(expected.sum()) == 28
    panel.prepare_cleanup()
    cleaned = panel.cleaned_segment.currentNode()
    assert cleaned is not None and cleaned is not raw
    mask = np.array(_segment_mask(cleaned, volume), copy=True)
    assert int(mask.sum()) == 28
    mask[1, 1, 1] = 0  # Simulate a manual edit through Slicer's native segment API.
    segment_id = cleaned.GetSegmentation().GetNthSegmentID(0)
    slicer.util.updateSegmentBinaryLabelmapFromArray(mask, cleaned, segment_id, volume)
    np.testing.assert_array_equal(_segment_mask(raw, volume), expected)
    assert int(_segment_mask(cleaned, volume).sum()) == 27
    # The endpoint lists the models' labels as {"background": 0, "vessel": 1}.
    for node in (raw, cleaned):
        assert node.GetSegmentation().GetNthSegment(0).GetName() == "vessel", node.GetName()
    # Cleanup opened Segment Editor where the host shows modules; the user returns.
    if sys.platform == "emscripten" or slicer.util.mainWindow() is not None:
        slicer.util.selectModule("VesselRaySegmentation")
    return raw, cleaned


def _workflow_curve(panel):
    import vtk

    curve = panel.logic.create_centerline()
    panel.centerline.setCurrentNode(curve)
    curve.AddControlPoint(vtk.vtkVector3d(11.0, -18.0, 2.0))
    curve.AddControlPoint(vtk.vtkVector3d(11.0, -18.0, 6.0))
    return curve


async def test_hosted_workflow(
    endpoint: str, token: str, wait_for_request, release_request
) -> dict:
    """Exercise real native Label HTTP and the installed production widget on either host."""
    import qt
    import vtk

    panel = _panel()
    settings = qt.QSettings()
    previous = settings.value("VesselRaySegmentation/endpoint", None)
    try:
        volume = _workflow_scene(panel)
        panel.endpoint.text = endpoint
        panel.token.text = token
        panel.refresh()
        await _settled(panel)
        _assert_idle(panel, "Connected")
        assert [model.name for model in panel.arg_models] == ["arg-fixture"]
        assert [model.name for model in panel.model_o_models] == ["model_p", "model-o-fixture"]
        assert panel.model_o_model.currentIndex == 0
        panel.run_arg()
        # The click is acknowledged before the deferred scene capture runs.
        assert panel.pending and not panel.feedback.progress.isHidden()
        assert panel.arg_button.text == "Running presegmentation..."
        assert not panel.arg_button.enabled and panel.feedback.discard_button.enabled
        await _settled(panel)
        _assert_idle(panel, "Finished in")
        status = str(panel.feedback.status.text)
        assert re.fullmatch(r"Finished in \d+:\d\d:\d\d\. Created .+\.", status), status
        raw, cleaned = _workflow_cleanup(panel, volume)
        curve = _workflow_curve(panel)
        panel.run_model_o()
        await _settled(panel)
        _assert_idle(panel, "Finished in")
        first = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")[-1]
        assert first not in (raw, cleaned), str(panel.feedback.status.text)
        assert int(_segment_mask(first, volume).sum()) == 3
        assert first.GetSegmentation().GetNthSegment(0).GetName() == "vessel"
        curve.SetNthControlPointPositionWorld(1, vtk.vtkVector3d(11.0, -18.0, 4.0))
        panel.run_model_o()
        await _settled(panel)
        second = slicer.util.getNodesByClass("vtkMRMLSegmentationNode")[-1]
        assert second is not first, str(panel.feedback.status.text)
        assert second.GetName() != first.GetName(), "Each refinement needs a name of its own"
        assert int(_segment_mask(second, volume).sum()) == 2
        _assert_idle(panel, "Finished in")
        before_cancel = slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode")
        panel.run_model_o()
        await _assert_waiting(panel)
        await wait_for_request(4)
        panel.feedback.discard_button.click()
        assert panel.pending and not panel.feedback.discard_button.enabled
        await _settled(panel)
        _assert_idle(panel, "Inference cancelled")
        assert slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode") == before_cancel
        panel.run_model_o()
        # Pump Qt so the deferred submission is sent, then check the held request's feedback.
        await _assert_waiting(panel)
        # The harness observes the real server's start receipt, rather than guessing a delay.
        await wait_for_request(5)
        closed_at = time.time()
        slicer.mrmlScene.Clear(0)
        feedback = panel.feedback
        assert panel.pending and not feedback.progress.isHidden(), str(feedback.status.text)
        assert "Scene closed" in str(feedback.status.text) and not feedback.discard_button.enabled
        await release_request(5)
        await _settled(panel)
        # An idle step shows its missing input before its last result: the cleared scene
        # holds no centerlines, and the discarded result is kept as the step's result.
        _assert_idle(panel, "Select the centerlines.")
        assert "Result discarded" in panel.feedback.result, panel.feedback.result
        assert slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode") == 0
        assert panel.logic.snapshot is None
        return {
            "status": "passed",
            "arg_voxels": 28,
            "cleaned_voxels": 26,
            "refinement_voxels": [3, 2],
            "request_feedback": "passed",
            "scene_close_discards_result": True,
            "patch_progress": "passed",
            "explicit_cancellation": "passed",
            "centerline_mode": "native editable Markups",
            "trained_model": False,
            "scene_closed_at": closed_at,
        }
    finally:
        panel.logic.cleanup()
        panel.tasks.release_session()
        panel.token.text = ""
        if previous is None:
            settings.remove("VesselRaySegmentation/endpoint")
        else:
            settings.setValue("VesselRaySegmentation/endpoint", previous)
