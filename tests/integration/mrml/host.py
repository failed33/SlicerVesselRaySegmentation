"""Accept the workflow library on the slicer-core wheel, without Qt or Slicer's modules.

The host supplies an MRML scene with the Segmentations logic and an asyncio loop. Presegmentation,
cleanup copy, islands, VMTK centerlines and refinement run in that scene, and the HTTPX
transport reaches the real MONAI Label test endpoint through the library's controller. The host
shows each step's missing input, progress and result with the library's texts.
``VRS_TEST_ENDPOINT_PYTHON`` names the interpreter with the endpoint's dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import slicer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer"))
from endpoint import start_endpoint  # noqa: E402
from VesselRaySegmentationLib.logic import (  # noqa: E402
    VesselRaySegmentationLogic,
    centerlines_extracted,
    created,
    inference_finished,
    missing_centerline_extraction,
    missing_presegmentation,
    missing_refinement,
    models_found,
)
from VesselRaySegmentationLib.monai.contracts import ConnectionSettings  # noqa: E402
from VesselRaySegmentationLib.tasks import TaskController  # noqa: E402
from VesselRaySegmentationLib.vessels.centerlines import collect_polylines  # noqa: E402
from VesselRaySegmentationLib.vessels.islands import find_islands  # noqa: E402

Segmentations = slicer.vtkSlicerSegmentationsModuleLogic
_ABSENT = ("qt", "ctk", "SimpleITK", "slicer.ScriptedLoadableModule", "ExtractCenterline")


def run_on_loop(operation, on_finished, on_tick) -> None:
    """The host's scheduler: a worker thread, with completion and ticks on the loop."""
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(None, operation)

    async def tick() -> None:
        while not future.done():
            on_tick()
            await asyncio.sleep(0.05)

    ticking = loop.create_task(tick())
    future.add_done_callback(lambda done: (ticking.cancel(), on_finished(done)))


def segment_array(segmentation, segment_id: str, volume) -> np.ndarray:
    """The segment on the CT's grid; ``slicer.util``'s helpers need ``slicer.mrmlScene``."""
    scene = volume.GetScene()
    labelmap = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
    Segmentations.ExportSegmentsToLabelmapNode(
        segmentation,
        [segment_id],
        labelmap,
        volume,
        slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY,
    )
    array = np.asarray(slicer.util.arrayFromVolume(labelmap)) > 0
    scene.RemoveNode(labelmap)
    return array


def replace_segment(segmentation, segment_id: str, array: np.ndarray, volume) -> None:
    """Edit the segment as a Segment Editor effect would, on the CT's grid."""
    scene = volume.GetScene()
    labelmap = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
    labelmap.CopyOrientation(volume)
    slicer.util.updateVolumeFromArray(labelmap, array.astype(np.uint8))
    image = Segmentations.CreateOrientedImageDataFromVolumeNode(labelmap)
    Segmentations.SetBinaryLabelmapToSegment(
        image, segmentation, segment_id, Segmentations.MODE_REPLACE
    )
    scene.RemoveNode(labelmap)


def segment_names(segmentation) -> list[str]:
    segments = segmentation.GetSegmentation()
    return [segments.GetNthSegment(i).GetName() for i in range(segments.GetNumberOfSegments())]


def tube_ct(scene):
    """A CT of one vessel with a side branch and a separate speck, at 0.8 mm spacing."""
    z, y, x = np.indices((40, 40, 40))
    vessel = ((x - 20) ** 2 + (y - 20) ** 2 <= 9) & (z >= 6) & (z <= 34)
    vessel |= ((z - 20) ** 2 + (y - 20) ** 2 <= 4) & (x >= 20) & (x <= 34)
    vessel[3, 3, 3] = True
    array = np.where(vessel, 400, -1000).astype(np.int16)
    volume = scene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Tube CT")
    slicer.util.updateVolumeFromArray(volume, array)
    volume.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(np.diag([0.8, 0.8, 0.8, 1.0])))
    return volume, vessel


def repeated_names(scene) -> list[str]:
    """Names that more than one segmentation or curve in the scene carries."""
    names = [
        nodes.GetItemAsObject(i).GetName()
        for kind in ("vtkMRMLSegmentationNode", "vtkMRMLMarkupsCurveNode")
        for nodes in [scene.GetNodesByClass(kind)]
        for i in range(nodes.GetNumberOfItems())
    ]
    return sorted({name for name in names if names.count(name) > 1})


async def run_workflow(connection: ConnectionSettings) -> dict[str, object]:
    loop = asyncio.get_running_loop()
    gaps: list[float] = []

    async def heartbeat() -> None:
        last = loop.time()
        while True:
            await asyncio.sleep(0.02)
            now = loop.time()
            gaps.append(now - last)
            last = now

    request_gaps: list[float] = []
    progress: list[str] = []
    messages: list[str] = []

    def show(update) -> None:
        if not progress or progress[-1] != update.text():
            progress.append(update.text())

    async def settle(start):
        """Await a controller request; MRML and VMTK steps run on the loop between them."""
        settled = loop.create_future()
        first = len(gaps)
        start(settled.set_result, settled.set_exception)
        try:
            return await settled
        finally:
            request_gaps.extend(gaps[first:])

    async def infer(request):
        """Run a request and import its result, as the panel does."""
        started = loop.time()
        result = await settle(lambda done, failed: tasks.infer(request, done, failed, show))
        segmentation = logic.import_result(result)
        messages.append(
            inference_finished(str(timedelta(seconds=round(loop.time() - started))), segmentation)
        )
        return segmentation

    beat = loop.create_task(heartbeat())
    scene = slicer.vtkMRMLScene()
    # As in every Slicer host, the Segmentations logic registers the representation
    # converters that segment copies and surfaces use.
    segmentations = Segmentations()
    segmentations.SetMRMLScene(scene)
    volume, vessel = tube_ct(scene)
    logic = VesselRaySegmentationLogic(scene)
    tasks = TaskController(run_on_loop)
    if not missing_presegmentation([], volume):
        raise AssertionError("Presegmentation must wait for the server's models")
    models = await settle(lambda done, failed: tasks.discover(connection, done, failed))
    arg_models, model_o_models = logic.select_models(models)
    messages.append(models_found(arg_models, model_o_models))
    if missing := missing_presegmentation(arg_models, volume):
        raise AssertionError(f"Presegmentation still needs: {missing}")
    arg = logic.request(volume, models["arg-fixture"], connection, None)
    presegmentation = await infer(arg)
    segment_id = presegmentation.GetSegmentation().GetNthSegmentID(0)
    imported = segment_array(presegmentation, segment_id, volume)
    if not np.array_equal(imported, vessel):
        raise AssertionError("The imported presegmentation differs from the CT's vessel")
    names = {"presegmentation": segment_names(presegmentation)}

    try:
        logic.prepare_cleanup(presegmentation, "no-such-segment")
    except ValueError:
        pass
    else:
        raise AssertionError("A copy of a missing segment must fail")
    if not presegmentation.GetDisplayNode().GetVisibility():
        raise AssertionError("A failed cleanup copy hid its source")
    cleaned = logic.prepare_cleanup(presegmentation, segment_id)
    messages.append(created(cleaned))
    # The copy is shown in place of its source, which the user can show again.
    if presegmentation.GetDisplayNode().GetVisibility():
        raise AssertionError("The cleanup copy's source is still shown under the copy")
    if not cleaned.GetDisplayNode().GetVisibility():
        raise AssertionError("The cleanup copy is hidden")
    names["cleaned"] = segment_names(cleaned)
    cleaned_id = cleaned.GetSegmentation().GetNthSegmentID(0)
    islands = find_islands(imported)
    starts, heights = islands.histogram(48)
    if sorted(islands.sizes[1:].tolist()) != [1, int(vessel.sum()) - 1]:
        raise AssertionError(f"Unexpected islands: {islands.sizes[1:]}")
    mask = islands.keep(islands.scale.size(0.5))
    box = np.zeros_like(vessel)
    box[islands.box] = mask
    replace_segment(cleaned, cleaned_id, box, volume)
    if not np.array_equal(segment_array(cleaned, cleaned_id, volume), box):
        raise AssertionError("The cleanup edit did not reach the cleaned segmentation")

    if missing := missing_centerline_extraction(cleaned, cleaned_id):
        raise AssertionError(f"Centerline extraction still needs: {missing}")
    curve, extraction = logic.extract_centerlines(cleaned, cleaned_id)
    messages.append(centerlines_extracted(extraction))
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    lines = collect_polylines(scene, hierarchy.GetItemByDataNode(curve), np.eye(4))
    if extraction.curve_count < 2 or extraction.failed_components:
        raise AssertionError(f"VMTK did not cover the vessel and its branch: {extraction}")

    if missing := missing_refinement(model_o_models, curve, volume):
        raise AssertionError(f"Refinement still needs: {missing}")
    model_o = logic.request(volume, models["model-o-fixture"], connection, curve)
    if model_o.snapshot is not arg.snapshot:
        raise AssertionError("An unchanged CT must reuse its snapshot and image session")
    refined = await infer(model_o)
    refined_id = refined.GetSegmentation().GetNthSegmentID(0)
    names["refined"] = segment_names(refined)
    # The endpoint lists the models' labels as {"background": 0, "vessel": 1}.
    if set(map(tuple, names.values())) != {("vessel",)}:
        raise AssertionError(f"The segments do not carry the models' label names: {names}")
    refined_voxels = int(segment_array(refined, refined_id, volume).sum())
    if refined_voxels == 0:
        raise AssertionError("The refinement result is empty")
    if not any(text.startswith("Processing: ") for text in progress):
        raise AssertionError(
            f"The refinement's measured progress did not reach the host: {progress}"
        )
    # Every run makes new nodes, each with a name of its own in the scene.
    second = await infer(arg)
    if second is presegmentation:
        raise AssertionError("A second presegmentation must make a new node")
    logic.prepare_cleanup(presegmentation, segment_id)
    logic.extract_centerlines(cleaned, cleaned_id)
    logic.create_centerline()
    logic.create_centerline()
    if repeated := repeated_names(scene):
        raise AssertionError(f"Nodes the workflow created share names: {repeated}")
    tasks.dispose()
    await asyncio.sleep(0.5)  # the session's deletion runs through run_on_loop
    beat.cancel()
    return {
        "presegmentation_voxels": int(imported.sum()),
        "island_sizes": sorted(islands.sizes[1:].tolist()),
        "histogram_bins": len(starts),
        "histogram_peak": float(heights.max()),
        "cleaned_voxels": int(box.sum()),
        "centerline_curves": extraction.curve_count,
        "centerline_polylines": len(lines),
        "second_presegmentation": second.GetName(),
        "refined_voxels": refined_voxels,
        "segment_names": names,
        "loop_max_gap_during_requests_ms": round(max(request_gaps) * 1000),
        "progress": progress,
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    present = [name for name in _ABSENT if importlib.util.find_spec(name)]
    if present:
        raise AssertionError(f"The host must not provide {present}")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with start_endpoint(arguments.output.parent / "endpoint") as endpoint:
        connection = ConnectionSettings(endpoint.endpoint, 60.0, endpoint.token)
        report = asyncio.run(run_workflow(connection))
        requests = [
            (event["method"], event["path"].split("/")[1])
            for event in endpoint.events()
            if event["kind"] == "http"
        ]
    report["requests"] = requests
    if requests.count(("PUT", "session")) != 1 or ("DELETE", "session") not in requests:
        raise AssertionError(f"The CT must be uploaded once and its session deleted: {requests}")
    loaded = sorted({"qt", "ctk", "SimpleITK"} & sys.modules.keys())
    if loaded or any(hasattr(slicer, name) for name in ("app", "mrmlScene", "modules")):
        raise AssertionError(f"The workflow reached for a desktop host: {loaded}")
    report["packages"] = {
        name: importlib.metadata.version(name)
        for name in ("slicer-core", "vtk", "vmtk", "vessel-ray-segmentation")
    }
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
