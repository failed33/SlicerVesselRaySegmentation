"""Native centerline preparation and Markups geometry shared by inference clients."""

from __future__ import annotations

import importlib
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

PositionZYX = tuple[float, float, float]
PolylineZYX = tuple[PositionZYX, ...]
MARKUP_TYPES = ("vtkMRMLMarkupsCurveNode", "vtkMRMLMarkupsLineNode")


def subject_hierarchy_item(node: Any) -> int:
    """The node's subject hierarchy item, created below the scene when it has none.

    Desktop Slicer's subject hierarchy plugins give every data node an item; a host
    without them does not, and Markups groups are kept in the hierarchy.
    """
    import slicer

    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(node.GetScene())
    return hierarchy.GetItemByDataNode(node) or hierarchy.CreateItem(
        hierarchy.GetSceneItemID(), node
    )


def _has_populated_markup_descendants(item_id: int, hierarchy: Any) -> bool:
    import vtk

    descendants = vtk.vtkIdList()
    hierarchy.GetItemChildren(item_id, descendants, True)
    for index in range(descendants.GetNumberOfIds()):
        node = hierarchy.GetItemDataNode(descendants.GetId(index))
        if (
            node
            and any(node.IsA(kind) for kind in MARKUP_TYPES)
            and node.GetNumberOfControlPoints() > 0
        ):
            return True
    return False


def _markup_nodes(scene: Any, item_id: int) -> list[Any]:
    """Include nested curves, omitting empty Markups used only as parents."""
    import slicer
    import vtk

    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    children = vtk.vtkIdList()
    hierarchy.GetItemChildren(item_id, children, True)
    items = [item_id, *(children.GetId(i) for i in range(children.GetNumberOfIds()))]
    nodes = []
    for item in items:
        node = hierarchy.GetItemDataNode(item)
        if not node or not any(node.IsA(kind) for kind in MARKUP_TYPES):
            continue
        if node.GetNumberOfControlPoints() == 0 and _has_populated_markup_descendants(
            item, hierarchy
        ):
            continue
        nodes.append(node)
    return nodes


def _world_points(node: Any) -> np.ndarray:
    import slicer

    if node.GetNumberOfDefinedControlPoints() < 2:
        raise ValueError(f"'{node.GetName()}' needs at least two defined points")
    if node.GetNumberOfDefinedControlPoints() != node.GetNumberOfControlPoints():
        raise ValueError(f"Finish placing the points in '{node.GetName()}' before inference")
    if node.IsA("vtkMRMLMarkupsLineNode"):
        return slicer.util.arrayFromMarkupsControlPoints(node, world=True)
    return slicer.util.arrayFromMarkupsCurvePoints(node, world=True)


# FIXME: This leaks a lot of things, which is why this is really bad. The user should be able to choose what is happening. Thus either select the node that contains all centerlines we just created, or a specific centerline. Also this function leaks in slicer which is not ideal.
def centerline_group(scene: Any, item_id: int) -> int:
    """Resolve a branch to its outermost Markups parent, preserving group scope."""
    import slicer

    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    while item_id:
        parent = hierarchy.GetItemParent(item_id)
        node = hierarchy.GetItemDataNode(parent)
        if not node or not any(node.IsA(kind) for kind in MARKUP_TYPES):
            break
        item_id = parent
    return item_id


def collect_polylines(scene: Any, item_id: int, ijk_to_ras: np.ndarray) -> tuple[PolylineZYX, ...]:
    """Snapshot selected Markups into the captured CT grid without rounding.

    Select any branch, its root curve, or a Subject Hierarchy folder. Branch
    selections resolve to their Markups group and include all descendant branches. Empty Markups with populated descendants
    are organizational parents; empty leaves and unfinished curves are errors.
    Call on Slicer's UI thread; the returned tuples retain no references to MRML
    nodes or mutable VTK point arrays.
    """
    if not item_id:
        raise ValueError("Select a centerline curve, line, or folder")
    nodes = _markup_nodes(scene, centerline_group(scene, item_id))
    if not nodes:
        raise ValueError("The selection contains no Markups curves or lines")
    ras_to_ijk = np.linalg.inv(ijk_to_ras)
    polylines = []
    for node in nodes:
        points = _world_points(node)
        ijk = points @ ras_to_ijk[:3, :3].T + ras_to_ijk[:3, 3]
        polylines.append(tuple((float(k), float(j), float(i)) for i, j, k in ijk))
    return tuple(polylines)


def _branch_cells(network: Any) -> list[int]:
    """Cells that form a curve: VMTK network lines with at least two points."""
    return [
        cell_id
        for cell_id in range(network.GetNumberOfCells())
        if network.GetCell(cell_id).GetNumberOfPoints() >= 2
    ]


def add_network_curves(network: Any, parent_curve: Any) -> None:
    """Add ordered network geometry below an organizational parent curve.

    Each native VMTK branch becomes one Markups curve with the same world points.
    Radius measurements remain in the network; inference consumes only geometry.
    Call on Slicer's UI thread. The caller owns the parent and its existing children.
    Batch processing defers per-node scene events, which dominate the import time.
    """
    import slicer

    scene = parent_curve.GetScene()
    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    parent_item = subject_hierarchy_item(parent_curve)
    markups_logic = slicer.vtkSlicerMarkupsLogic()
    scene.StartState(slicer.vtkMRMLScene.BatchProcessState)
    try:
        for cell_id in _branch_cells(network):
            curve = scene.AddNewNodeByClass(
                "vtkMRMLMarkupsCurveNode",
                scene.GenerateUniqueName(f"{parent_curve.GetName()} ({cell_id})"),
            )
            curve.CreateDefaultDisplayNodes()
            curve.GetDisplayNode().SetSelectedColor(0.0, 0.8, 1.0)
            with slicer.util.NodeModify(curve):
                curve.SetNumberOfPointsPerInterpolatingSegment(1)
                curve.SetControlPointPositionsWorld(network.GetCell(cell_id).GetPoints())
                markups_logic.SetAllControlPointsVisibility(curve, False)
            hierarchy.SetItemParent(subject_hierarchy_item(curve), parent_item)
    finally:
        scene.EndState(slicer.vtkMRMLScene.BatchProcessState)


@dataclass(frozen=True)
class ComponentNetwork:
    """VMTK's outcome for one surface component: its branch count, or why it failed."""

    branches: int
    error: str | None


@dataclass(frozen=True)
class NetworkExtraction:
    """All components' branches in one network, in the segmentation's physical frame."""

    network: Any
    components: tuple[ComponentNetwork, ...]

    @property
    def curve_count(self) -> int:
        return sum(component.branches for component in self.components)

    @property
    def empty_components(self) -> int:
        return sum(not c.branches and c.error is None for c in self.components)

    @property
    def failed_components(self) -> int:
        return sum(component.error is not None for component in self.components)


_OFFSETS = np.array([offset for offset in itertools.product((-1, 0, 1), repeat=3) if any(offset)])
_FACES = _OFFSETS[np.abs(_OFFSETS).sum(axis=1) == 1]
_FORWARD = _OFFSETS[len(_OFFSETS) // 2 :]  # one offset of each +/- pair
_DIAGONALS = _FORWARD[np.abs(_FORWARD).sum(axis=1) >= 2]


def bridge_diagonal_contacts(mask: np.ndarray) -> np.ndarray:
    """Add minimal face paths so the 6-connected components equal the 26-connected ones.

    Flying edges only joins face-adjacent voxels, so vessels touching at an edge or corner
    would mesh as separate surfaces. Bridges form a spanning forest over the contact graph,
    edge contacts first: none closes a loop or joins a third 26-component, and a contact
    without such a bridge stays split. Dataset generation applies the same bridging.
    """
    from scipy import ndimage

    if not mask.any():
        return mask.copy()
    occupied = (np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
    box = tuple(slice(axis[0], axis[-1] + 1) for axis in occupied)
    crop = np.pad(mask[box], 1)
    labels, regions = np.zeros(crop.shape, np.int32), np.zeros(crop.shape, np.int32)
    ndimage.label(crop, ndimage.generate_binary_structure(3, 1), output=labels)
    ndimage.label(crop, ndimage.generate_binary_structure(3, 3), output=regions)
    strides = np.array(crop.strides) // crop.itemsize
    faces, neighbours = strides @ _FACES.T, strides @ _OFFSETS.T
    parent = np.arange(labels.max() + 1)

    def root(label: Any) -> int:
        label = int(label)
        while parent[label] != label:
            parent[label] = label = int(parent[parent[label]])
        return label

    for path, start, end in _contact_paths(crop, labels, strides):
        if crop.flat[path].any() or root(labels.flat[start]) == root(labels.flat[end]):
            continue
        touched = np.unique(labels.flat[(path[:, None] + faces).ravel()])
        roots = {root(label) for label in touched[touched > 0]}
        near = (path[:, None] + neighbours).ravel()
        if len(roots) < np.count_nonzero(touched) or np.any(
            regions.flat[near[crop.flat[near]]] != regions.flat[start]
        ):
            continue
        crop.flat[path] = True
        labels.flat[path], regions.flat[path] = labels.flat[start], regions.flat[start]
        parent[list(roots)] = root(labels.flat[end])
    bridged = mask.copy()
    bridged[box] = crop[1:-1, 1:-1, 1:-1]
    return bridged


def _contact_paths(
    crop: np.ndarray, labels: np.ndarray, strides: np.ndarray
) -> Iterator[tuple[np.ndarray, int, int]]:
    """Yield every empty face path across a diagonal contact between two 6-components.

    Order is deterministic: path length (edge before corner), axis-stepping order, offset,
    then flat voxel index.
    """
    voxels = np.flatnonzero(crop)
    candidates = []
    for index, offset in enumerate(_DIAGONALS):
        step = int(strides @ offset)
        starts = voxels[
            crop.flat[voxels + step] & (labels.flat[voxels + step] != labels.flat[voxels])
        ]
        for rank, axes in enumerate(itertools.permutations(np.flatnonzero(offset))):
            moves = np.cumsum([offset[axis] * strides[axis] for axis in axes[:-1]])
            candidates += [
                (len(moves), rank, index, start, start + moves, start + step) for start in starts
            ]
    for _, _, _, start, path, end in sorted(candidates, key=lambda item: item[:4]):
        yield path, int(start), int(end)


def _bridged_surface(segmentation: Any, segment_id: str) -> Any:
    """Closed surface of the bridged segment, converted with the segmentation's own parameters.

    Matches ``ExtractCenterlineLogic.polyDataFromNode`` except for the bridge voxels; the
    segmentation itself is left unchanged.
    """
    import slicer
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    binary = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
    closed = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
    labelmap = slicer.vtkOrientedImageData()
    segmentation.GetBinaryLabelmapRepresentation(segment_id, labelmap)
    scalars = np.asarray(vtk_to_numpy(labelmap.GetPointData().GetScalars()))
    voxels = scalars.reshape(labelmap.GetDimensions()[::-1]) > 0
    bridged = bridge_diagonal_contacts(voxels)
    labelmap.GetPointData().SetScalars(numpy_to_vtk(bridged.astype(np.uint8).ravel(), deep=True))
    segment = slicer.vtkSegment()
    segment.AddRepresentation(binary, labelmap)
    converter = slicer.vtkSegmentation()
    converter.SetSourceRepresentationName(binary)
    converter.CopyConversionParameters(segmentation.GetSegmentation())
    converter.AddSegment(segment, segment_id)
    converter.CreateRepresentation(closed)
    surface = vtk.vtkPolyData()
    surface.DeepCopy(segment.GetRepresentation(closed))
    return surface


def _surface_components(surface: Any) -> Iterator[Any]:
    import vtk

    regions = vtk.vtkPolyDataConnectivityFilter()
    regions.SetInputData(surface)
    regions.SetExtractionModeToAllRegions()
    regions.Update()
    for index in range(regions.GetNumberOfExtractedRegions()):
        component = vtk.vtkPolyDataConnectivityFilter()
        component.SetInputData(surface)
        component.SetExtractionModeToSpecifiedRegions()
        component.AddSpecifiedRegion(index)
        component.Update()
        yield component.GetOutput()


@cache
def network_extraction() -> Any:
    """VMTK's network extraction filter class, or None where VMTK is not installed.

    SlicerVMTK provides VMTK's Python modules at the top level, the ``vmtk`` wheel in its
    package.
    """
    for name in ("vtkvmtkMiscPython", "vmtk.vtkvmtkMiscPython"):
        try:
            return importlib.import_module(name).vtkvmtkPolyDataNetworkExtraction
        except ImportError:
            pass
    return None


def surface_network(surface: Any) -> Any:
    """VMTK's approximate network of one closed surface, computed as SlicerVMTK does.

    These are the calls of ``ExtractCenterlineLogic.preprocess`` without decimation or
    subdivision, followed by ``extractNetwork`` without end points, in
    ``ExtractCenterline/ExtractCenterline.py`` of SlicerExtension-VMTK 6623382: clean,
    triangulate and orient the surface, clean and triangulate it again, open it at the
    point closest to its lower bounds corner and extract the network.
    """
    import vtk

    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(surface)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(cleaner.GetOutputPort())
    triangles.PassLinesOff()
    triangles.PassVertsOff()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(triangles.GetOutputPort())
    normals.AutoOrientNormalsOn()
    normals.ConsistencyOn()
    normals.SplittingOff()
    again = vtk.vtkCleanPolyData()
    again.SetInputConnection(normals.GetOutputPort())
    triangulated = vtk.vtkTriangleFilter()
    triangulated.SetInputConnection(again.GetOutputPort())
    triangulated.Update()
    prepared = triangulated.GetOutput()
    bounds = prepared.GetBounds()
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(prepared)
    locator.BuildLocator()
    hole = locator.FindClosestPoint(bounds[0], bounds[2], bounds[4])
    if hole < 0:
        raise ValueError("The surface is empty")
    prepared.BuildLinks()
    cells = vtk.vtkIdList()
    prepared.GetPointCells(hole, cells)
    if cells.GetNumberOfIds():
        prepared.DeleteCell(cells.GetId(0))
        prepared.RemoveDeletedCells()
    extraction = network_extraction()()
    extraction.SetInputData(prepared)
    extraction.SetAdvancementRatio(1.05)
    extraction.SetRadiusArrayName("Radius")
    extraction.SetTopologyArrayName("Topology")
    extraction.SetMarksArrayName("Marks")
    extraction.Update()
    return extraction.GetOutput()


def _extract_component(surface: Any) -> tuple[Any, ComponentNetwork]:
    import vtk

    try:
        branches = surface_network(surface)
    except ValueError as error:
        return vtk.vtkPolyData(), ComponentNetwork(0, str(error))
    return branches, ComponentNetwork(len(_branch_cells(branches)), None)


def extract_networks(segmentation: Any, segment_id: str) -> NetworkExtraction:
    """Extract every branch in every selected surface component with native VMTK.

    These are approximate networks, not Voronoi-refined centerlines. Empty and
    failed surface components are reported rather than replaced with traced paths.
    Diagonal-only voxel contacts are bridged first, so surface components match the
    segment's 26-connected components.
    Input is a prepared segmentation with its parent transform hardened.
    """
    import vtk

    append = vtk.vtkAppendPolyData()
    components = []
    for surface in _surface_components(_bridged_surface(segmentation, segment_id)):
        branches, component = _extract_component(surface)
        components.append(component)
        if component.branches:
            append.AddInputData(branches)
    append.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(append.GetOutput())
    return NetworkExtraction(output, tuple(components))
