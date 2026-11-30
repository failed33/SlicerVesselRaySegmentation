"""Markups curves as the workflow reads and writes them: polylines in, network branches out."""

from __future__ import annotations

from typing import Any

import numpy as np

from .centerlines import branch_cells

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


def _is_markup(node: Any) -> bool:
    return bool(node) and any(node.IsA(kind) for kind in MARKUP_TYPES)


def _descendants(hierarchy: Any, item_id: int) -> list[int]:
    import vtk

    children = vtk.vtkIdList()
    hierarchy.GetItemChildren(item_id, children, True)
    return [children.GetId(index) for index in range(children.GetNumberOfIds())]


def _has_populated_markup_descendants(hierarchy: Any, item_id: int) -> bool:
    nodes = (hierarchy.GetItemDataNode(item) for item in _descendants(hierarchy, item_id))
    return any(_is_markup(node) and node.GetNumberOfControlPoints() > 0 for node in nodes)


def markup_nodes(scene: Any, item_id: int) -> list[Any]:
    """The item's curves and lines and those below it, without empty parents of others."""
    import slicer

    hierarchy = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(scene)
    nodes = []
    for item in (item_id, *_descendants(hierarchy, item_id)):
        node = hierarchy.GetItemDataNode(item)
        if not _is_markup(node):
            continue
        organizational = node.GetNumberOfControlPoints() == 0
        if organizational and _has_populated_markup_descendants(hierarchy, item):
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


def collect_polylines(scene: Any, item_id: int, ijk_to_ras: np.ndarray) -> tuple[PolylineZYX, ...]:
    """Snapshot the selected Markups into the captured CT grid without rounding.

    The selection is a curve or line, or a Subject Hierarchy folder; the Markups below it
    are included, so the parent curve of generated centerlines submits all of them and one
    branch submits that branch alone. Empty Markups with populated descendants are
    organizational parents; empty leaves and unfinished curves are errors.
    Call on Slicer's UI thread; the returned tuples retain no references to MRML
    nodes or mutable VTK point arrays.
    """
    if not item_id:
        raise ValueError("Select a centerline curve, line, or folder")
    nodes = markup_nodes(scene, item_id)
    if not nodes:
        raise ValueError("The selection contains no Markups curves or lines")
    ras_to_ijk = np.linalg.inv(ijk_to_ras)
    polylines = []
    for node in nodes:
        points = _world_points(node)
        ijk = points @ ras_to_ijk[:3, :3].T + ras_to_ijk[:3, 3]
        polylines.append(tuple((float(k), float(j), float(i)) for i, j, k in ijk))
    return tuple(polylines)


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
        for cell_id in branch_cells(network):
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
