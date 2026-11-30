"""VMTK centerline networks of a vessel segmentation."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from .bridging import bridge_diagonal_contacts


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


def branch_cells(network: Any) -> list[int]:
    """Cells that form a curve: VMTK network lines with at least two points."""
    return [
        cell_id
        for cell_id in range(network.GetNumberOfCells())
        if network.GetCell(cell_id).GetNumberOfPoints() >= 2
    ]


def bridged_surface(segmentation: Any, segment_id: str) -> Any:
    """Closed surface of the bridged segment, converted with the segmentation's own parameters.

    Without a segment ID, all segments are merged into one vessel first.
    Matches ``ExtractCenterlineLogic.polyDataFromNode`` except for the bridge voxels; the
    segmentation itself is left unchanged.
    """
    import slicer
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    binary = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
    closed = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
    labelmap = slicer.vtkOrientedImageData()
    if segment_id:
        segmentation.GetBinaryLabelmapRepresentation(segment_id, labelmap)
    else:
        segmentation.GenerateMergedLabelmapForAllSegments(labelmap)
    if labelmap.GetPointData().GetScalars() is None:
        return vtk.vtkPolyData()  # no segment holds voxels
    scalars = np.asarray(vtk_to_numpy(labelmap.GetPointData().GetScalars()))
    voxels = scalars.reshape(labelmap.GetDimensions()[::-1]) > 0
    bridged = bridge_diagonal_contacts(voxels)
    labelmap.GetPointData().SetScalars(numpy_to_vtk(bridged.astype(np.uint8).ravel(), deep=True))
    segment = slicer.vtkSegment()
    segment.AddRepresentation(binary, labelmap)
    converter = slicer.vtkSegmentation()
    converter.SetSourceRepresentationName(binary)
    converter.CopyConversionParameters(segmentation.GetSegmentation())
    converter.AddSegment(segment, "vessel")
    converter.CreateRepresentation(closed)
    surface = vtk.vtkPolyData()
    surface.DeepCopy(segment.GetRepresentation(closed))
    return surface


def surface_components(surface: Any) -> Iterator[Any]:
    """Each connected part of the surface as a surface of its own."""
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


def vmtk_available() -> bool:
    return network_extraction() is not None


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
    return branches, ComponentNetwork(len(branch_cells(branches)), None)


def extract_networks(segmentation: Any, segment_id: str = "") -> NetworkExtraction:
    """Extract every branch in every surface component of the segment with native VMTK.

    Without a segment ID, all segments are traced as one vessel.

    These are approximate networks, not Voronoi-refined centerlines. Empty and
    failed surface components are reported rather than replaced with traced paths.
    Diagonal-only voxel contacts are bridged first, so surface components match the
    segment's 26-connected components.
    Input is a prepared segmentation with its parent transform hardened.
    """
    import vtk

    append = vtk.vtkAppendPolyData()
    components = []
    for surface in surface_components(bridged_surface(segmentation, segment_id)):
        branches, component = _extract_component(surface)
        components.append(component)
        if component.branches:
            append.AddInputData(branches)
    append.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(append.GetOutput())
    return NetworkExtraction(output, tuple(components))
