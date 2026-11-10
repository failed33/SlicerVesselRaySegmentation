"""Segment Editor effect that previews and removes small vessel islands."""

import os

import ctk
import numpy as np
import qt
import slicer
import vtk
from SegmentEditorEffects import AbstractScriptedSegmentEditorEffect
from VesselRaySegmentationLib.scene import ISLANDS_EFFECT
from VesselRaySegmentationLib.vessels.islands import find_islands
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

SLIDER_STEPS = 1000
HISTOGRAM_BINS = 48


class SegmentEditorEffect(AbstractScriptedSegmentEditorEffect):
    """Islands' "Remove small islands" with Threshold's histogram, preview and Apply.

    The histogram spans log10(island voxels); bar heights are log10(1 + voxels in the bin),
    so a single-voxel speck stays visible next to the main vessel tree. The preview is
    written into the segment itself and restored unless applied.
    """

    def __init__(self, scriptedEffect):
        scriptedEffect.name = ISLANDS_EFFECT
        AbstractScriptedSegmentEditorEffect.__init__(self, scriptedEffect)
        self.islands = None
        self.imageToWorld = vtk.vtkMatrix4x4()
        self.extentOrigin = (0, 0, 0)
        self.source = None  # (segmentation node ID, segment ID, labelmap MTime) of self.islands
        self.previewed = False
        self.logMaximum = 1.0

    def clone(self):
        import qSlicerSegmentationsEditorEffectsPythonQt as effects

        clonedEffect = effects.qSlicerSegmentEditorScriptedEffect(None)
        clonedEffect.setPythonSource(__file__.replace("\\", "/"))
        return clonedEffect

    def icon(self):
        return qt.QIcon(os.path.join(os.path.dirname(__file__), "SegmentEditorEffect.png"))

    def helpText(self):
        return "Remove islands smaller than the minimum size."

    def setupOptionsFrame(self):
        self.histogramView = ctk.ctkTransferFunctionView()
        self.histogramFunction = vtk.vtkPiecewiseFunction()
        self.cutoffFunction = vtk.vtkPiecewiseFunction()
        self.histogramItems = [
            self._addBars(self.histogramFunction, 1.0, None, 1),
            self._addBars(self.cutoffFunction, 0.03, qt.QColor(200, 0, 0), 0),
        ]
        self.scriptedEffect.addOptionsWidget(self.histogramView)

        self.minimumSizeSlider = qt.QSlider(qt.Qt.Horizontal)
        self.minimumSizeSlider.setRange(0, SLIDER_STEPS)
        self.scriptedEffect.addOptionsWidget(self.minimumSizeSlider)

        self.minimumSizeSpinBox = qt.QSpinBox()
        self.minimumSizeSpinBox.setMinimum(1)
        self.minimumSizeSpinBox.suffix = " voxels"
        self.scriptedEffect.addLabeledOptionsWidget("Minimum size:", self.minimumSizeSpinBox)

        self.applyButton = qt.QPushButton("Apply")
        self.applyButton.objectName = self.__class__.__name__ + "Apply"
        self.scriptedEffect.addOptionsWidget(self.applyButton)

        self.minimumSizeSlider.connect("valueChanged(int)", self.onSliderChanged)
        self.minimumSizeSpinBox.connect("valueChanged(int)", self.onMinimumSizeChanged)
        self.applyButton.connect("clicked()", self.onApply)

    def _addBars(self, function, width, color, z):
        container = ctk.ctkVTKPiecewiseFunction(self.scriptedEffect)
        container.setPiecewiseFunction(function)
        item = ctk.ctkTransferFunctionBarsItem(container)
        item.barWidth = width
        item.logMode = ctk.ctkTransferFunctionBarsItem.NoLog
        if color is not None:
            item.barColor = color
        item.setZValue(z)
        self.histogramView.scene().addItem(item)
        return container, item

    def createCursor(self, widget):
        return slicer.util.mainWindow().cursor

    def setMRMLDefaults(self):
        self.scriptedEffect.setParameterDefault("MinimumSize", 1)

    def activate(self):
        self.source, self.previewed = None, False
        self.updateGUIFromMRML()

    def deactivate(self):
        self._discardPreview()
        self.islands = None

    def updateGUIFromMRML(self):
        if self.previewed and self._selection() != self.source[:2]:
            self._discardPreview()
        enabled = self._readSelectedSegment()
        minimumSize = self.scriptedEffect.integerParameter("MinimumSize")
        for widget in (self.minimumSizeSlider, self.minimumSizeSpinBox):
            wasBlocked = widget.blockSignals(True)
            widget.enabled = enabled
            if widget is self.minimumSizeSpinBox:
                widget.value = minimumSize
            else:
                widget.value = self._sliderPosition(minimumSize)
            widget.blockSignals(wasBlocked)
        self.applyButton.enabled = self.previewed
        self._drawCutoff(minimumSize)

    def updateMRMLFromGUI(self):
        self.scriptedEffect.setParameter("MinimumSize", self.minimumSizeSpinBox.value)

    def onSliderChanged(self, position):
        self.minimumSizeSpinBox.value = round(10 ** (position / SLIDER_STEPS * self.logMaximum))

    def onMinimumSizeChanged(self, minimumSize):
        if self._readSelectedSegment() and self.islands.labels.size:
            self._write(self.islands.keep(minimumSize))
            self.previewed = True
        self.applyButton.enabled = self.previewed
        self._drawCutoff(minimumSize)
        self.updateMRMLFromGUI()

    def onApply(self):
        """Store the unfiltered segment for Undo, then keep the previewed islands."""
        if not self.previewed:
            return
        minimumSize = self.minimumSizeSpinBox.value
        self._write(self.islands.keep(1))
        self.scriptedEffect.saveStateForUndo()
        self._write(self.islands.keep(minimumSize))
        self.source, self.previewed = None, False
        self.updateGUIFromMRML()

    def _discardPreview(self):
        if self.previewed:
            self._write(self.islands.keep(1))
        self.source, self.previewed = None, False

    def _write(self, mask):
        """Replace the previewed segment directly; masking must not block a restore."""
        nodeID, segmentID, _ = self.source
        node = slicer.mrmlScene.GetNodeByID(nodeID)
        slicer.vtkSlicerSegmentationsModuleLogic.SetBinaryLabelmapToSegment(
            self._boxImage(mask), node, segmentID
        )
        self.source = (nodeID, segmentID, self._labelmapTime(node, segmentID))

    def _selection(self):
        parameters = self.scriptedEffect.parameterSetNode()
        node = parameters.GetSegmentationNode() if parameters else None
        segmentID = parameters.GetSelectedSegmentID() if node else None
        if not segmentID or node.GetSegmentation().GetSegment(segmentID) is None:
            return None
        return node.GetID(), segmentID

    @staticmethod
    def _labelmapTime(node, segmentID):
        name = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
        labelmap = node.GetSegmentation().GetSegment(segmentID).GetRepresentation(name)
        return labelmap.GetMTime() if labelmap else 0

    def _readSelectedSegment(self):
        """Label islands again only after the segment changed elsewhere, such as by Undo."""
        selection = self._selection()
        if selection is None:
            self.islands = self.source = None
            self.previewed = False
            return False
        node = slicer.mrmlScene.GetNodeByID(selection[0])
        source = (*selection, self._labelmapTime(node, selection[1]))
        if source == self.source:
            return True
        image = slicer.vtkOrientedImageData()
        node.GetBinaryLabelmapRepresentation(selection[1], image)
        scalars = image.GetPointData().GetScalars()
        mask = (
            vtk_to_numpy(scalars).reshape(image.GetDimensions()[::-1]) > 0
            if scalars is not None and not image.IsEmpty()
            else np.zeros((0, 0, 0), bool)
        )
        image.GetImageToWorldMatrix(self.imageToWorld)
        self.extentOrigin = image.GetExtent()[::2]
        self.islands = find_islands(mask)
        self.source, self.previewed = source, False
        self._drawHistogram()
        return True

    def _drawHistogram(self):
        sizes = self.islands.sizes[1:]
        largest = int(sizes.max(initial=1))
        self.logMaximum = float(np.log10(max(largest, 2)))
        wasBlocked = self.minimumSizeSpinBox.blockSignals(True)
        self.minimumSizeSpinBox.maximum = largest
        self.minimumSizeSpinBox.blockSignals(wasBlocked)
        voxels, edges = np.histogram(
            np.log10(sizes), bins=HISTOGRAM_BINS, range=(0, self.logMaximum), weights=sizes
        )
        self.histogramFunction.RemoveAllPoints()
        for start, count in zip(edges[:-1], voxels):
            self.histogramFunction.AddPoint(start, np.log10(1 + count))
        self.histogramFunction.AdjustRange((0, self.logMaximum))

    def _drawCutoff(self, minimumSize):
        position = np.log10(max(minimumSize, 1))
        epsilon = 1e-5 * self.logMaximum
        self.cutoffFunction.RemoveAllPoints()
        self.cutoffFunction.AddPoint(position - epsilon, 0.0)
        self.cutoffFunction.AddPoint(position, 1.0)
        self.cutoffFunction.AddPoint(position + epsilon, 0.0)
        self.cutoffFunction.AdjustRange((0, self.logMaximum))

    def _sliderPosition(self, minimumSize):
        fraction = np.log10(max(minimumSize, 1)) / self.logMaximum
        return int(round(min(fraction, 1.0) * SLIDER_STEPS))

    def _boxImage(self, mask):
        """Place a bounding-box mask at its voxels in the segment's labelmap."""
        z, y, x = self.islands.box
        i, j, k = self.extentOrigin
        image = slicer.vtkOrientedImageData()
        image.SetExtent(
            i + x.start, i + x.stop - 1, j + y.start, j + y.stop - 1, k + z.start, k + z.stop - 1
        )
        image.SetImageToWorldMatrix(self.imageToWorld)
        image.GetPointData().SetScalars(numpy_to_vtk(mask.astype(np.uint8).ravel(), deep=True))
        return image
