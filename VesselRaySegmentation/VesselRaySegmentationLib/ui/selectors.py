"""Model and segment selection controls for the workflow panel."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import qt

from ..monai.contracts import ModelDescriptor


class ModelSelector:
    """List the offered models by title; the combo box is usable only while there are some."""

    def __init__(self, combo: Any) -> None:
        self.combo = combo
        self.models: list[ModelDescriptor] = []
        self.combo.enabled = False

    @property
    def enabled(self) -> bool:
        return self.combo.enabled

    @enabled.setter
    def enabled(self, enabled: bool) -> None:
        self.combo.enabled = enabled and bool(self.models)

    def offer(self, models: Iterable[ModelDescriptor]) -> None:
        """Replace the listed models; the first one is selected."""
        self.models = list(models)
        self.combo.clear()
        for index, model in enumerate(self.models):
            self.combo.addItem(model.title)
            self.combo.setItemData(index, model.name, qt.Qt.ToolTipRole)

    def current(self) -> ModelDescriptor:
        index = self.combo.currentIndex
        if not 0 <= index < len(self.models):
            raise ValueError("Initialize and select a model.")
        return self.models[index]


class SegmentSelector:
    """List a segmentation's segments below an entry that stands for no single segment.

    Slicer's qMRMLSegmentSelectorWidget names that entry "None" and indents its segment row.
    Here the module names the entry, as in "All segments", and both rows align with the form.
    The entry's segment ID is "".
    """

    def __init__(
        self, segmentation_selector, segment_combo, unselected: str, changed: Callable[[], None]
    ) -> None:
        import slicer

        segmentation_selector.addEnabled = False
        segmentation_selector.removeEnabled = True
        segmentation_selector.editEnabled = True
        segmentation_selector.renameEnabled = True
        segmentation_selector.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.segmentation_selector = segmentation_selector
        self.segment_combo = segment_combo
        self.unselected = unselected
        self.changed = changed
        self.events = (
            slicer.vtkSegmentation.SegmentAdded,
            slicer.vtkSegmentation.SegmentRemoved,
            slicer.vtkSegmentation.SegmentModified,
            slicer.vtkSegmentation.SegmentsOrderModified,
        )
        self.node = None
        self.observers: list[int] = []
        self.segment_ids = [""]
        self.stale = False
        self._observe(segmentation_selector.currentNode())
        segmentation_selector.connect("currentNodeChanged(vtkMRMLNode*)", self._node_changed)
        # Slicer connects this action only for the selectors of its own C++ modules.
        segmentation_selector.connect(
            "nodeAboutToBeEdited(vtkMRMLNode*)", lambda node: slicer.app.openNodeModule(node)
        )
        segment_combo.connect("currentIndexChanged(int)", lambda _index: self.changed())

    @property
    def enabled(self) -> bool:
        return self.segmentation_selector.enabled

    @enabled.setter
    def enabled(self, enabled: bool) -> None:
        self.segmentation_selector.enabled = enabled
        self.segment_combo.enabled = enabled and self.node is not None

    def currentNode(self) -> Any:  # noqa: N802 - Slicer's selector method name
        return self.node

    def setCurrentNode(self, node: Any) -> None:  # noqa: N802
        self.segmentation_selector.setCurrentNode(node)

    def currentSegmentID(self) -> str:  # noqa: N802
        self._refresh()
        return self.segment_ids[self.segment_combo.currentIndex]

    def setCurrentSegmentID(self, segment_id: str) -> None:  # noqa: N802
        self._refresh()
        self.segment_combo.currentIndex = self._index(segment_id)

    def _index(self, segment_id: str) -> int:
        """The segment's row; an ID the segmentation lacks selects the unselected entry."""
        return self.segment_ids.index(segment_id) if segment_id in self.segment_ids else 0

    def cleanup(self) -> None:
        self._observe(None)

    def _node_changed(self, node: Any) -> None:
        self._observe(node)
        self.changed()

    def _observe(self, node: Any) -> None:
        if self.node is not None:
            for observer in self.observers:
                self.node.RemoveObserver(observer)
        self.node = node
        self.observers = (
            [node.AddObserver(event, self._segments_modified) for event in self.events]
            if node is not None
            else []
        )
        self._list_segments("")

    def _segments_modified(self, *_args) -> None:
        """A labelmap import adds its segments one by one; list them once it is done."""
        if not self.stale:
            self.stale = True
            qt.QTimer.singleShot(0, self._refresh)

    def _refresh(self) -> None:
        if not self.stale:
            return
        selected = self.segment_ids[self.segment_combo.currentIndex]
        self._list_segments(selected)
        if self.segment_ids[self.segment_combo.currentIndex] != selected:
            self.changed()

    def _list_segments(self, selected: str) -> None:
        self.stale = False
        names = self._segment_names()
        self.segment_ids = ["", *names]
        blocked = self.segment_combo.blockSignals(True)
        self.segment_combo.clear()
        self.segment_combo.addItems([self.unselected, *names.values()])
        self.segment_combo.currentIndex = self._index(selected)
        self.segment_combo.blockSignals(blocked)
        self.segment_combo.enabled = self.enabled and self.node is not None

    def _segment_names(self) -> dict[str, str]:
        """Each segment's name by its ID, in the segmentation's order."""
        segmentation = self.node.GetSegmentation() if self.node is not None else None
        if segmentation is None:
            return {}
        return {id_: segmentation.GetSegment(id_).GetName() for id_ in segmentation.GetSegmentIDs()}
