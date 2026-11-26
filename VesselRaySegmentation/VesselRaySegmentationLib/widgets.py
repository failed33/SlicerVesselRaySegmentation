"""Controller for the setup, presegmentation, cleanup, centerline and refinement panel.

The layout lives in Resources/UI/VesselRaySegmentation.ui (Slicer's scripted-module layout:
numbered collapsible steps, labelled rows with tooltips, a collapsed Advanced section). Each
step's action is enabled only when its inputs are valid; below it, the step shows its missing
input, progress and result.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import qt

from .logic import missing_centerline_source, missing_segment, missing_volume
from .monai.contracts import ConnectionSettings
from .tasks import TaskController
from .ui.background import run_in_background
from .ui.feedback import RequestFeedback
from .vessels.islands import ISLANDS_EFFECT

# Give Qt and the browser one display frame to paint an acknowledgement before
# main-thread scene capture or result import blocks the event loop.
ACKNOWLEDGE_DELAY_MS = 50
ENDPOINT_SETTING = "VesselRaySegmentation/endpoint"
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"  # the library's dependencies


@dataclass(frozen=True)
class Step:
    """One workflow action, its feedback and the input it still needs ("" when ready)."""

    button: Any
    feedback: RequestFeedback
    action: str
    missing: Callable[[], str]
    run: Callable[[], None]


def _count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"


def _mask_token_input(widget) -> tuple[Any, Any]:
    """SlicerWeb's Qt shim ignores QLineEdit.setEchoMode, so mask its HTML input instead."""
    from js import MutationObserver, Object
    from pyodide.ffi import create_proxy, to_js

    element = widget.element()

    def mask(*_args) -> None:
        field = element.querySelector("input")
        if field is not None:
            field.type = "password"
            field.autocomplete = "off"

    callback = create_proxy(mask)
    observer = MutationObserver.new(callback)
    options = to_js({"childList": True, "subtree": True}, dict_converter=Object.fromEntries)
    observer.observe(element, options)
    mask()
    return observer, callback


class WorkflowPanel:
    """Run, validate and report the workflow steps of the module's .ui panel."""

    def __init__(self, ui, logic) -> None:
        self.logic = logic
        self.tasks = TaskController(run_in_background)
        self.pending = False
        self.running_button: tuple[Any, str] | None = None
        self.arg_models = []
        self.model_o_models = []
        self.parameters = None
        self.restoring = False
        self.volume = ui.volumeSelector
        self.endpoint = ui.serverUrlLineEdit
        self.token = ui.accessTokenLineEdit
        self.timeout = ui.timeoutSpinBox
        self.arg_model = ui.presegmentationModelComboBox
        self.arg_segment = ui.presegmentationSelector
        self.cleaned_segment = ui.cleanedSegmentationSelector
        self.centerline = ui.centerlinesSelector
        self.model_o_model = ui.refinementModelComboBox
        self.refresh_button = ui.refreshButton
        self.arg_button = ui.presegmentationButton
        self.cleanup_button = ui.cleanupButton
        self.extract_button = ui.centerlinesButton
        self.model_o_button = ui.refinementButton
        # Inputs locked while a step runs; actions follow _validate.
        self.controls = [
            self.volume,
            self.endpoint,
            self.token,
            self.timeout,
            self.arg_model,
            self.arg_segment,
            self.cleaned_segment,
            self.centerline,
            self.model_o_model,
        ]
        self.segment_fields = (
            (self.arg_segment, "presegmentation", "presegmentationSegmentID"),
            (self.cleaned_segment, "cleanedSegmentation", "cleanedSegmentID"),
        )
        self.steps = self._create_steps(ui)
        self.feedback = self.steps[0].feedback  # the step that acted last
        self.endpoint.text = str(qt.QSettings().value(ENDPOINT_SETTING, ""))
        if self.tasks.browser:
            self.token_observer = _mask_token_input(self.token)
        else:
            self.token.setEchoMode(qt.QLineEdit.Password)
        self._connect_inputs()
        self._validate()

    def _create_steps(self, ui) -> list[Step]:
        steps = [
            Step(
                self.refresh_button,
                self._feedback_in(ui.setupFeedback),
                "Load the models available on the server.",
                self._connection_missing,
                self.refresh,
            ),
            Step(
                self.arg_button,
                self._feedback_in(ui.presegmentationFeedback),
                "Segment the vessels in the CT volume.",
                self._presegmentation_missing,
                self.run_arg,
            ),
            Step(
                self.cleanup_button,
                self._feedback_in(ui.cleanupFeedback),
                "Copy the presegmentation and remove small islands in Segment Editor.",
                lambda: missing_segment(
                    self.arg_segment.currentNode(),
                    self.arg_segment.currentSegmentID(),
                    "presegmentation",
                ),
                self.prepare_cleanup,
            ),
            Step(
                self.extract_button,
                self._feedback_in(ui.centerlinesFeedback),
                "Trace centerlines through every vessel.",
                self._centerlines_missing,
                self.extract,
            ),
            Step(
                self.model_o_button,
                self._feedback_in(ui.refinementFeedback),
                "Refine the vessel segmentation along the centerlines.",
                self._refinement_missing,
                self.run_model_o,
            ),
        ]
        for step in steps:
            step.button.connect("clicked()", step.run)
        return steps

    def _feedback_in(self, container) -> RequestFeedback:
        feedback = RequestFeedback(self.tasks.cancel)
        qt.QVBoxLayout(container).addWidget(feedback.widget)
        container.layout().setContentsMargins(0, 0, 0, 0)
        return feedback

    def _connect_inputs(self) -> None:
        for widget, signal in (
            (self.volume, "currentNodeChanged(vtkMRMLNode*)"),
            (self.centerline, "currentNodeChanged(vtkMRMLNode*)"),
            (self.endpoint, "textChanged(QString)"),
            (self.token, "textChanged(QString)"),
            (self.timeout, "valueChanged(int)"),
            (self.arg_model, "currentIndexChanged(int)"),
            (self.model_o_model, "currentIndexChanged(int)"),
        ):
            widget.connect(signal, self._validate)
        for selector, _node, _segment in self.segment_fields:
            for signal in ("currentNodeChanged(vtkMRMLNode*)", "currentSegmentChanged(QString)"):
                selector.connect(signal, self._segments_changed)

    def bind(self, parameters) -> None:
        """Restore segment selections from the scene; connectGui cannot represent them."""
        self.parameters = parameters
        if parameters is None:
            return
        self.restoring = True
        try:
            for selector, node, segment in self.segment_fields:
                selector.setCurrentNode(getattr(parameters, node))
                if getattr(parameters, segment):
                    selector.setCurrentSegmentID(getattr(parameters, segment))
        finally:
            self.restoring = False
        self._segments_changed()

    def _segments_changed(self, *_args) -> None:
        if self.parameters is not None and not self.restoring:
            for selector, node, segment in self.segment_fields:
                setattr(self.parameters, node, selector.currentNode())
                setattr(self.parameters, segment, selector.currentSegmentID() or "")
        self._validate()

    def scene_closing(self) -> None:
        """Drop the pending result and the server upload of a volume that is going away."""
        self.tasks.discard()
        self.tasks.release_session()
        self.logic.cleanup()
        if self.pending:
            self.feedback.discarding("Scene closed. The pending result will be discarded.")

    # --- validation

    def _connection_missing(self) -> str:
        if not str(self.endpoint.text).strip():
            return "Enter the server URL."
        try:
            self.connection()
        except ValueError as error:
            return str(error)
        return ""

    def _presegmentation_missing(self) -> str:
        if not self.arg_models:
            return "Refresh models to choose a presegmentation model."
        return missing_volume(self.volume.currentNode())

    def _centerlines_missing(self) -> str:
        if not self.logic.centerlines_available():
            return "Install the SlicerVMTK extension to generate centerlines."
        return missing_centerline_source(
            self.cleaned_segment.currentNode(), self.cleaned_segment.currentSegmentID()
        )

    def _refinement_missing(self) -> str:
        if not self.model_o_models:
            return "Refresh models to choose a refinement model."
        if self.centerline.currentNode() is None:
            return "Select the centerlines."
        return missing_volume(self.volume.currentNode())

    def _validate(self, *_args) -> None:
        """Enable each action only when its inputs are valid, and say what is missing."""
        for combo in (self.arg_model, self.model_o_model):
            combo.enabled = not self.pending and combo.count > 0
        for step in self.steps:
            missing = "" if self.pending else step.missing()
            step.button.enabled = not self.pending and not missing
            step.button.toolTip = missing or step.action
            step.feedback.require(missing)

    # --- actions

    def connection(self) -> ConnectionSettings:
        return ConnectionSettings(
            str(self.endpoint.text).strip(), float(self.timeout.value), str(self.token.text)
        )

    def _feedback_for(self, button) -> RequestFeedback:
        return next(step.feedback for step in self.steps if step.button is button)

    def _begin(self, text: str, button, running: str, cancellable: bool = True) -> None:
        """Lock the workflow until the request settles, including after a discard."""
        self.pending = True
        self.feedback = self._feedback_for(button)
        for control in self.controls:
            control.enabled = False
        self.running_button = (button, button.text)
        button.text = running
        self.feedback.begin(text, cancellable)
        self._validate()

    def _end(self, text: str) -> None:
        self.pending = False
        for control in self.controls:
            control.enabled = True
        if self.running_button is not None:
            button, label = self.running_button
            button.text = label
            self.running_button = None
        self.feedback.finish(text)
        self._validate()

    def failed(self, error) -> None:
        self._end(str(error))

    def refresh(self) -> None:
        if self.pending:
            return
        try:
            connection = self.connection()
            self._begin("Checking server", self.refresh_button, "Refreshing models...")
            if sys.platform != "emscripten":
                from slicer.packaging import load_pyproject_dependencies, pip_ensure

                pip_ensure(
                    load_pyproject_dependencies(PYPROJECT), requester="Vessel Ray Segmentation"
                )
            self.tasks.discover(connection, self._models_ready, self.failed)
        except Exception as error:
            self.feedback = self._feedback_for(self.refresh_button)
            self.failed(error)

    def _models_ready(self, models) -> None:
        self.arg_models, self.model_o_models = self.logic.select_models(models)
        for combo, available in [
            (self.arg_model, self.arg_models),
            (self.model_o_model, self.model_o_models),
        ]:
            combo.clear()
            for model in available:
                combo.addItem(model.title)
                combo.setItemData(combo.count - 1, model.name, qt.Qt.ToolTipRole)
        self._end(
            f"Connected. {_count(len(self.arg_models), 'presegmentation model', 'presegmentation models')} and "
            f"{_count(len(self.model_o_models), 'refinement model', 'refinement models')}."
        )
        qt.QSettings().setValue(ENDPOINT_SETTING, str(self.endpoint.text).strip())

    def _run(self, models, combo, button, running: str) -> None:
        if self.pending or self.tasks.disposed:
            return
        self.tasks.prepare_inference()
        self._begin("Preparing input", button, running)
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, lambda: self._submit(models, combo))

    def _submit(self, models, combo) -> None:
        if self.tasks.disposed:
            return
        try:
            if self.tasks.cancelled:
                self._end("Cancelled before submission.")
                return
            if combo.currentIndex < 0 or combo.currentIndex >= len(models):
                raise ValueError("Refresh models and select one.")
            request = self.logic.request(
                self.volume.currentNode(),
                models[combo.currentIndex],
                self.connection(),
                self.centerline.currentNode(),
            )
            self.tasks.infer(request, self._inference_ready, self.failed, self.feedback.show)
        except Exception as error:
            self.failed(error)

    def run_arg(self) -> None:
        self._run(self.arg_models, self.arg_model, self.arg_button, "Running presegmentation...")

    def run_model_o(self) -> None:
        self._run(
            self.model_o_models,
            self.model_o_model,
            self.model_o_button,
            "Running refinement...",
        )

    def _inference_ready(self, result) -> None:
        self.feedback.step("Importing result")
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, lambda: self._import_result(result))

    def _import_result(self, result) -> None:
        if self.tasks.disposed:
            return
        try:
            if self.tasks.cancelled:
                self._end("Result discarded before import.")
                return
            segmentation = self.logic.import_result(result)
            if result.request.input_profile == "image":
                self.arg_segment.setCurrentNode(segmentation)
                self.arg_segment.setCurrentSegmentID(
                    segmentation.GetSegmentation().GetNthSegmentID(0)
                )
            self._end(f"Finished in {self.feedback.elapsed()}. Created {segmentation.GetName()}.")
        except Exception as error:
            self.failed(error)

    def prepare_cleanup(self) -> None:
        self.feedback = self._feedback_for(self.cleanup_button)
        try:
            output = self.logic.prepare_cleanup(
                self.arg_segment.currentNode(), self.arg_segment.currentSegmentID()
            )
            segment_id = output.GetSegmentation().GetNthSegmentID(0)
            self.cleaned_segment.setCurrentNode(output)
            self.cleaned_segment.setCurrentSegmentID(segment_id)
            self.feedback.notify(f"Created {output.GetName()}.")
            self.open_segment_editor(output, self.volume.currentNode(), segment_id)
        except Exception as error:
            self.failed(error)

    @staticmethod
    def open_segment_editor(segmentation, volume, segment_id: str) -> None:
        """Show Segment Editor on the segment with island removal active.

        SlicerWeb ports a fixed set of desktop effects, so it opens native Islands there.
        """
        import slicer

        if segmentation is None or not segment_id:
            raise ValueError("Create or select a cleaned segmentation first")
        if sys.platform == "emscripten":
            from slicerweb import host, segment_editor

            host.emit("select-module", {"name": "SegmentEditor"})
            editor = segment_editor.editor()
            editor.setup(segmentation.GetID(), volume.GetID() if volume else None)
            editor.selectSegment(segment_id)
            segment_editor.segmentEditorSetEffectParameter(
                "Islands", "Operation", "REMOVE_SMALL_ISLANDS"
            )
            editor.setEffect("Islands")
            return
        if slicer.util.mainWindow() is not None:
            slicer.util.selectModule("SegmentEditor")
        editor = slicer.modules.segmenteditor.widgetRepresentation().self().editor
        editor.setSegmentationNode(segmentation)
        editor.setSourceVolumeNode(volume)
        editor.setCurrentSegmentID(segment_id)
        editor.setActiveEffectByName(ISLANDS_EFFECT)

    def extract(self) -> None:
        """VMTK and curve import block the event loop; acknowledge the click first."""
        if self.pending:
            return
        self._begin(
            "Generating centerlines",
            self.extract_button,
            "Generating centerlines...",
            cancellable=False,
        )
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, self._extract)

    def _extract(self) -> None:
        if self.tasks.disposed:
            return
        try:
            output, extraction = self.logic.extract_centerlines(
                self.cleaned_segment.currentNode(), self.cleaned_segment.currentSegmentID()
            )
            self.centerline.setCurrentNode(output)
            missing = extraction.failed_components + extraction.empty_components
            self._end(
                f"Created {_count(extraction.curve_count, 'centerline branch', 'centerline branches')}."
                + (
                    f" {_count(missing, 'vessel part', 'vessel parts')} without centerlines."
                    if missing
                    else ""
                )
            )
        except Exception as error:
            self.failed(error)

    def cleanup(self) -> None:
        for step in self.steps:
            step.feedback.stop()
        self.tasks.dispose()
        self.logic.cleanup()
        self.token.text = ""
        if self.tasks.browser:
            observer, callback = self.token_observer
            observer.disconnect()
            callback.destroy()
