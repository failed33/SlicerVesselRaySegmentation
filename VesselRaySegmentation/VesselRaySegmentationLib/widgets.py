"""Controller for the setup, presegmentation, centerline and refinement panel.

The layout lives in Resources/UI/VesselRaySegmentation.ui (Slicer's scripted-module layout:
numbered collapsible steps, labelled rows with tooltips, a collapsed Advanced section). Each
step's action is enabled only when its inputs are valid, and its tooltip names a missing
input; below it, the step shows its progress and result.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import qt

from .logic import VesselRaySegmentationLogic
from .messages import (
    CANCELLED_BEFORE_SUBMISSION,
    CHECKING_TOOLS,
    DISCARDED_BEFORE_IMPORT,
    GENERATING_CENTERLINES,
    IMPORTING_RESULT,
    SCENE_CLOSED,
    SERVER_NOT_CONNECTED,
    added,
    centerlines_extracted,
    created,
    inference_finished,
    models_found,
)
from .monai.contracts import ConnectionSettings, ModelDescriptor
from .monai.images import InferenceResult
from .monai.progress import PHASE_LABELS, RequestPhase
from .tasks import TaskController
from .ui.feedback import RequestFeedback
from .ui.host import prepare_host
from .ui.models import ModelSelector
from .ui.segments import SegmentSelector
from .ui.steps import WorkflowStep
from .ui.token import mask_token_input
from .validation import (
    missing_centerline_extraction,
    missing_connection,
    missing_presegmentation,
    missing_refinement,
)

# Give Qt and the browser one display frame to paint an acknowledgement before
# main-thread scene capture or result import blocks the event loop.
ACKNOWLEDGE_DELAY_MS = 50
ENDPOINT_SETTING = "VesselRaySegmentation/endpoint"

# Adds an inference result to the scene and says where it went.
ImportResult = Callable[[InferenceResult], str]


class WorkflowPanel:
    """Run, validate and report the workflow steps of the module's .ui panel.

    One step runs at a time; until it settles, ``pending`` locks the inputs and every action.
    """

    def __init__(self, ui: Any, logic: VesselRaySegmentationLogic, tasks: TaskController) -> None:
        self.logic = logic
        self.tasks = tasks
        self.pending = False
        self.parameters = None
        self._restoring = False
        self._host_status: list[str] = []
        self.volume = ui.volumeSelector
        self.endpoint = ui.serverUrlLineEdit
        self.token = ui.accessTokenLineEdit
        self.timeout = ui.timeoutSpinBox
        self.presegmentation_model = ModelSelector(ui.presegmentationModelComboBox)
        self.presegmented_segment = SegmentSelector(
            ui.presegmentedSegmentationSelector,
            ui.presegmentedSegmentComboBox,
            "Create segments from labels",
            self._segments_changed,
        )
        self.vessel_segment = SegmentSelector(
            ui.vesselSegmentationSelector,
            ui.vesselSegmentComboBox,
            "All segments",
            self._segments_changed,
        )
        self.centerline = ui.centerlinesSelector
        self.refinement_model = ModelSelector(ui.refinementModelComboBox)
        self.refined_segment = SegmentSelector(
            ui.refinedSegmentationSelector,
            ui.refinedSegmentComboBox,
            "Create new segment",
            self._segments_changed,
        )
        # Inputs locked while a step runs.
        self.controls = [
            self.volume,
            self.endpoint,
            self.token,
            self.timeout,
            self.presegmentation_model,
            self.presegmented_segment,
            self.vessel_segment,
            self.centerline,
            self.refinement_model,
            self.refined_segment,
        ]
        self.segment_fields = (
            (self.presegmented_segment, "presegmentedSegmentation", "presegmentedSegmentID"),
            (self.vessel_segment, "vesselSegmentation", "vesselSegmentID"),
            (self.refined_segment, "refinedSegmentation", "refinedSegmentID"),
        )
        self.setup_step = self._step(
            ui.initializeButton,
            ui.setupFeedback,
            "Install missing Python packages and SlicerVMTK, then load the server's models.",
            "Initializing...",
            lambda: missing_connection(
                str(self.endpoint.text), float(self.timeout.value), str(self.token.text)
            ),
            self.initialize,
        )
        self.presegmentation_step = self._step(
            ui.presegmentationButton,
            ui.presegmentationFeedback,
            "Segment the vessels in the CT volume.",
            "Running presegmentation...",
            lambda: missing_presegmentation(
                self.presegmentation_model.models,
                self.volume.currentNode(),
                self.presegmented_segment.currentNode(),
            ),
            self.run_presegmentation,
        )
        self.centerlines_step = self._step(
            ui.centerlinesButton,
            ui.centerlinesFeedback,
            "Trace centerlines through every vessel.",
            "Generating centerlines...",
            lambda: missing_centerline_extraction(self.vessel_segment.currentNode()),
            self.extract_centerlines,
        )
        self.refinement_step = self._step(
            ui.refinementButton,
            ui.refinementFeedback,
            "Refine the vessel segmentation along the centerlines.",
            "Running refinement...",
            lambda: missing_refinement(
                self.refinement_model.models,
                self.centerline.currentNode(),
                self.volume.currentNode(),
                self.refined_segment.currentNode(),
            ),
            self.run_refinement,
        )
        self.steps = (
            self.setup_step,
            self.presegmentation_step,
            self.centerlines_step,
            self.refinement_step,
        )
        self.active = self.setup_step  # the step that acted last
        self.endpoint.text = str(qt.QSettings().value(ENDPOINT_SETTING, ""))
        self._release_token_mask = mask_token_input(self.token)
        self._connect_inputs()
        self._validate()

    @property
    def feedback(self) -> RequestFeedback:
        """The feedback of the step that acted last."""
        return self.active.feedback

    def _step(
        self,
        button: Any,
        container: Any,
        action: str,
        running: str,
        missing: Callable[[], str],
        run: Callable[[], None],
    ) -> WorkflowStep:
        """Place the step's feedback in its .ui container and run it when its button is clicked."""
        feedback = RequestFeedback(self.tasks.cancel)
        layout = qt.QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(feedback.widget)
        button.connect("clicked()", run)
        return WorkflowStep(button, feedback, action, running, missing)

    def _connect_inputs(self) -> None:
        for widget, signal in (
            (self.volume, "currentNodeChanged(vtkMRMLNode*)"),
            (self.centerline, "currentNodeChanged(vtkMRMLNode*)"),
            (self.endpoint, "textChanged(QString)"),
            (self.token, "textChanged(QString)"),
            (self.timeout, "valueChanged(int)"),
        ):
            widget.connect(signal, self._validate)

    def bind(self, parameters) -> None:
        """Restore segment selections from the scene; connectGui cannot represent them."""
        self.parameters = parameters
        if parameters is None:
            return
        self._restoring = True
        try:
            for selector, node, segment in self.segment_fields:
                selector.setCurrentNode(getattr(parameters, node))
                selector.setCurrentSegmentID(getattr(parameters, segment))
        finally:
            self._restoring = False
        self._segments_changed()

    def _segments_changed(self, *_args) -> None:
        if self.parameters is not None and not self._restoring:
            for selector, node, segment in self.segment_fields:
                setattr(self.parameters, node, selector.currentNode())
                setattr(self.parameters, segment, selector.currentSegmentID())
        self._validate()

    def scene_closing(self) -> None:
        """Drop the pending result and the server upload of a volume that is going away."""
        self.tasks.discard()
        self.tasks.release_session()
        self.logic.cleanup()
        if self.pending:
            self.feedback.discarding(SCENE_CLOSED)

    def cleanup(self) -> None:
        for step in self.steps:
            step.feedback.stop()
        for selector, _node, _segment in self.segment_fields:
            selector.cleanup()
        self.tasks.dispose()
        self.logic.cleanup()
        self.token.text = ""
        self._release_token_mask()

    # --- one step at a time

    def _validate(self, *_args) -> None:
        for step in self.steps:
            step.validate(locked=self.pending)

    def _lock_inputs(self, locked: bool) -> None:
        for control in self.controls:
            control.enabled = not locked

    def _begin(self, step: WorkflowStep, text: str, cancellable: bool = True) -> None:
        """Lock the workflow until the step settles, including after a discard."""
        self.pending = True
        self.active = step
        self._lock_inputs(True)
        step.begin(text, cancellable)
        self._validate()

    def _end(self, text: str) -> None:
        self.pending = False
        self._lock_inputs(False)
        self.active.finish(text)
        self._validate()

    def failed(self, error) -> None:
        self._end(str(error))

    # --- setup

    def connection(self) -> ConnectionSettings:
        return ConnectionSettings(
            str(self.endpoint.text).strip(), float(self.timeout.value), str(self.token.text)
        )

    def initialize(self) -> None:
        """Install what the host lacks, then load the server's models; report each in turn."""
        if self.pending:
            return
        self.active = self.setup_step
        try:
            connection = self.connection()
            self._begin(self.setup_step, CHECKING_TOOLS)
            self._host_status = prepare_host()
            self.feedback.step(PHASE_LABELS[RequestPhase.VALIDATING])
            self.tasks.discover(connection, self._models_ready, self._server_failed)
        except Exception as error:
            self.failed(error)

    def _initialized(self, server: str) -> None:
        """Report the host's tools above the server's status."""
        self._end("\n".join([*self._host_status, server]))

    def _models_ready(self, models: dict[str, ModelDescriptor]) -> None:
        self._offer_models(models)
        qt.QSettings().setValue(ENDPOINT_SETTING, str(self.endpoint.text).strip())
        self._initialized(
            models_found(self.presegmentation_model.models, self.refinement_model.models)
        )

    def _server_failed(self, error) -> None:
        """Withdraw the models of an earlier connection: this server offers none."""
        self._offer_models({})
        self._initialized(f"{SERVER_NOT_CONNECTED}\n{error}")

    def _offer_models(self, models: dict[str, ModelDescriptor]) -> None:
        presegmentation, refinement = self.logic.select_models(models)
        self.presegmentation_model.offer(presegmentation)
        self.refinement_model.offer(refinement)

    # --- inference

    def run_presegmentation(self) -> None:
        self._run_inference(
            self.presegmentation_step, self.presegmentation_model, self.presegmented_segment
        )

    def run_refinement(self) -> None:
        self._run_inference(self.refinement_step, self.refinement_model, self.refined_segment)

    def _run_inference(
        self, step: WorkflowStep, model: ModelSelector, destination: SegmentSelector
    ) -> None:
        """Capture the chosen destination before the asynchronous request."""
        if self.pending or self.tasks.disposed:
            return
        import_result = partial(
            self._place_result,
            destination.currentNode(),
            destination.currentSegmentID(),
            step is self.presegmentation_step,
        )
        self.tasks.prepare_inference()
        self._begin(step, PHASE_LABELS[RequestPhase.PREPARING])
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, lambda: self._submit(model, import_result))

    def _submit(self, model: ModelSelector, import_result: ImportResult) -> None:
        if self.tasks.disposed:
            return
        try:
            if self.tasks.cancelled:
                self._end(CANCELLED_BEFORE_SUBMISSION)
                return
            request = self.logic.request(
                self.volume.currentNode(),
                model.current(),
                self.connection(),
                self.centerline.currentNode(),
            )
            self.tasks.infer(
                request,
                partial(self._inference_ready, import_result),
                self.failed,
                self.feedback.show,
            )
        except Exception as error:
            self.failed(error)

    def _inference_ready(self, import_result: ImportResult, result: InferenceResult) -> None:
        self.feedback.step(IMPORTING_RESULT)
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, lambda: self._import(import_result, result))

    def _import(self, import_result: ImportResult, result: InferenceResult) -> None:
        if self.tasks.disposed:
            return
        try:
            if self.tasks.cancelled:
                self._end(DISCARDED_BEFORE_IMPORT)
                return
            self._end(inference_finished(str(self.feedback.elapsed()), import_result(result)))
        except Exception as error:
            self.failed(error)

    def _place_result(
        self, output: Any, segment_id: str, select_for_centerlines: bool, result: InferenceResult
    ) -> str:
        if output is not None and (
            self.logic.scene.GetNodeByID(output.GetID()) != output
            or (segment_id and output.GetSegmentation().GetSegment(segment_id) is None)
        ):
            raise ValueError(
                "The selected destination was removed. Select an output and run again."
            )
        segmentation = self.logic.import_result(result, output, segment_id)
        if select_for_centerlines:
            self.vessel_segment.setCurrentNode(segmentation)
            self.vessel_segment.setCurrentSegmentID(segment_id)
        return created(segmentation) if output is None else added(segmentation, segment_id)

    # --- centerlines

    def extract_centerlines(self) -> None:
        """VMTK and curve import block the event loop; acknowledge the click first."""
        if self.pending:
            return
        self._begin(self.centerlines_step, GENERATING_CENTERLINES, cancellable=False)
        qt.QTimer.singleShot(ACKNOWLEDGE_DELAY_MS, self._extract_centerlines)

    def _extract_centerlines(self) -> None:
        if self.tasks.disposed:
            return
        try:
            output, extraction = self.logic.extract_centerlines(
                self.vessel_segment.currentNode(), self.vessel_segment.currentSegmentID()
            )
            self.centerline.setCurrentNode(output)
            self._end(centerlines_extracted(extraction))
        except Exception as error:
            self.failed(error)
