"""Submit a captured volume through MONAI Label without accessing the live scene."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from .client import MonaiClient
from .contracts import MonaiClientError
from .images import InferenceRequest, InferenceResult, read_result
from .progress import (
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)
from .sessions import VolumeSession


def run_inference(
    request: InferenceRequest,
    report: ReportProgress = ignore_progress,
    control: InferenceControl | None = None,
    *,
    session: VolumeSession | None = None,
) -> InferenceResult:
    """Perform one native Label request without touching the live MRML scene."""
    control = control or InferenceControl()
    control.check_cancelled()
    report(RequestProgress(RequestPhase.VALIDATING))
    with (
        MonaiClient(request.connection, report) as client,
        TemporaryDirectory(prefix="vessel-monai-") as temporary,
    ):
        model = client.models().get(request.model)
        if model is None or model.input_profile != request.input_profile:
            raise MonaiClientError("Model input requirements changed; refresh models.")
        control.check_cancelled()
        control.cancellable = model.cancellable
        report(RequestProgress(RequestPhase.VALIDATING, cancellable=model.cancellable))
        directory = Path(temporary)
        if session is not None:
            if session.snapshot is not request.snapshot or session.connection != request.connection:
                raise ValueError(
                    "The server image session does not match the submitted CT volume and server."
                )
            with session.use(client) as image:
                response = client.infer(
                    image,
                    request.model,
                    request.parameters,
                    control=control,
                    progress=model.progress,
                    cancellable=model.cancellable,
                )
        else:
            image = directory / "ct.nrrd"
            report(RequestProgress(RequestPhase.PREPARING))
            request.snapshot.write_image(image)
            response = client.infer(
                image,
                request.model,
                request.parameters,
                control=control,
                progress=model.progress,
                cancellable=model.cancellable,
            )
        return read_result(request, response, directory)
