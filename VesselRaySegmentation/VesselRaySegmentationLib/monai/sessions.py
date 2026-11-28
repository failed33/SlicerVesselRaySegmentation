"""Desktop owner of one native Label image session and the inferences that use it."""

from __future__ import annotations

import threading

from .client import MonaiClient
from .contracts import ConnectionSettings, InferenceResponse, MonaiClientError
from .images import InferenceRequest, InferenceResult, VolumeSnapshot, read_result
from .progress import (
    InferenceCancelled,
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
)


class VolumeSession:
    """Upload one immutable CT snapshot to one server and run serialized inferences on it.

    The upload is reused until the server expires it. Only a successful or a confirmed
    cancelled request proves the server is done with it; after any other failure, closing
    leaves the upload to native expiry rather than deleting it under running work.
    ``browser.BrowserSession`` is the SlicerWeb counterpart with the same contract.
    """

    def __init__(self, connection: ConnectionSettings, snapshot: VolumeSnapshot) -> None:
        self.connection = connection
        self.snapshot = snapshot
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._session_id: str | None = None
        self._uncertain = False

    def serves(self, request: InferenceRequest) -> bool:
        """Whether the request submits this snapshot object to this server."""
        return request.snapshot is self.snapshot and request.connection == self.connection

    def infer(
        self, request: InferenceRequest, report: ReportProgress, control: InferenceControl
    ) -> InferenceResult:
        """Validate the model, ensure the upload and run one request; never touches MRML."""
        if not self.serves(request):
            raise ValueError("The image session does not hold the submitted CT on this server.")
        with self._lock:
            self._check_open()
            control.check_cancelled()
            with MonaiClient(self.connection, report) as client:
                response = self._submit(client, request, report, control)
        return read_result(request, response)

    def _submit(
        self,
        client: MonaiClient,
        request: InferenceRequest,
        report: ReportProgress,
        control: InferenceControl,
    ) -> InferenceResponse:
        report(RequestProgress(RequestPhase.VALIDATING))
        model = request.select_model(client.models())
        self._check_open()
        control.check_cancelled()
        control.cancellable = model.cancellable
        report(RequestProgress(RequestPhase.VALIDATING, cancellable=model.cancellable))
        report(RequestProgress(RequestPhase.CHECKING_SESSION))
        session_id = self._ensure_upload(client, report)
        self._check_open()
        try:
            return client.infer(session_id, model, request.parameters, control)
        except InferenceCancelled:
            raise
        except BaseException:
            # A gateway error or timeout does not prove that native work stopped.
            self._uncertain = True
            raise

    def _ensure_upload(self, client: MonaiClient, report: ReportProgress) -> str:
        if self._session_id is not None and client.session_exists(self._session_id):
            report(RequestProgress(RequestPhase.SESSION_READY))
            return self._session_id
        self._session_id = None
        report(RequestProgress(RequestPhase.PREPARING))
        with self.snapshot.image_file() as path:
            self._session_id = client.create_session(path)
        self._uncertain = False
        return self._session_id

    def _check_open(self) -> None:
        if self._closed.is_set():
            raise MonaiClientError("The server image session is closed.")

    def begin_close(self) -> None:
        """Reject new requests immediately, without waiting for an active one."""
        self._closed.set()

    def close(self) -> None:
        """Wait for the active request, then delete the upload unless it is uncertain."""
        self.begin_close()
        with self._lock:
            session_id, self._session_id = self._session_id, None
            if session_id is None or self._uncertain:
                return
            with MonaiClient(self.connection.for_cleanup()) as client:
                client.delete_session(session_id)
