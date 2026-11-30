"""Desktop HTTPX transport for the native Label exchanges defined in ``contracts``.

HTTPX is imported lazily: the desktop panel installs it before its first discovery.
"""

from __future__ import annotations

import logging
import ssl
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from . import contracts as wire
from .contracts import (
    ConnectionSettings,
    InferenceResponse,
    ModelDescriptor,
    MonaiClientError,
    WireRequest,
    WireResponse,
)
from .progress import (
    InferenceCancelled,
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)

if TYPE_CHECKING:
    import httpx

UPLOAD_REPORT_INTERVAL_SECONDS = 0.25
PROGRESS_RECONNECT_SECONDS = 1.0

logger = logging.getLogger(__name__)


def fetch_models(connection: ConnectionSettings) -> dict[str, ModelDescriptor]:
    with MonaiClient(connection) as client:
        return client.models()


class MonaiClient:
    """One HTTPX connection pool shared by a request's exchanges and progress events."""

    def __init__(
        self, connection: ConnectionSettings, report: ReportProgress = ignore_progress
    ) -> None:
        import httpx

        self.connection = connection
        self.report = report
        self._http = httpx.Client(
            headers=connection.authorization(),
            timeout=connection.timeout_seconds,
            follow_redirects=False,
            verify=ssl.create_default_context(),
        )

    def __enter__(self) -> MonaiClient:
        return self

    def __exit__(
        self,
        _kind: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self._http.close()

    def send(
        self, request: WireRequest, on_response: Callable[[], None] = lambda: None
    ) -> WireResponse:
        """Exchange one request; ``on_response`` runs as soon as the status arrives."""
        import httpx

        try:
            with ExitStack() as resources:
                response = self._http.send(self._encode(request, resources), stream=True)
                resources.callback(response.close)
                on_response()
                status = response.status_code
                if status >= 300 and status not in request.tolerated:
                    failure = WireResponse(status, "", response.read())
                    raise wire.http_error(failure, self.connection)
                if request.has_body and status < 300:
                    self.report(RequestProgress(RequestPhase.RECEIVING))
                return WireResponse(
                    status, response.headers.get("Content-Type", ""), response.read()
                )
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            # Nothing was sent. The status line says what to check; the cause goes to the log.
            logger.warning("No connection to %s: %s", self.connection.endpoint, error)
            raise MonaiClientError(
                f"The server is not reachable at {self.connection.endpoint}. "
                "Check the URL and that the server is running."
            ) from error
        except httpx.TimeoutException as error:
            raise MonaiClientError(
                "The server request timed out; its outcome is unknown."
            ) from error
        except httpx.RequestError as error:
            raise MonaiClientError(
                "The server connection was lost; the request outcome is unknown: " + str(error)
            ) from error
        except OSError as error:
            raise MonaiClientError("Could not connect to the server: " + str(error)) from error

    def _encode(self, request: WireRequest, resources: ExitStack) -> httpx.Request:
        """Encode the multipart form with HTTPX and stream an upload while reporting it."""
        import httpx

        files: dict[str, Any] = {}
        if request.params is not None:
            files["params"] = (None, request.params_json, "application/json")
        if request.upload is not None:
            stream = resources.enter_context(request.upload.open("rb"))
            files["files"] = (request.upload_filename, stream, "application/octet-stream")
        encoded = self._http.build_request(
            request.method,
            self.connection.url(request.path),
            files=files or None,
            headers=request.headers,
        )
        if request.upload is None:
            return encoded
        assert isinstance(encoded.stream, httpx.SyncByteStream)
        total = int(encoded.headers.get("Content-Length", 0))
        return self._http.build_request(
            request.method,
            encoded.url,
            headers=encoded.headers,
            content=_report_upload(encoded.stream, total, self.report),
        )

    def models(self) -> dict[str, ModelDescriptor]:
        return wire.decode_models(self.send(wire.INFO))

    def create_session(self, path: Path) -> str:
        session_id = wire.decode_session(self.send(wire.create_session(path)))
        self.report(RequestProgress(RequestPhase.SESSION_READY))
        return session_id

    def session_exists(self, session_id: str) -> bool:
        return wire.session_found(self.send(wire.touch_session(session_id)))

    def delete_session(self, session_id: str) -> None:
        self.send(wire.delete_session(session_id))

    def infer(
        self,
        session_id: str,
        model: ModelDescriptor,
        parameters: dict[str, Any],
        control: InferenceControl,
    ) -> InferenceResponse:
        """Run one inference on an uploaded image.

        Once the request is submitted, a cancellation raises ``InferenceCancelled`` only after
        the server confirmed it, and ``MonaiClientError`` when it could not be confirmed.
        """
        request = wire.infer(model, session_id, parameters, control.request_id)
        lock, completed = threading.Lock(), threading.Event()
        active, submitted = True, False
        cancellation: Future[None] | None = None
        with ThreadPoolExecutor(max_workers=1) as pool:

            def cancel() -> None:
                nonlocal cancellation
                with lock:
                    if active and cancellation is None:
                        cancellation = pool.submit(self._cancel, control.request_id, completed)

            try:
                with self._progress_events(control, model.tracked) as stop_progress:
                    control.check_cancelled()
                    if model.cancellable:
                        control.on_cancel = cancel
                    control.check_cancelled()
                    submitted = True
                    self.report(
                        RequestProgress(RequestPhase.WAITING, cancellable=model.cancellable)
                    )
                    response = self.send(request, on_response=stop_progress)
                    completed.set()
                    self.report(RequestProgress(RequestPhase.READING))
                    return wire.decode_result(response)
            finally:
                with lock:
                    active = False
                    control.release()
                if cancellation is not None and submitted:
                    try:
                        cancellation.result()
                    except Exception as error:
                        raise MonaiClientError(
                            "Cancellation could not be confirmed; result discarded."
                        ) from error
                    raise InferenceCancelled("Inference cancelled.")

    def _cancel(self, request_id: str, completed: threading.Event) -> None:
        response = self.send(wire.cancel_inference(request_id))
        wire.confirm_cancelled(response, completed.is_set())

    @contextmanager
    def _progress_events(
        self, control: InferenceControl, enabled: bool
    ) -> Iterator[Callable[[], None]]:
        """Report the request's patch counts until closed; yield the close action.

        Yields once the stream connected or failed, so no early count is missed. Cancelling
        or discarding meanwhile closes it.
        """
        if not enabled:
            yield lambda: None
            return
        events = _ProgressEvents(
            self._http,
            self.connection.url(wire.progress_events(control.request_id)),
            min(wire.PROGRESS_CONNECT_TIMEOUT_SECONDS, self.connection.timeout_seconds),
            self.report,
        )
        control.on_cancel = control.on_discard = events.close
        if control.cancel_requested.is_set():
            events.close()
        events.start()
        try:
            yield events.close
        finally:
            events.close()
            events.join()


class _ProgressEvents:
    """Server-sent patch counts of one tracked request, read on a daemon thread.

    The native response stays authoritative: dropped connections reconnect, while HTTP
    errors or malformed events only end the reports. No report follows ``close``.
    """

    def __init__(
        self, http: httpx.Client, url: str, timeout: float, report: ReportProgress
    ) -> None:
        self._http, self._url, self._timeout, self._report = http, url, timeout, report
        self._stop, self._ready = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._response: httpx.Response | None = None
        self._thread = threading.Thread(target=self._run, name="monai-progress", daemon=True)

    def start(self) -> None:
        """Start reading and wait until the stream connected, failed or was closed."""
        self._thread.start()
        self._ready.wait()

    def close(self) -> None:
        with self._lock:
            self._stop.set()
        self._ready.set()
        response = self._response
        if response is not None:
            response.close()

    def join(self) -> None:
        self._thread.join(timeout=1)

    def _run(self) -> None:
        try:
            while not self._stop.is_set() and self._receive():
                if self._stop.wait(PROGRESS_RECONNECT_SECONDS):
                    return
        finally:
            self._ready.set()

    def _receive(self) -> bool:
        """Read one connection; return whether to reconnect."""
        import httpx
        from httpx_sse import SSEError, connect_sse

        try:
            with connect_sse(self._http, "GET", self._url, timeout=self._timeout) as source:
                self._response = source.response
                if self._stop.is_set() or source.response.status_code >= 300:
                    return False
                self._ready.set()
                for event in source.iter_sse():
                    if event.event == "message" and event.data:
                        if not self._publish(RequestProgress.from_counts(event.json())):
                            return False
        except (httpx.RequestError, OSError):
            return True
        except (SSEError, ValueError, TypeError):
            return False
        finally:
            self._response = None
            self._ready.set()
        return True

    def _publish(self, update: RequestProgress) -> bool:
        with self._lock:
            if self._stop.is_set():
                return False
            self._report(update)
            return True


def _report_upload(chunks: Iterable[bytes], total: int, report: ReportProgress) -> Iterator[bytes]:
    """Observe HTTPX's encoded body using its documented content-generator pattern."""
    started = updated = time.monotonic()
    completed = 0
    report(RequestProgress(RequestPhase.UPLOADING, total_bytes=total))
    for chunk in chunks:
        yield chunk
        completed += len(chunk)
        now = time.monotonic()
        if now - updated >= UPLOAD_REPORT_INTERVAL_SECONDS or completed == total:
            report(
                RequestProgress(
                    RequestPhase.UPLOADING,
                    completed_bytes=completed,
                    total_bytes=total,
                    bytes_per_second=completed / max(now - started, 0.001),
                )
            )
            updated = now
    report(RequestProgress(RequestPhase.WAITING))
