"""Native MONAI Label routes with HTTPX uploads and standard MIME response parsing."""

from __future__ import annotations

import json
import ssl
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from .contracts import (
    ConnectionSettings,
    InferenceResponse,
    ModelDescriptor,
    MonaiClientError,
    SessionInput,
    Upload,
    decode_info,
    decode_result,
    decode_session,
)
from .progress import (
    InferenceCancelled,
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
    ignore_progress,
    upload_chunks,
)

if TYPE_CHECKING:
    import httpx


def _upload_files(upload: Upload, resources: ExitStack) -> dict[str, Any]:
    files: dict[str, Any] = {}
    if upload.parameters is not None:
        files["params"] = (None, upload.parameter_json(), "application/json")
    if upload.path is not None:
        stream = resources.enter_context(upload.path.open("rb"))
        files[upload.file_field] = (upload.filename, stream, "application/octet-stream")
    return files


def _image_query(image: Path | SessionInput) -> dict[str, str]:
    return {"session_id": image.session_id} if isinstance(image, SessionInput) else {}


class MonaiClient:
    """Use native Label discovery, image sessions and inference routes."""

    def __init__(
        self, connection: ConnectionSettings, report: ReportProgress = ignore_progress
    ) -> None:
        self.connection = connection
        self.report = report
        self._transport: httpx.Client | None = None

    def _create_transport(self) -> httpx.Client:
        import httpx

        headers = {}
        if self.connection.bearer_token:
            headers["Authorization"] = f"Bearer {self.connection.bearer_token}"
        return httpx.Client(
            headers=headers,
            timeout=self.connection.timeout_seconds,
            follow_redirects=False,
            verify=ssl.create_default_context(),
        )

    def __enter__(self) -> MonaiClient:
        self._transport = self._create_transport()
        return self

    def __exit__(
        self,
        _kind: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    def _open(
        self,
        path: str,
        method: str = "GET",
        upload: Upload | None = None,
        *,
        headers: dict[str, str] | None = None,
        on_response: Callable[[], None] = lambda: None,
        expected_status: int | None = None,
    ) -> tuple[str, bytes]:
        # Browser imports the route types but never loads a socket-based client.
        import httpx

        try:
            with ExitStack() as resources:
                transport = self._transport or resources.enter_context(self._create_transport())
                files = _upload_files(upload, resources) if upload is not None else None
                request = transport.build_request(
                    method,
                    self.connection.endpoint.rstrip("/") + path,
                    files=files,
                    headers=headers,
                )
                if upload is not None and upload.path is not None:
                    assert isinstance(request.stream, httpx.SyncByteStream)
                    request = transport.build_request(
                        method,
                        request.url,
                        headers=request.headers,
                        content=upload_chunks(
                            request.stream,
                            int(request.headers.get("Content-Length", 0)),
                            self.report,
                        ),
                    )
                response = transport.send(request, stream=True)
                resources.callback(response.close)
                on_response()
                if response.status_code >= 300:
                    message = _http_error_message(response.status_code, response.read()[:8192])
                    token = self.connection.bearer_token
                    raise MonaiClientError(
                        message.replace(token, "[redacted]") if token else message,
                        status_code=response.status_code,
                    )
                if expected_status is not None and response.status_code != expected_status:
                    raise MonaiClientError(
                        f"The server returned HTTP {response.status_code} instead of {expected_status}.",
                        status_code=response.status_code,
                    )
                if upload is not None:
                    self.report(RequestProgress(RequestPhase.RECEIVING))
                return response.headers.get("Content-Type", ""), response.read()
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

    def info(self) -> dict[str, Any]:
        _content_type, body = self._open("/info/")
        return decode_info(body)

    def models(self) -> dict[str, ModelDescriptor]:
        """Read native model names and our explicit input-profile convention."""
        return {
            name: ModelDescriptor.from_info(name, values)
            for name, values in self.info()["models"].items()
        }

    def create_session(self, path: Path) -> str:
        _response_type, response = self._open(
            "/session/", "PUT", Upload(path=path, file_field="files")
        )
        session_id = decode_session(response)
        self.report(RequestProgress(RequestPhase.SESSION_READY))
        return session_id

    def session_exists(self, session_id: str) -> bool:
        try:
            self._open(f"/session/{quote(session_id, safe='')}?update_ts=true")
        except MonaiClientError as error:
            if error.status_code == 404:
                return False
            raise
        return True

    def delete_session(self, session_id: str) -> None:
        try:
            self._open(f"/session/{quote(session_id, safe='')}", "DELETE")
        except MonaiClientError as error:
            if error.status_code != 404:
                raise

    def infer(
        self,
        path: Path | SessionInput,
        model: str,
        parameters: dict[str, Any],
        *,
        control: InferenceControl | None = None,
        progress: bool = False,
        cancellable: bool = False,
    ) -> InferenceResponse:
        query = {"output": "all"}
        query.update(_image_query(path))
        route = f"/infer/{quote(model, safe='')}"
        route += "?" + urlencode(query)
        upload = Upload(None if isinstance(path, SessionInput) else path, parameters)
        control = control or InferenceControl()
        headers = {"X-Inference-Request-ID": control.request_id} if progress or cancellable else {}
        control.cancellable = cancellable
        submitted, active = False, True
        cancel_future: Future[None] | None = None
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=1) as pool:

            def cancel() -> None:
                nonlocal cancel_future
                with lock:
                    if active and cancel_future is None:
                        cancel_future = pool.submit(self.cancel_inference, control)

            try:
                with self._progress_stream(control, progress or cancellable) as stop_progress:
                    control.check_cancelled()
                    control.on_cancel = cancel if cancellable else lambda: None
                    control.check_cancelled()
                    submitted = True
                    self.report(RequestProgress(RequestPhase.WAITING, cancellable=cancellable))
                    response_type, response_body = self._open(
                        route, "POST", upload, headers=headers, on_response=stop_progress
                    )
                    control.completed = True
                    self.report(RequestProgress(RequestPhase.READING))
                    return decode_result(response_type, response_body)
            finally:
                with lock:
                    active = False
                    control.on_cancel = lambda: None
                if cancel_future is not None:
                    try:
                        cancel_future.result()
                    except Exception as error:
                        if submitted:
                            raise MonaiClientError(
                                "Cancellation could not be confirmed; result discarded."
                            ) from error
                    if submitted:
                        raise InferenceCancelled("Inference cancelled.")

    def cancel_inference(self, control: InferenceControl) -> None:
        try:
            self._open(f"/infer/requests/{control.request_id}", "DELETE", expected_status=202)
        except MonaiClientError as error:
            if error.status_code != 404 or not control.completed:
                raise

    @contextmanager
    def _progress_stream(
        self, control: InferenceControl, enabled: bool
    ) -> Iterator[Callable[[], None]]:
        """Keep optional SSE on the same HTTPX client as the native inference request."""
        if not enabled:
            yield lambda: None
            return
        import httpx
        from httpx_sse import SSEError, connect_sse

        stop, ready = threading.Event(), threading.Event()
        progress_lock = threading.RLock()
        response: httpx.Response | None = None

        def receive() -> None:
            nonlocal response
            try:
                with ExitStack() as resources:
                    transport = self._transport or resources.enter_context(self._create_transport())
                    while not stop.is_set():
                        try:
                            url = (
                                self.connection.endpoint.rstrip("/")
                                + f"/infer/requests/{control.request_id}/events"
                            )
                            with connect_sse(
                                transport,
                                "GET",
                                url,
                                timeout=min(30.0, self.connection.timeout_seconds),
                            ) as source:
                                response = source.response
                                if stop.is_set() or response.status_code >= 300:
                                    return
                                ready.set()
                                for event in source.iter_sse():
                                    with progress_lock:
                                        if stop.is_set():
                                            return
                                        if event.event == "message" and event.data:
                                            self.report(RequestProgress.from_counts(event.json()))
                        except (httpx.RequestError, OSError):
                            pass  # The final native response remains authoritative.
                        except (SSEError, ValueError, TypeError):
                            return
                        finally:
                            response = None
                            ready.set()
                        if stop.wait(1):
                            return
            finally:
                ready.set()

        def close() -> None:
            with progress_lock:
                stop.set()
            ready.set()
            active = response
            if active is not None:
                active.close()

        control.stop_progress = close
        control.on_cancel = close
        if control.cancel_requested.is_set():
            close()
        thread = threading.Thread(target=receive, name="monai-progress", daemon=True)
        thread.start()
        ready.wait()
        try:
            yield close
        finally:
            close()
            thread.join(timeout=1)
            control.stop_progress = lambda: None


def _http_error_message(status: int, body: bytes) -> str:
    detail = ""
    try:
        payload = json.loads(body)
        detail = str(payload.get("detail", "")) if isinstance(payload, dict) else ""
    except (OSError, ValueError):
        pass
    if status == 404:
        prefix = "The model is unavailable on the server (HTTP 404)"
    elif status in {401, 403}:
        prefix = f"The server rejected access (HTTP {status})"
    else:
        prefix = f"The server could not run the model (HTTP {status})"
    return f"{prefix}: {detail}" if detail else prefix
