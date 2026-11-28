"""SlicerWeb fetch transport and image session for the native Label exchanges.

Pyodide cannot open Python sockets, so requests use the browser's fetch on the asyncio
loop. The endpoint must allow this application's origin and Authorization header. Tokens
stay in memory; redirects and credential cookies are disabled.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from . import contracts as wire
from .contracts import (
    ConnectionSettings,
    InferenceResponse,
    ModelDescriptor,
    MonaiClientError,
    WireRequest,
    WireResponse,
)
from .images import InferenceRequest, InferenceResult, VolumeSnapshot, read_result
from .progress import (
    InferenceCancelled,
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)

EVENT_SOURCE = Path(__file__).parents[1] / "Resources" / "eventsource.js"
_eventsource_module: Any = None


async def _event_source():
    """Load the packaged EventSource client without a network dependency."""
    global _eventsource_module
    if _eventsource_module is None:
        from js import URL, Blob, Object
        from pyodide.code import run_js
        from pyodide.ffi import to_js

        options = to_js({"type": "text/javascript"}, dict_converter=Object.fromEntries)
        url = URL.createObjectURL(Blob.new(to_js([EVENT_SOURCE.read_text()]), options))
        try:
            _eventsource_module = await run_js("(url) => import(url)")(url)
        finally:
            URL.revokeObjectURL(url)
    return _eventsource_module


def _form_data(request: WireRequest):
    from js import Blob, FormData, Object
    from pyodide.ffi import to_js

    form = FormData.new()
    if request.params is not None:
        form.append("params", request.params_json)
    if request.upload is not None:
        data = to_js(request.upload.read_bytes())
        options = to_js({"type": "application/octet-stream"}, dict_converter=Object.fromEntries)
        form.append("files", Blob.new(to_js([data]), options), request.upload_filename)
    return form


async def fetch_models(connection: ConnectionSettings) -> dict[str, ModelDescriptor]:
    return await BrowserClient(connection).models()


class BrowserClient:
    """The fetch counterpart of ``client.MonaiClient``, with the same operations."""

    def __init__(
        self, connection: ConnectionSettings, report: ReportProgress = ignore_progress
    ) -> None:
        self.connection = connection
        self.report = report

    async def send(
        self, request: WireRequest, on_response: Callable[[], None] = lambda: None
    ) -> WireResponse:
        """Exchange one request; ``on_response`` runs as soon as the status arrives."""
        from js import AbortController
        from pyodide.http import pyfetch

        controller = AbortController.new()
        options: dict[str, Any] = {
            "method": request.method,
            "headers": {**request.headers, **self.connection.authorization()},
            "redirect": "error",
            "credentials": "omit",
            "signal": controller.signal,
        }
        if request.has_body:
            options["body"] = _form_data(request)
        try:
            async with asyncio.timeout(self.connection.timeout_seconds):
                response = await pyfetch(self.connection.url(request.path), **options)
                on_response()
                status = response.status
                if status >= 300 and status not in request.tolerated:
                    failure = WireResponse(status, "", await response.bytes())
                    raise wire.http_error(failure, self.connection)
                if request.has_body and status < 300:
                    self.report(RequestProgress(RequestPhase.RECEIVING))
                content_type = response.headers.get("content-type", "")
                return WireResponse(status, content_type, await response.bytes())
        except TimeoutError as error:
            raise MonaiClientError(
                "The server request timed out; its outcome is unknown."
            ) from error
        except MonaiClientError:
            raise
        except Exception as error:
            raise MonaiClientError(
                "The server connection was lost; the request outcome is unknown. "
                "Check the URL, HTTPS and the server's CORS policy."
            ) from error
        finally:
            controller.abort()

    async def models(self) -> dict[str, ModelDescriptor]:
        return wire.decode_models(await self.send(wire.INFO))

    async def create_session(self, path: Path) -> str:
        session_id = wire.decode_session(await self.send(wire.create_session(path)))
        self.report(RequestProgress(RequestPhase.SESSION_READY))
        return session_id

    async def session_exists(self, session_id: str) -> bool:
        return wire.session_found(await self.send(wire.touch_session(session_id)))

    async def delete_session(self, session_id: str) -> None:
        await self.send(wire.delete_session(session_id))

    async def infer(
        self,
        session_id: str,
        model: ModelDescriptor,
        parameters: dict[str, Any],
        control: InferenceControl,
    ) -> InferenceResponse:
        """Run one inference with the cancellation contract of ``MonaiClient.infer``."""
        request = wire.infer(model, session_id, parameters, control.request_id)
        completed = asyncio.Event()
        cancellation: asyncio.Task[None] | None = None

        def cancel() -> None:
            nonlocal cancellation
            if cancellation is None:
                cancellation = asyncio.create_task(self._cancel(control.request_id, completed))

        try:
            async with self._progress_events(control, model.tracked) as stop_progress:
                control.check_cancelled()
                if model.cancellable:
                    control.on_cancel = cancel
                self.report(RequestProgress(RequestPhase.WAITING, cancellable=model.cancellable))
                response = await self.send(request, on_response=stop_progress)
                completed.set()
                self.report(RequestProgress(RequestPhase.READING))
                return wire.decode_result(response)
        finally:
            control.release()
            if cancellation is not None:
                try:
                    await cancellation
                except Exception as error:
                    raise MonaiClientError(
                        "Cancellation could not be confirmed; result discarded."
                    ) from error
                raise InferenceCancelled("Inference cancelled.")

    async def _cancel(self, request_id: str, completed: asyncio.Event) -> None:
        response = await self.send(wire.cancel_inference(request_id))
        wire.confirm_cancelled(response, completed.is_set())

    @asynccontextmanager
    async def _progress_events(
        self, control: InferenceControl, enabled: bool
    ) -> AsyncIterator[Callable[[], None]]:
        """Report SSE patch counts with the packaged EventSource, as ``MonaiClient`` does."""
        if not enabled:
            yield lambda: None
            return
        try:
            module = await _event_source()
        except Exception:
            yield lambda: None
            return
        from js import Object
        from pyodide.code import run_js
        from pyodide.ffi import create_proxy, to_js

        ready = asyncio.Event()
        source = None

        def stop() -> None:
            ready.set()
            if source is not None:
                source.close()

        def update(event) -> None:
            try:
                self.report(RequestProgress.from_counts(json.loads(event.data)))
            except (ValueError, TypeError):
                stop()

        fetch = run_js("""headers => (url, init) => fetch(url, {
            ...init, headers: {...init.headers, ...headers}, credentials: 'omit', redirect: 'error'
        })""")(to_js(self.connection.authorization(), dict_converter=Object.fromEntries))
        source = module.EventSource.new(
            self.connection.url(wire.progress_events(control.request_id)),
            to_js({"fetch": fetch}, dict_converter=Object.fromEntries),
        )
        opened = create_proxy(lambda *_: ready.set())
        message = create_proxy(update)
        source.onopen, source.onerror, source.onmessage = opened, opened, message
        control.on_cancel = control.on_discard = stop
        try:
            if control.cancel_requested.is_set():
                stop()
            try:
                async with asyncio.timeout(
                    min(wire.PROGRESS_CONNECT_TIMEOUT_SECONDS, self.connection.timeout_seconds)
                ):
                    await ready.wait()
            except TimeoutError:
                stop()
            yield stop
        finally:
            stop()
            source.onopen = source.onerror = source.onmessage = None
            opened.destroy()
            message.destroy()


class BrowserSession:
    """The asyncio counterpart of ``sessions.VolumeSession``, with the same contract."""

    def __init__(self, connection: ConnectionSettings, snapshot: VolumeSnapshot) -> None:
        self.connection = connection
        self.snapshot = snapshot
        self._lock = asyncio.Lock()
        self._closed = False
        self._session_id: str | None = None
        self._uncertain = False

    def serves(self, request: InferenceRequest) -> bool:
        """Whether the request submits this snapshot object to this server."""
        return request.snapshot is self.snapshot and request.connection == self.connection

    async def infer(
        self, request: InferenceRequest, report: ReportProgress, control: InferenceControl
    ) -> InferenceResult:
        if not self.serves(request):
            raise ValueError("The image session does not hold the submitted CT on this server.")
        async with self._lock:
            self._check_open()
            control.check_cancelled()
            client = BrowserClient(self.connection, report)
            response = await self._submit(client, request, report, control)
        return read_result(request, response)

    async def _submit(
        self,
        client: BrowserClient,
        request: InferenceRequest,
        report: ReportProgress,
        control: InferenceControl,
    ) -> InferenceResponse:
        report(RequestProgress(RequestPhase.VALIDATING))
        model = request.select_model(await client.models())
        self._check_open()
        control.check_cancelled()
        control.cancellable = model.cancellable
        report(RequestProgress(RequestPhase.VALIDATING, cancellable=model.cancellable))
        report(RequestProgress(RequestPhase.CHECKING_SESSION))
        session_id = await self._ensure_upload(client, report)
        self._check_open()
        try:
            return await client.infer(session_id, model, request.parameters, control)
        except InferenceCancelled:
            raise
        except BaseException:
            self._uncertain = True
            raise

    async def _ensure_upload(self, client: BrowserClient, report: ReportProgress) -> str:
        if self._session_id is not None and await client.session_exists(self._session_id):
            report(RequestProgress(RequestPhase.SESSION_READY))
            return self._session_id
        self._session_id = None
        report(RequestProgress(RequestPhase.PREPARING))
        await asyncio.sleep(0.05)  # let the page paint before the blocking image write
        with self.snapshot.image_file() as path:
            report(RequestProgress(RequestPhase.UPLOADING))
            self._session_id = await client.create_session(path)
        self._uncertain = False
        return self._session_id

    def _check_open(self) -> None:
        if self._closed:
            raise MonaiClientError("The server image session is closed.")

    def begin_close(self) -> None:
        """Reject new requests immediately, before asynchronous cleanup is scheduled."""
        self._closed = True

    async def close(self) -> None:
        """Wait for the active request, then delete the upload unless it is uncertain."""
        self.begin_close()
        async with self._lock:
            session_id, self._session_id = self._session_id, None
            if session_id is None or self._uncertain:
                return
            await BrowserClient(self.connection.for_cleanup()).delete_session(session_id)
