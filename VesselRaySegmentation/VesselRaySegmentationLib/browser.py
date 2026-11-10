"""Browser fetch transport for the same native MONAI Label routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from .monai.contracts import (
    ConnectionSettings,
    InferenceRequest,
    InferenceResponse,
    InferenceResult,
    ModelDescriptor,
    MonaiClientError,
    SessionInput,
    Upload,
    decode_info,
    decode_result,
    decode_session,
)
from .monai.images import VolumeSnapshot, read_result
from .monai.progress import (
    InferenceCancelled,
    InferenceControl,
    ReportProgress,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)

_eventsource_module: Any = None


async def _event_source():
    """Load the packaged EventSource client without a network dependency."""
    global _eventsource_module
    if _eventsource_module is None:
        from js import URL, Blob, Object
        from pyodide.code import run_js
        from pyodide.ffi import to_js

        source = (Path(__file__).parent / "Resources" / "eventsource.js").read_text()
        options = to_js({"type": "text/javascript"}, dict_converter=Object.fromEntries)
        url = URL.createObjectURL(Blob.new(to_js([source]), options))
        try:
            _eventsource_module = await run_js("(url) => import(url)")(url)
        finally:
            URL.revokeObjectURL(url)
    return _eventsource_module


def open_panel(name: str) -> None:
    """Built-in web panels have no Python module-manager entry."""
    from slicerweb import host

    host.emit("select-module", {"name": name})


def mask_token_input(widget):
    """SlicerWeb's Qt shim currently ignores QLineEdit.setEchoMode."""
    from js import MutationObserver, Object
    from pyodide.ffi import create_proxy, to_js

    element = widget.element()

    def mask(*_args):
        field = element.querySelector("input")
        if field is not None:
            field.type = "password"
            field.autocomplete = "off"

    callback = create_proxy(mask)
    observer = MutationObserver.new(callback)
    observer.observe(
        element, to_js({"childList": True, "subtree": True}, dict_converter=Object.fromEntries)
    )
    mask()
    return observer, callback


def _form_data(upload: Upload):
    from js import Blob, FormData, Object
    from pyodide.ffi import to_js

    form = FormData.new()
    if upload.parameters is not None:
        form.append("params", upload.parameter_json())
    if upload.path is not None:
        data = to_js(upload.path.read_bytes())
        options = to_js({"type": "application/octet-stream"}, dict_converter=Object.fromEntries)
        form.append(upload.file_field, Blob.new(to_js([data]), options), upload.filename)
    return form


class BrowserClient:
    """Use fetch, because Pyodide cannot open Python sockets.

    The endpoint must allow this application's origin and Authorization header.
    Tokens are passed only in memory; redirects and credential cookies are disabled.
    """

    def __init__(self, connection: ConnectionSettings) -> None:
        self.connection = connection
        self.report: ReportProgress = ignore_progress

    async def _open(
        self,
        path: str,
        method: str = "GET",
        upload: Upload | None = None,
        *,
        headers: dict[str, str] | None = None,
        on_response: Callable[[], None] = lambda: None,
        expected_status: int | None = None,
    ) -> tuple[str, bytes]:
        from js import AbortController
        from pyodide.http import pyfetch

        headers = dict(headers or {})
        options: dict[str, Any] = {"method": method, "redirect": "error", "credentials": "omit"}
        if self.connection.bearer_token:
            headers["Authorization"] = f"Bearer {self.connection.bearer_token}"
        if upload is not None:
            options["body"] = _form_data(upload)
        controller = AbortController.new()
        options.update(headers=headers, signal=controller.signal)

        try:
            async with asyncio.timeout(self.connection.timeout_seconds):
                response = await pyfetch(self.connection.endpoint.rstrip("/") + path, **options)
                on_response()
                if not response.ok:
                    raise MonaiClientError(
                        f"The server request failed (HTTP {response.status}).",
                        status_code=response.status,
                    )
                if expected_status is not None and response.status != expected_status:
                    raise MonaiClientError(
                        f"The server returned HTTP {response.status} instead of {expected_status}.",
                        status_code=response.status,
                    )
                if upload is not None:
                    self.report(RequestProgress(RequestPhase.RECEIVING))
                return response.headers.get("content-type", ""), await response.bytes()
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

    async def infer(
        self,
        image: SessionInput,
        model: str,
        parameters: dict[str, Any],
        *,
        control: InferenceControl | None = None,
        progress: bool = False,
        cancellable: bool = False,
    ) -> InferenceResponse:
        route = f"/infer/{quote(model, safe='')}?output=all&session_id=" + quote(
            image.session_id, safe=""
        )
        control = control or InferenceControl()
        headers = {"X-Inference-Request-ID": control.request_id} if progress or cancellable else {}
        control.cancellable = cancellable
        submitted = False
        cancel_task = None

        def cancel():
            nonlocal cancel_task
            if cancel_task is None:
                cancel_task = asyncio.create_task(self.cancel_inference(control))

        try:
            async with self._progress_stream(control, progress or cancellable) as stop_progress:
                control.check_cancelled()
                control.on_cancel = cancel if cancellable else lambda: None
                control.check_cancelled()
                submitted = True
                self.report(RequestProgress(RequestPhase.WAITING, cancellable=cancellable))
                kind, body = await self._open(
                    route,
                    "POST",
                    Upload(parameters=parameters),
                    headers=headers,
                    on_response=stop_progress,
                )
                control.completed = True
                return decode_result(kind, body)
        finally:
            control.on_cancel = lambda: None
            if cancel_task is not None:
                try:
                    await cancel_task
                except Exception as error:
                    if submitted:
                        raise MonaiClientError(
                            "Cancellation could not be confirmed; result discarded."
                        ) from error
                if submitted:
                    raise InferenceCancelled("Inference cancelled.")

    async def cancel_inference(self, control: InferenceControl) -> None:
        try:
            await self._open(f"/infer/requests/{control.request_id}", "DELETE", expected_status=202)
        except MonaiClientError as error:
            if error.status_code != 404 or not control.completed:
                raise

    @asynccontextmanager
    async def _progress_stream(self, control: InferenceControl, enabled: bool):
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

        def stop():
            ready.set()
            if source is not None:
                source.close()

        def update(event):
            try:
                self.report(RequestProgress.from_counts(json.loads(event.data)))
            except (ValueError, TypeError):
                stop()

        headers = (
            {"Authorization": f"Bearer {self.connection.bearer_token}"}
            if self.connection.bearer_token
            else {}
        )
        fetch = run_js("""headers => (url, init) => fetch(url, {
            ...init, headers: {...init.headers, ...headers}, credentials: 'omit', redirect: 'error'
        })""")(to_js(headers, dict_converter=Object.fromEntries))
        source = module.EventSource.new(
            self.connection.endpoint.rstrip("/") + f"/infer/requests/{control.request_id}/events",
            to_js({"fetch": fetch}, dict_converter=Object.fromEntries),
        )
        opened = create_proxy(lambda *_: ready.set())
        message = create_proxy(update)
        source.onopen, source.onerror, source.onmessage = opened, opened, message
        control.stop_progress = stop
        control.on_cancel = stop
        try:
            if control.cancel_requested.is_set():
                stop()
            try:
                async with asyncio.timeout(min(30.0, self.connection.timeout_seconds)):
                    await ready.wait()
            except TimeoutError:
                stop()
            yield stop
        finally:
            stop()
            source.onopen = source.onerror = source.onmessage = None
            opened.destroy()
            message.destroy()
            control.stop_progress = lambda: None

    async def info(self) -> dict[str, Any]:
        _content_type, body = await self._open("/info/")
        return decode_info(body)

    async def models(self) -> dict[str, ModelDescriptor]:
        info = await self.info()
        return {
            name: ModelDescriptor.from_info(name, value) for name, value in info["models"].items()
        }

    async def create_session(self, path: Path) -> str:
        _kind, body = await self._open("/session/", "PUT", Upload(path=path, file_field="files"))
        session_id = decode_session(body)
        self.report(RequestProgress(RequestPhase.SESSION_READY))
        return session_id

    async def session_exists(self, session_id: str) -> bool:
        try:
            await self._open(f"/session/{quote(session_id, safe='')}?update_ts=true")
        except MonaiClientError as error:
            if error.status_code == 404:
                return False
            raise
        return True

    async def delete_session(self, session_id: str) -> None:
        try:
            await self._open(f"/session/{quote(session_id, safe='')}", "DELETE")
        except MonaiClientError as error:
            if error.status_code != 404:
                raise


class BrowserSession:
    """Retain one immutable upload until all active requests have finished."""

    def __init__(self, connection: ConnectionSettings, snapshot: VolumeSnapshot) -> None:
        self.client = BrowserClient(connection)
        self.snapshot = snapshot
        self.session_id: str | None = None
        self.uncertain = False
        self.closed = False
        self.lock = asyncio.Lock()

    async def _ensure_session(self) -> str:
        if self.session_id is not None and await self.client.session_exists(self.session_id):
            self.client.report(RequestProgress(RequestPhase.SESSION_READY))
            return self.session_id
        self.session_id = None
        with TemporaryDirectory(prefix="vessel-upload-") as temporary:
            path = Path(temporary) / "ct.nrrd"
            self.client.report(RequestProgress(RequestPhase.PREPARING))
            await asyncio.sleep(0.05)
            self.snapshot.write_image(path)
            self.client.report(RequestProgress(RequestPhase.UPLOADING))
            self.session_id = await self.client.create_session(path)
        self.uncertain = False
        return self.session_id

    async def infer(
        self,
        request: InferenceRequest,
        report: ReportProgress = ignore_progress,
        control: InferenceControl | None = None,
    ) -> InferenceResult:
        control = control or InferenceControl()
        async with self.lock:
            self.client.report = report
            control.check_cancelled()
            if self.closed:
                raise MonaiClientError("The server image session is closed.")
            report(RequestProgress(RequestPhase.VALIDATING))
            models = await self.client.models()
            model = models.get(request.model)
            if model is None or model.input_profile != request.input_profile:
                raise MonaiClientError("Model input requirements changed; refresh models.")
            if self.closed:
                raise MonaiClientError("The server image session is closed.")
            control.check_cancelled()
            control.cancellable = model.cancellable
            report(RequestProgress(RequestPhase.VALIDATING, cancellable=model.cancellable))
            report(RequestProgress(RequestPhase.CHECKING_SESSION))
            session_id = await self._ensure_session()
            if self.closed:
                raise MonaiClientError("The server image session is closed.")
            try:
                report(RequestProgress(RequestPhase.WAITING))
                response = await self.client.infer(
                    SessionInput(session_id),
                    request.model,
                    request.parameters,
                    control=control,
                    progress=model.progress,
                    cancellable=model.cancellable,
                )
                report(RequestProgress(RequestPhase.READING))
                with TemporaryDirectory(prefix="vessel-result-") as temporary:
                    return read_result(request, response, Path(temporary))
            except InferenceCancelled:
                raise
            except BaseException:
                self.uncertain = True
                raise

    def begin_close(self) -> None:
        """Reject new work before asynchronous cleanup is scheduled."""
        self.closed = True

    async def aclose(self) -> None:
        self.begin_close()
        async with self.lock:
            session_id, self.session_id = self.session_id, None
            if session_id and not self.uncertain:
                try:
                    await self.client.delete_session(session_id)
                except MonaiClientError:
                    pass  # Native expiry owns cleanup if the endpoint is unavailable.
