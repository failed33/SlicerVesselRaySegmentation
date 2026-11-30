"""Real local HTTP multipart transport and native image-grid validation."""

import asyncio
import json
import socket
import ssl
import subprocess
import sys
import threading
import time
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from VesselRaySegmentationLib.monai import client, contracts
from VesselRaySegmentationLib.monai.images import ImageGeometry, InferenceRequest, VolumeSnapshot
from VesselRaySegmentationLib.monai.progress import (
    InferenceCancelled,
    InferenceControl,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)
from VesselRaySegmentationLib.monai.sessions import VolumeSession


def model(name="smoke-test", profile="image", *, progress=False, cancellable=False):
    return contracts.ModelDescriptor(name, name, "", (), profile, progress, cancellable)


def test_browser_and_contracts_import_without_desktop_transport_or_ui():
    modules = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from VesselRaySegmentationLib.monai import browser, contracts; "
            "assert not {'httpx', 'httpx_sse', 'qt', 'slicer', "
            "'VesselRaySegmentationLib.monai.client', "
            "'VesselRaySegmentationLib.monai.sessions'} & sys.modules.keys()",
            str(modules),
        ],
        check=True,
        timeout=10,
    )


def multipart(image: bytes, *, filename="mask.nrrd", metadata=None) -> bytes:
    return httpx.Request(
        "POST",
        "https://fixture.invalid",
        headers={"Content-Type": "multipart/form-data; boundary=monai-test-boundary"},
        files={
            "params": (None, json.dumps(metadata or {}), "application/json"),
            "image": (filename, image, "application/octet-stream"),
        },
    ).read()


def form_parts(headers, body) -> dict:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode() + body
    )
    return {
        part.get_param("name", header="content-disposition"): part for part in message.iter_parts()
    }


@pytest.fixture
def label_server():
    state = SimpleNamespace(
        requests=[],
        connections=[],
        models={"smoke-test": {"config": {"input_profile": "image"}}},
        status=200,
        delay=0.0,
        body=multipart(b"result\x00\xff", metadata={"test_only": True}),
        content_type="multipart/form-data; boundary=monai-test-boundary",
        sessions={},
        deleted_sessions=[],
        info_status=200,
        hold_sse_headers=False,
        sse_headers_started=threading.Event(),
        release_sse_headers=threading.Event(),
        silent=False,
        inference_received=threading.Event(),
        release_silence=threading.Event(),
    )

    def hold_silently(handler, *, events=False):
        """Take the request and answer nothing, as a stalled link does, until released."""
        if events:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            handler.wfile.flush()
        state.release_silence.wait(60)
        handler.close_connection = True

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            state.connections.append(self.client_address)
            state.requests.append((self.path, self.headers, b""))
            if self.path.endswith("/events") and state.silent:
                return hold_silently(self, events=True)
            if self.path.endswith("/events") and state.hold_sse_headers:
                state.sse_headers_started.set()
                state.release_sse_headers.wait(5)
                self.close_connection = True
                return
            session_id = self.path.split("/")[-1].split("?")[0]
            is_session = self.path.startswith("/session/")
            self.send_response(
                (404 if session_id not in state.sessions else 200)
                if is_session
                else state.info_status
            )
            self.send_header("Content-Type", "application/json")
            body = json.dumps({"models": state.models}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_PUT(self):
            state.connections.append(self.client_address)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append((self.path, self.headers, body))
            session_id = f"session-{len(state.sessions) + 1}"
            state.sessions[session_id] = body
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            body = json.dumps({"session_id": session_id}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self):
            if self.path.startswith("/infer/requests/") and state.silent:
                return hold_silently(self)
            session_id = self.path.split("/")[-1]
            state.deleted_sessions.append(session_id)
            state.sessions.pop(session_id, None)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            state.connections.append(self.client_address)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append((self.path, self.headers, body))
            if self.path.startswith("/infer/") and state.silent:
                state.inference_received.set()
                return hold_silently(self)
            time.sleep(state.delay)
            self.send_response(state.status)
            self.send_header("Content-Type", state.content_type)
            self.send_header("Content-Length", str(len(state.body)))
            if state.status == 302:
                self.send_header("Location", "/redirected")
            self.end_headers()
            try:
                self.wfile.write(state.body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        state.release_silence.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def infer(connection, session_id="session-1", descriptor=None, parameters=None, report=None):
    with client.MonaiClient(connection, report or ignore_progress) as transport:
        return transport.infer(
            session_id, descriptor or model(), parameters or {}, InferenceControl()
        )


@pytest.mark.parametrize(
    "filename, uploaded_filename",
    [
        ("patient-secret.nrrd", "ct.nrrd"),
        ("patient-secret.nii.gz", "ct.nii.gz"),
        ('patient-secret.n"rrd', "ct.n%22rrd"),
    ],
)
def test_session_upload_hides_the_local_filename(
    label_server, tmp_path, filename, uploaded_filename
):
    image = tmp_path / filename
    image.write_bytes(b"submitted\x00\r\n\xff")
    connection = contracts.ConnectionSettings(label_server.endpoint, 2, "private-test-token")
    with client.MonaiClient(connection) as transport:
        session_id = transport.create_session(image)
        assert transport.session_exists(session_id)
    path, headers, body = label_server.requests[-2]
    assert path == "/session/"
    assert headers["Authorization"] == "Bearer private-test-token"
    assert int(headers["Content-Length"]) == len(body)
    assert b"patient-secret" not in body
    parts = form_parts(headers, body)
    assert list(parts) == ["files"]
    assert parts["files"].get_filename() == uploaded_filename
    assert parts["files"].get_payload(decode=True) == image.read_bytes()
    assert "private-test-token" not in repr(connection)


def test_session_inference_sends_only_parameters_and_decodes_the_response(label_server):
    connection = contracts.ConnectionSettings(label_server.endpoint, 2, "private-token")
    parameters = {"polylines_zyx": [[[0.25, 1.5, 2.75], [1.75, 2.25, 3.5]]]}
    result = infer(connection, "session/1", model("model_o", "polylines"), parameters)
    path, headers, body = label_server.requests[-1]
    assert path == "/infer/model_o?output=all&session_id=session%2F1"
    assert headers["Authorization"] == "Bearer private-token"
    assert "X-Inference-Request-ID" not in headers
    parts = form_parts(headers, body)
    assert list(parts) == ["params"]
    assert json.loads(parts["params"].get_payload(decode=True)) == parameters
    assert result.image == b"result\x00\xff" and result.filename == "mask.nrrd"
    assert result.metadata == {"test_only": True}


def test_unreachable_server_names_its_url_and_logs_the_cause(caplog):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        endpoint = f"http://127.0.0.1:{unused.getsockname()[1]}"
    with pytest.raises(contracts.MonaiClientError) as failure:
        client.fetch_models(contracts.ConnectionSettings(endpoint, 2))
    # Nothing was sent, so the message neither calls the connection lost nor quotes an errno.
    assert str(failure.value) == (
        f"The server is not reachable at {endpoint}. Check the URL and that the server is running."
    )
    assert endpoint in caplog.text and "refused" in caplog.text.lower()


def test_session_deletion_is_idempotent(label_server, tmp_path):
    image = tmp_path / "ct.nrrd"
    image.write_bytes(b"ct")
    with client.MonaiClient(contracts.ConnectionSettings(label_server.endpoint, 2)) as transport:
        session_id = transport.create_session(image)
        transport.delete_session(session_id)
        assert not transport.session_exists(session_id)
        transport.delete_session(session_id)
    assert label_server.deleted_sessions == [session_id, session_id]


@pytest.mark.parametrize(
    "status, text", [(404, "unavailable"), (401, "rejected access"), (501, "Not yet implemented")]
)
def test_http_failures_are_visible_and_redact_tokens(label_server, status, text):
    label_server.status = status
    label_server.content_type = "application/json"
    label_server.body = json.dumps({"detail": "Not yet implemented private-token"}).encode()
    connection = contracts.ConnectionSettings(label_server.endpoint, 2, "private-token")
    with pytest.raises(contracts.MonaiClientError, match=text) as error:
        infer(connection)
    assert "private-token" not in str(error.value)
    assert error.value.status_code == status


def test_network_timeout_and_redirect_are_explicit(label_server):
    label_server.delay = 0.15
    with pytest.raises(contracts.MonaiClientError, match="timed out"):
        infer(contracts.ConnectionSettings(label_server.endpoint, 0.02))
    label_server.delay = 0
    label_server.status = 302
    with pytest.raises(contracts.MonaiClientError, match="HTTP 302"):
        infer(contracts.ConnectionSettings(label_server.endpoint, 2, "private-token"))
    assert not any(path == "/redirected" for path, _headers, _body in label_server.requests)


def test_https_uses_certificate_and_hostname_verification(monkeypatch):
    contexts = []
    original = httpx.Client

    def create_client(**options):
        contexts.append(options["verify"])
        options["transport"] = httpx.MockTransport(
            lambda _: httpx.Response(200, json={"models": {}})
        )
        return original(**options)

    monkeypatch.setattr(httpx, "Client", create_client)
    assert client.fetch_models(contracts.ConnectionSettings("https://example.invalid")) == {}
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED
    assert contexts[0].check_hostname is True


def test_missing_segmentation_multipart_is_rejected(label_server):
    label_server.content_type = "application/json"
    label_server.body = b'{"test_only":true}'
    with pytest.raises(contracts.MonaiClientError, match="no segmentation"):
        infer(contracts.ConnectionSettings(label_server.endpoint))


@pytest.mark.parametrize("models", [{}, {"smoke-test": {"config": {"input_profile": "polylines"}}}])
def test_unadvertised_or_changed_model_fails_before_upload(label_server, models):
    label_server.models = models
    snapshot = VolumeSnapshot.capture(np.zeros((3, 4, 5), np.float32), np.eye(4), ("id", "CT"))
    connection = contracts.ConnectionSettings(label_server.endpoint)
    request = InferenceRequest(snapshot, connection, "smoke-test", {}, "image")
    owner = VolumeSession(connection, snapshot)
    with pytest.raises(contracts.MonaiClientError, match="input requirements changed"):
        owner.infer(request, ignore_progress, InferenceControl())
    owner.close()
    assert [path for path, _headers, _body in label_server.requests] == ["/info/"]


@pytest.mark.parametrize(
    "labels,expected",
    [
        ({"background": 0, "vessel": 1}, ((0, "background"), (1, "vessel"))),
        (["background", "vessel"], ()),  # names without the values they stand for
        (None, ()),
    ],
)
def test_model_labels_keep_the_value_each_name_stands_for(labels, expected):
    info = {"labels": labels, "config": {"input_profile": "image"}}
    assert contracts.ModelDescriptor.from_info("model", info).labels == expected


@pytest.mark.parametrize("completed,total", [(2, 1), (-1, 2), (True, 2), (1, "2")])
def test_progress_contract_rejects_invalid_counts(completed, total):
    with pytest.raises(ValueError, match="progress counts"):
        RequestProgress.from_counts({"completed": completed, "total": total})


def test_early_cancel_does_not_wait_for_stalled_sse_headers(label_server):
    from concurrent.futures import ThreadPoolExecutor

    label_server.hold_sse_headers = True
    control = InferenceControl()
    tracked = model(progress=True, cancellable=True)
    connection = contracts.ConnectionSettings(label_server.endpoint, 900)
    with client.MonaiClient(connection) as transport, ThreadPoolExecutor(1) as pool:
        result = pool.submit(transport.infer, "session", tracked, {}, control)
        try:
            assert label_server.sse_headers_started.wait(2)
            control.cancel()
            with pytest.raises(InferenceCancelled):
                result.result(timeout=3)
            assert not label_server.release_sse_headers.is_set()
            assert not any(
                path.startswith("/infer/smoke-test") for path, _, _ in label_server.requests
            )
        finally:
            label_server.release_sse_headers.set()


class Host:
    """A host's scheduler: blocking work on threads, completion and ticks on ``pump``."""

    def __init__(self):
        self.running = []

    def run(self, operation, on_finished, on_tick):
        from concurrent.futures import Future

        future = Future()

        def work():
            try:
                future.set_result(operation())
            except BaseException as error:
                future.set_exception(error)

        threading.Thread(target=work, daemon=True).start()
        self.running.append((future, on_finished, on_tick))

    def pump(self):
        """One pass of the host's UI thread."""
        for item in list(self.running):
            future, on_finished, on_tick = item
            if future.done():
                self.running.remove(item)
                on_finished(future)
            else:
                on_tick()


@pytest.mark.parametrize("cancellable", [True, False])
def test_cancel_ends_when_the_server_takes_the_request_and_never_answers(label_server, cancellable):
    """A silent server neither confirms the cancel nor answers the request."""
    from VesselRaySegmentationLib.tasks import TaskController

    config = {"input_profile": "image", "cancellable": cancellable}
    label_server.models = {"smoke-test": {"config": config}}
    label_server.silent = True
    connection = contracts.ConnectionSettings(label_server.endpoint, 60)
    snapshot = VolumeSnapshot.capture(np.zeros((2, 3, 4), np.int16), np.eye(4), ("ct-id", "CT"))
    host, delivered = Host(), []
    controller = TaskController(host.run)
    controller.infer(
        InferenceRequest(snapshot, connection, "smoke-test", {}, "image"),
        delivered.append,
        delivered.append,
    )
    assert label_server.inference_received.wait(10)
    cancelled = time.monotonic()
    controller.cancel()
    while not delivered and time.monotonic() - cancelled < 20:
        host.pump()
        time.sleep(0.01)
    elapsed = time.monotonic() - cancelled
    assert [str(outcome) for outcome in delivered] == [
        "Result discarded. The server request was not cancelled."
    ]
    assert elapsed < contracts.CLEANUP_TIMEOUT_SECONDS + 2 and not controller.busy
    label_server.release_silence.set()
    while host.running and time.monotonic() - cancelled < 30:
        host.pump()
        time.sleep(0.01)
    assert not host.running and len(delivered) == 1, "The dropped request delivered later"


def test_large_upload_streams_and_closes_the_source(label_server, tmp_path, monkeypatch):
    path = tmp_path / "private-source.nrrd"
    path.write_bytes(b"ct" * (2 * 1024 * 1024))
    opened = []
    original = Path.open

    class Source:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024, "Upload attempted to buffer the complete CT"
            return self.stream.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.stream.close()

    def open_source(source, *args, **kwargs):
        stream = original(source, *args, **kwargs)
        if source == path:
            opened.append(stream)
            return Source(stream)
        return stream

    monkeypatch.setattr(Path, "open", open_source)
    with client.MonaiClient(contracts.ConnectionSettings(label_server.endpoint, 2)) as transport:
        transport.create_session(path)
    assert opened and all(stream.closed for stream in opened)
    assert len(label_server.requests[0][2]) > path.stat().st_size


def test_failed_upload_closes_the_source(label_server, tmp_path, monkeypatch):
    path = tmp_path / "ct.nrrd"
    path.write_bytes(b"submitted-ct")
    opened = []
    original = Path.open

    def open_source(source, *args, **kwargs):
        stream = original(source, *args, **kwargs)
        if source == path:
            opened.append(stream)
        return stream

    def fail(*_args, **_kwargs):
        raise httpx.ReadTimeout("offline")

    monkeypatch.setattr(Path, "open", open_source)
    monkeypatch.setattr(httpx.Client, "send", fail)
    with client.MonaiClient(contracts.ConnectionSettings(label_server.endpoint, 2)) as transport:
        with pytest.raises(contracts.MonaiClientError, match="timed out"):
            transport.create_session(path)
    assert opened and all(stream.closed for stream in opened)


def test_upload_feedback_confirms_receipt_before_inference(label_server, tmp_path):
    path = tmp_path / "ct.nrrd"
    path.write_bytes(b"ct" * 100000)
    updates = []
    connection = contracts.ConnectionSettings(label_server.endpoint, 2)
    with client.MonaiClient(connection, updates.append) as transport:
        session_id = transport.create_session(path)
        uploads = [update for update in updates if update.total_bytes]
        assert uploads[0].completed_bytes == 0
        assert uploads[-1].completed_bytes == int(label_server.requests[0][1]["Content-Length"])
        assert uploads[-1].bytes_per_second > 0
        receipt = len(updates) - 1
        assert updates[receipt].phase is RequestPhase.SESSION_READY
        transport.infer(session_id, model(), {}, InferenceControl())
    assert updates[receipt + 1].phase is RequestPhase.WAITING
    assert updates[-1].phase is RequestPhase.READING
    assert [request[0].split("?")[0] for request in label_server.requests] == [
        "/session/",
        "/infer/smoke-test",
    ]


def test_detached_snapshot_io_preserves_oblique_geometry_and_rejects_wrong_grid(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    matrix = np.array([[0, -1.1, 0, 17.3], [0.8, 0, 0, -8.6], [0, 0, 1.4, 5.2], [0, 0, 0, 1]])
    values = np.arange(120, dtype=np.uint16).reshape(4, 5, 6)
    snapshot = VolumeSnapshot.capture(values, matrix, ("id", "CT"))
    path = tmp_path / "snapshot.nrrd"
    snapshot.write_image(path)
    np.testing.assert_array_equal(snapshot.read_mask(path), values)
    image = sitk.ReadImage(str(path))
    assert image.GetSpacing() == snapshot.geometry.spacing_xyz
    assert image.GetOrigin() == snapshot.geometry.origin_lps
    assert image.GetDirection() == snapshot.geometry.direction_lps
    image.SetOrigin((100, 0, 0))
    sitk.WriteImage(image, str(path))
    with pytest.raises(ValueError, match="physical geometry differs"):
        snapshot.read_mask(path)


@pytest.mark.parametrize("outcome", ["success", "validation", "upload", "inference"])
def test_inference_reuses_and_closes_http_client(label_server, tmp_path, monkeypatch, outcome):
    snapshot = VolumeSnapshot.capture(np.ones((3, 4, 5), np.uint8), np.eye(4), ("id", "CT"))
    path = tmp_path / "result.nrrd"
    snapshot.write_image(path)
    label_server.body = multipart(path.read_bytes())
    connection = contracts.ConnectionSettings(label_server.endpoint, 2)
    owner = VolumeSession(connection, snapshot)
    request = InferenceRequest(snapshot, connection, "smoke-test", {}, "image")
    clients = []
    original_client, original_send = httpx.Client, httpx.Client.send

    def create_client(**options):
        transport = original_client(**options)
        clients.append(transport)
        return transport

    def send(transport, outgoing, **options):
        if outcome == "upload" and outgoing.method == "PUT":
            raise httpx.WriteError("upload interrupted", request=outgoing)
        return original_send(transport, outgoing, **options)

    monkeypatch.setattr(httpx, "Client", create_client)
    monkeypatch.setattr(original_client, "send", send)
    if outcome == "validation":
        label_server.models = {}
    elif outcome == "inference":
        label_server.status = 503
    try:
        if outcome == "success":
            result = owner.infer(request, ignore_progress, InferenceControl())
            np.testing.assert_array_equal(result.mask, snapshot.array)
            assert len(label_server.connections) == 3
            assert len(set(label_server.connections)) == 1
        else:
            with pytest.raises(contracts.MonaiClientError):
                owner.infer(request, ignore_progress, InferenceControl())
        assert len(clients) == 1 and clients[0].is_closed
        assert label_server.deleted_sessions == []
        if outcome == "success":
            updates = []
            owner.infer(request, updates.append, InferenceControl())
            assert len(clients) == 2 and all(transport.is_closed for transport in clients)
            assert len(set(label_server.connections[3:])) == 1
            assert sum(path == "/session/" for path, _headers, _body in label_server.requests) == 1
            assert RequestPhase.SESSION_READY in [update.phase for update in updates]
            assert all(update.total_bytes == 0 for update in updates)
    finally:
        owner.close()
    assert label_server.deleted_sessions == (["session-1"] if outcome == "success" else [])


# --- SlicerWeb transport, with fetch and EventSource mocked at the JavaScript boundary

MULTIPART = "multipart/form-data; boundary=monai-test-boundary"
WEB_CONNECTION = contracts.ConnectionSettings("http://127.0.0.1:9999/", 5, "private-token")


def reply(status, body=b"{}", content_type="application/json"):
    async def read():
        return body

    return SimpleNamespace(status=status, headers={"content-type": content_type}, bytes=read)


@pytest.fixture
def web(monkeypatch):
    """Pyodide's ``pyfetch`` and the packaged EventSource; ``respond`` answers each fetch."""
    from types import ModuleType

    from VesselRaySegmentationLib.monai import browser

    state = SimpleNamespace(requests=[], sources=[], proxies=[], aborted=0, respond=None)

    class Proxy:
        def __init__(self, function):
            self.function, self.destroyed = function, False
            state.proxies.append(self)

        def __call__(self, *args):
            return self.function(*args)

        def destroy(self):
            self.destroyed = True

    class EventSource:
        """Opens on the next loop iteration, like the browser's asynchronous connection."""

        def __init__(self, url, options):
            self.url, self.options, self.closed = url, options, 0
            self.onopen = self.onerror = self.onmessage = None
            state.sources.append(self)
            asyncio.get_running_loop().call_soon(self._open)

        @classmethod
        def new(cls, url, options):
            return cls(url, options)

        def _open(self):
            if self.onopen is not None:
                self.onopen()

        def close(self):
            self.closed += 1

        def emit(self, counts):
            listener = self.onmessage
            if not self.closed and listener is not None:
                listener(SimpleNamespace(data=json.dumps(counts)))

    class FormData:
        def __init__(self):
            self.fields = []

        @classmethod
        def new(cls):
            return cls()

        def append(self, name, value, *_filename):
            self.fields.append((name, value))

    def run_js(code):
        if "import(url)" in code:

            async def load(_url):
                return SimpleNamespace(EventSource=EventSource)

            return load
        return lambda headers: SimpleNamespace(headers=headers)

    async def pyfetch(url, **options):
        state.requests.append((options["method"], url, options))
        return await state.respond(url, options)

    def abort():
        state.aborted += 1

    modules = {
        "js": {
            "AbortController": SimpleNamespace(
                new=lambda: SimpleNamespace(signal=object(), abort=abort)
            ),
            "Object": SimpleNamespace(fromEntries=dict),
            "URL": SimpleNamespace(
                createObjectURL=lambda _blob: "blob:eventsource", revokeObjectURL=lambda _url: None
            ),
            "Blob": SimpleNamespace(new=lambda parts, _options: parts),
            "FormData": FormData,
        },
        "pyodide": {},
        "pyodide.http": {"pyfetch": pyfetch},
        "pyodide.code": {"run_js": run_js},
        "pyodide.ffi": {"create_proxy": Proxy, "to_js": lambda value, dict_converter=None: value},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        for attribute, value in attributes.items():
            monkeypatch.setattr(module, attribute, value, raising=False)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(browser, "_eventsource_module", None)
    return state


def requests_of(web, method):
    return [url for sent, url, _options in web.requests if sent == method]


def test_browser_fetch_timeout_covers_the_response_body_and_aborts(web):

    from VesselRaySegmentationLib.monai.browser import BrowserClient

    async def stalled_body():
        await asyncio.sleep(2)
        return b"unreachable"

    async def respond(_url, _options):
        return SimpleNamespace(status=200, bytes=stalled_body, headers={})

    web.respond = respond
    connection = contracts.ConnectionSettings("http://127.0.0.1:9999", 0.02)

    async def scenario():
        with pytest.raises(contracts.MonaiClientError, match="timed out"):
            await asyncio.wait_for(BrowserClient(connection).models(), timeout=0.3)

    asyncio.run(scenario())
    assert web.aborted == 1


def test_browser_fetch_reports_server_errors_like_desktop(web):

    from VesselRaySegmentationLib.monai.browser import BrowserClient

    async def respond(_url, _options):
        return reply(403, json.dumps({"detail": "denied for private-token"}).encode())

    web.respond = respond
    with pytest.raises(contracts.MonaiClientError, match="rejected access") as error:
        asyncio.run(BrowserClient(WEB_CONNECTION).models())
    assert error.value.status_code == 403 and "private-token" not in str(error.value)
    method, url, options = web.requests[0]
    assert (method, url) == ("GET", "http://127.0.0.1:9999/info/")
    assert options["headers"] == {"Authorization": "Bearer private-token"}
    assert (options["redirect"], options["credentials"]) == ("error", "omit")


def held_inference(web, cancel_status=202, failure=None):
    """Hold the inference POST until ``release``; answer cancellation with ``cancel_status``."""
    held = SimpleNamespace(posted=asyncio.Event(), release=asyncio.Event())

    async def respond(_url, options):
        if options["method"] == "DELETE":
            return reply(cancel_status)
        held.posted.set()
        await held.release.wait()
        if failure is not None:
            raise failure
        return reply(200, multipart(b"result", metadata={}), MULTIPART)

    web.respond = respond
    return held


@pytest.mark.parametrize("cancel_status", [202, 500])
def test_browser_cancellation_waits_for_server_confirmation(web, cancel_status):
    from VesselRaySegmentationLib.monai.browser import BrowserClient

    control, updates = InferenceControl(), []
    tracked = model(progress=True, cancellable=True)

    async def scenario():
        held = held_inference(web, cancel_status)
        transport = BrowserClient(WEB_CONNECTION, updates.append)
        pending = asyncio.create_task(transport.infer("session-1", tracked, {}, control))
        await held.posted.wait()
        web.sources[0].emit({"completed": 1, "total": 2})
        control.cancel()
        await asyncio.sleep(0)
        assert requests_of(web, "DELETE") and not pending.done()
        held.release.set()
        expected = (
            (InferenceCancelled, "Inference cancelled")
            if cancel_status == 202
            else (contracts.MonaiClientError, "could not be confirmed")
        )
        with pytest.raises(expected[0], match=expected[1]):
            await pending

    asyncio.run(scenario())
    _method, url, options = web.requests[0]
    assert url == "http://127.0.0.1:9999/infer/smoke-test?output=all&session_id=session-1"
    assert options["headers"]["X-Inference-Request-ID"] == control.request_id
    assert options["body"].fields == [("params", "{}")]
    assert requests_of(web, "DELETE") == [
        f"http://127.0.0.1:9999/infer/requests/{control.request_id}"
    ]
    source = web.sources[0]
    assert source.url.endswith(f"/infer/requests/{control.request_id}/events")
    assert source.options["fetch"].headers == {"Authorization": "Bearer private-token"}
    assert (1, 2) in [(u.completed, u.total) for u in updates if u.phase is RequestPhase.RUNNING]
    assert source.closed and all(proxy.destroyed for proxy in web.proxies)


def test_browser_discard_stops_progress_but_keeps_the_native_request(web):
    from VesselRaySegmentationLib.monai.browser import BrowserClient

    control, updates = InferenceControl(), []
    tracked = model(progress=True, cancellable=True)

    async def scenario():
        held = held_inference(web)
        transport = BrowserClient(WEB_CONNECTION, updates.append)
        pending = asyncio.create_task(transport.infer("session-1", tracked, {}, control))
        await held.posted.wait()
        control.discard()
        assert web.sources[0].closed, "Discarding must close the progress stream"
        held.release.set()
        return await pending

    response = asyncio.run(scenario())
    assert response.image == b"result"
    assert requests_of(web, "DELETE") == []
    assert [update.phase for update in updates][-1] is RequestPhase.READING


def test_browser_failed_inference_releases_cancel_and_discard(web):
    from VesselRaySegmentationLib.monai.browser import BrowserClient

    control = InferenceControl()
    tracked = model(progress=True, cancellable=True)

    async def scenario():
        held = held_inference(web, failure=OSError("network down"))
        pending = asyncio.create_task(
            BrowserClient(WEB_CONNECTION).infer("session-1", tracked, {}, control)
        )
        await held.posted.wait()
        held.release.set()
        with pytest.raises(contracts.MonaiClientError, match="connection was lost"):
            await pending
        closed = web.sources[0].closed
        control.discard()
        control.cancel()
        await asyncio.sleep(0)
        assert web.sources[0].closed == closed, "A settled request kept its discard action"

    asyncio.run(scenario())
    assert requests_of(web, "DELETE") == [], "A settled request kept its cancel action"
    assert all(proxy.destroyed for proxy in web.proxies)


def test_browser_cancel_ends_when_the_server_takes_the_request_and_never_answers(web):
    from VesselRaySegmentationLib.monai import browser
    from VesselRaySegmentationLib.tasks import TaskController
    from VesselRaySegmentationLib.ui.background import run_on_event_loop

    models = {"smoke-test": {"config": {"input_profile": "image", "cancellable": True}}}
    connection = contracts.ConnectionSettings("http://127.0.0.1:9999/", 60, "private-token")
    snapshot = VolumeSnapshot.capture(np.zeros((2, 3, 4), np.int16), np.eye(4), ("ct-id", "CT"))
    posted, silence = asyncio.Event(), asyncio.Event()

    async def respond(url, options):
        if options["method"] == "GET":
            return reply(200, json.dumps({"models": models}).encode())
        if options["method"] == "PUT":
            return reply(200, b'{"session_id": "session-1"}')
        posted.set()
        await silence.wait()  # Take the request and answer nothing.

    async def scenario():
        web.respond = respond
        controller = TaskController(run_on_event_loop, browser.fetch_models, browser.BrowserSession)
        outcome = asyncio.get_running_loop().create_future()
        controller.infer(
            InferenceRequest(snapshot, connection, "smoke-test", {}, "image"),
            outcome.set_result,
            outcome.set_result,
        )
        await asyncio.wait_for(posted.wait(), 10)
        cancelled = asyncio.get_running_loop().time()
        controller.cancel()
        delivered = await asyncio.wait_for(outcome, 20)
        elapsed = asyncio.get_running_loop().time() - cancelled
        assert str(delivered) == "Result discarded. The server request was not cancelled."
        assert elapsed < contracts.CLEANUP_TIMEOUT_SECONDS + 2 and not controller.busy

    asyncio.run(scenario())


# --- canonical Label endpoint


def endpoint_interpreter():
    import os

    root = Path(__file__).resolve().parents[3]
    return Path(
        os.environ.get("VRS_TEST_ENDPOINT_PYTHON", str(root / "build/backend/installed/bin/python"))
    )


@pytest.fixture
def endpoint_factory():
    import importlib.util
    from functools import partial

    root = Path(__file__).resolve().parents[3]
    interpreter = endpoint_interpreter()
    if not interpreter.is_file():
        pytest.skip("Canonical Label HTTP acceptance requires the backend service environment")
    path = root / "tests/integration/slicer/endpoint.py"
    spec = importlib.util.spec_from_file_location("workflow_test_endpoint", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return partial(module.start_endpoint, python=interpreter)


@pytest.fixture
def canonical_endpoint(endpoint_factory, tmp_path):
    with endpoint_factory(tmp_path / "label") as endpoint:
        yield endpoint


def fixture_image(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    values = np.full((8, 9, 10), -20, np.float32)
    values[1:7, 2:7, 2:8] = 250
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((17.3, -8.6, 5.2))
    image.SetSpacing((0.8, 1.1, 1.4))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    path = tmp_path / "private-source.nrrd"
    sitk.WriteImage(image, str(path))
    return path, image, values


def read_fixture_response(response, tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    path = tmp_path / response.filename
    path.write_bytes(response.image)
    image = sitk.ReadImage(str(path))
    return image, sitk.GetArrayFromImage(image)


def wait_for_inference_start(endpoint):
    deadline = time.monotonic() + 10
    while not any(event["kind"] == "inference-start" for event in endpoint.events()):
        assert time.monotonic() < deadline, "Inference did not start"
        time.sleep(0.01)


POLYLINE = {"polylines_zyx": [[[1, 3, 3], [5, 3, 3]]]}


def test_canonical_label_auth_profiles_and_cross_origin_preflight(canonical_endpoint):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    endpoint = canonical_endpoint
    connection = contracts.ConnectionSettings(endpoint.endpoint, 10, endpoint.token)
    models = client.fetch_models(connection)
    assert models["arg-fixture"].input_profile == "image"
    assert models["model-o-fixture"].input_profile == "polylines"
    for token in ("", "wrong-token"):
        with pytest.raises(contracts.MonaiClientError) as error:
            client.fetch_models(contracts.ConnectionSettings(endpoint.endpoint, 10, token))
        assert error.value.status_code == 401
    headers = {
        "Origin": "http://127.0.0.1:4173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }
    url = endpoint.endpoint + "/infer/model-o-fixture"
    with urlopen(Request(url, headers=headers, method="OPTIONS"), timeout=10) as response:
        assert response.status == 200
        assert response.headers["access-control-allow-origin"] == headers["Origin"]
        assert "authorization" in response.headers["access-control-allow-headers"].lower()
    headers["Origin"] = "http://untrusted.invalid"
    with pytest.raises(HTTPError) as error:
        urlopen(Request(url, headers=headers, method="OPTIONS"), timeout=10)
    assert error.value.code == 400
    assert "access-control-allow-origin" not in error.value.headers


def test_native_inference_stays_pending_without_endpoint_polling(endpoint_factory, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    image, _, _ = fixture_image(tmp_path)
    with endpoint_factory(tmp_path / "barrier", hold_request=1) as endpoint:
        connection = contracts.ConnectionSettings(endpoint.endpoint, 30, endpoint.token)
        with client.MonaiClient(connection) as transport, ThreadPoolExecutor(1) as pool:
            arg = transport.models()["arg-fixture"]
            session_id = transport.create_session(image)
            response = pool.submit(transport.infer, session_id, arg, {}, InferenceControl())
            try:
                wait_for_inference_start(endpoint)
                assert not response.done()
                assert not any(event["kind"] == "inference" for event in endpoint.events())
                started_at = next(
                    event["timestamp"]
                    for event in endpoint.events()
                    if event["kind"] == "inference-start"
                )
                assert not any(
                    event.get("path") == "/info/" and event["timestamp"] > started_at
                    for event in endpoint.events()
                )
                released_at = time.time()
            finally:
                endpoint.release_inference()
            assert response.result(timeout=10).image
        finishes = [event for event in endpoint.events() if event["kind"] == "inference"]
        assert finishes[0]["timestamp"] > released_at


@pytest.mark.parametrize("disconnect_once", [False, True])
def test_patch_counts_arrive_before_native_completion(
    endpoint_factory, tmp_path, monkeypatch, disconnect_once
):
    from concurrent.futures import ThreadPoolExecutor

    image, _, _ = fixture_image(tmp_path)
    observed = threading.Event()
    updates = []
    subscriptions = []

    class Disconnect(httpx.SyncByteStream):
        def __init__(self, stream):
            self.stream = stream

        def __iter__(self):
            try:
                yield next(iter(self.stream))
                raise httpx.ReadError("Fixture interrupted the progress connection")
            finally:
                self.stream.close()

    class Transport(httpx.HTTPTransport):
        def handle_request(self, request):
            response = super().handle_request(request)
            if request.url.path.endswith("/events"):
                subscriptions.append(request.url.path)
                if disconnect_once and len(subscriptions) == 1:
                    response.stream = Disconnect(response.stream)
            return response

    def report(update):
        updates.append(update)
        counts = [value for value in updates if value.phase is RequestPhase.RUNNING]
        if len(counts) >= (2 if disconnect_once else 1):
            observed.set()

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **options: original(transport=Transport(), **options)
    )
    with endpoint_factory(tmp_path / "progress", hold_request=1) as endpoint:
        connection = contracts.ConnectionSettings(endpoint.endpoint, 20, endpoint.token)
        with client.MonaiClient(connection, report) as transport, ThreadPoolExecutor(1) as pool:
            model_o = transport.models()["model-o-fixture"]
            assert model_o.progress and model_o.cancellable
            session_id = transport.create_session(image)
            response = pool.submit(
                transport.infer, session_id, model_o, POLYLINE, InferenceControl()
            )
            try:
                assert observed.wait(10), "No patch count arrived while inference was held"
                assert not response.done()
                counts = [update for update in updates if update.phase is RequestPhase.RUNNING]
                assert (counts[0].completed, counts[0].total) == (1, 2)
                if disconnect_once:
                    assert len(subscriptions) >= 2 and len(set(subscriptions)) == 1
            finally:
                endpoint.release_inference()
            assert response.result(timeout=10).image
        assert updates[-1].phase is RequestPhase.READING
        events = endpoint.events()
        paths = [event.get("path", "") for event in events]
        assert sum(path == "/infer/model-o-fixture" for path in paths) == 1
        started = next(i for i, event in enumerate(events) if event["kind"] == "inference-start")
        assert "/info/" not in paths[started:], "Progress must not poll the endpoint"


@pytest.mark.parametrize("progress", [False, True])
def test_cancellation_stops_held_native_execution(endpoint_factory, tmp_path, progress):
    from concurrent.futures import ThreadPoolExecutor

    image, _, _ = fixture_image(tmp_path)
    control = InferenceControl()
    with endpoint_factory(tmp_path / "cancel", hold_request=1) as endpoint:
        connection = contracts.ConnectionSettings(endpoint.endpoint, 20, endpoint.token)
        with client.MonaiClient(connection) as transport, ThreadPoolExecutor(1) as pool:
            tracked = model("model-o-fixture", "polylines", progress=progress, cancellable=True)
            session_id = transport.create_session(image)
            response = pool.submit(transport.infer, session_id, tracked, POLYLINE, control)
            try:
                wait_for_inference_start(endpoint)
                control.cancel()
                with pytest.raises(InferenceCancelled):
                    response.result(timeout=10)
                assert any(
                    event.get("method") == "DELETE" and event.get("status") == 202
                    for event in endpoint.events()
                )
                assert not any(event["kind"] == "inference" for event in endpoint.events())
            finally:
                endpoint.release_inference()


def test_canonical_session_arg_and_model_o_use_uploaded_ct_and_edited_polylines(
    canonical_endpoint,
    tmp_path,
):
    endpoint = canonical_endpoint
    path, image, values = fixture_image(tmp_path)
    connection = contracts.ConnectionSettings(endpoint.endpoint, 20, endpoint.token)
    with client.MonaiClient(connection) as transport:
        models = transport.models()
        session_id = transport.create_session(path)
        response = transport.infer(session_id, models["arg-fixture"], {}, InferenceControl())
        returned, mask = read_fixture_response(response, tmp_path)
        np.testing.assert_array_equal(mask, values > 0)
        assert returned.GetOrigin() == pytest.approx(image.GetOrigin())
        assert returned.GetSpacing() == pytest.approx(image.GetSpacing())
        assert returned.GetDirection() == pytest.approx(image.GetDirection())
        assert response.metadata["test_only"] is True
        first = {"polylines_zyx": [[[1.25, 3.0, 3.0], [5.75, 3.0, 3.0]]]}
        second = {"polylines_zyx": [[[1.25, 4.0, 4.0], [5.75, 4.0, 4.0]]]}
        masks = []
        for parameters in (first, second):
            response = transport.infer(
                session_id, models["model-o-fixture"], parameters, InferenceControl()
            )
            _grid, mask = read_fixture_response(response, tmp_path)
            masks.append(mask.copy())
            assert mask.any() and np.all(mask <= (values > 0))
            assert transport.session_exists(session_id)
        assert not np.array_equal(*masks), "Edited centerlines did not affect the computation"
        inference = [event for event in endpoint.events() if event["kind"] == "inference"]
        assert [event["profile"] for event in inference] == ["image", "polylines", "polylines"]
        assert [event["parameters"]["polylines_zyx"] for event in inference[1:]] == [
            first["polylines_zyx"],
            second["polylines_zyx"],
        ]
        requests = [event for event in endpoint.events() if event["kind"] == "http"]
        assert sum(event["method"] == "PUT" for event in requests) == 1
        transport.delete_session(session_id)
        assert not transport.session_exists(session_id)


def test_canonical_model_profile_guard_precedes_upload(canonical_endpoint):
    endpoint = canonical_endpoint
    snapshot = VolumeSnapshot.capture(np.ones((3, 4, 5), np.float32), np.eye(4), ("id", "CT"))
    connection = contracts.ConnectionSettings(endpoint.endpoint, 10, endpoint.token)
    request = InferenceRequest(snapshot, connection, "model-o-fixture", {}, "image")
    owner = VolumeSession(connection, snapshot)
    with pytest.raises(contracts.MonaiClientError, match="input requirements changed"):
        owner.infer(request, ignore_progress, InferenceControl())
    owner.close()
    assert not any(event.get("method") == "PUT" for event in endpoint.events())
    assert not any(event["kind"] == "inference" for event in endpoint.events())


def test_canonical_invalid_polyline_does_not_execute(canonical_endpoint, tmp_path):
    endpoint = canonical_endpoint
    path, _image, _values = fixture_image(tmp_path)
    connection = contracts.ConnectionSettings(endpoint.endpoint, 10, endpoint.token)
    with client.MonaiClient(connection) as transport:
        model_o = transport.models()["model-o-fixture"]
        session_id = transport.create_session(path)
        with pytest.raises(contracts.MonaiClientError) as error:
            transport.infer(session_id, model_o, {"polylines_zyx": []}, InferenceControl())
    assert error.value.status_code in (400, 422)
    assert not any(event["kind"] == "inference" for event in endpoint.events())


def test_native_session_owner_reuses_real_upload_and_deletes_after_success(
    canonical_endpoint, tmp_path
):
    _path, image, values = fixture_image(tmp_path)
    geometry = ImageGeometry(
        values.shape, image.GetSpacing(), image.GetOrigin(), image.GetDirection()
    )
    snapshot = VolumeSnapshot.capture(values, geometry.ijk_to_ras(), ("id", "CT"))
    endpoint = canonical_endpoint
    connection = contracts.ConnectionSettings(endpoint.endpoint, 10, endpoint.token)
    owner = VolumeSession(connection, snapshot)
    request = InferenceRequest(snapshot, connection, "arg-fixture", {}, "image")
    for _ in range(2):
        result = owner.infer(request, ignore_progress, InferenceControl())
        np.testing.assert_array_equal(result.mask, values > 0)
        assert result.metadata["test_only"] is True
    owner.close()
    requests = [event for event in canonical_endpoint.events() if event["kind"] == "http"]
    sessions = [event for event in requests if event["path"].startswith("/session/")]
    assert [(event["method"], event["status"]) for event in sessions] == [
        ("PUT", 200),
        ("GET", 200),
        ("DELETE", 200),
    ]
    assert len({event["path"] for event in sessions[1:]}) == 1


def test_endpoint_service_interpreter_ignores_embedded_slicer_python_environment(
    canonical_endpoint,
    tmp_path,
    monkeypatch,
):
    module = sys.modules["workflow_test_endpoint"]
    interpreter = endpoint_interpreter()
    for name, value in {
        "PYTHONHOME": "/Applications/Slicer.app/Contents",
        "PYTHONEXECUTABLE": "/Applications/Slicer.app/Contents/bin/PythonSlicer",
        "__PYVENV_LAUNCHER__": "/Applications/Slicer.app/Contents/bin/PythonSlicer",
        "_PYTHON_SYSCONFIGDATA_NAME": "_missing_slicer_sysconfigdata",
        "PYTHONPLATLIBDIR": "missing-slicer-stdlib",
        "DYLD_LIBRARY_PATH": "/Applications/Slicer.app/Contents/lib",
        "LD_LIBRARY_PATH": "/Applications/Slicer.app/Contents/lib",
        "PYTHONPATH": "/invalid-inherited-slicer-pythonpath",
    }.items():
        monkeypatch.setenv(name, value)
    with module.start_endpoint(tmp_path / "isolated", python=interpreter) as endpoint:
        models = client.fetch_models(
            contracts.ConnectionSettings(endpoint.endpoint, 10, endpoint.token)
        )
        assert models["arg-fixture"].input_profile == "image"
        assert models["model-o-fixture"].input_profile == "polylines"
