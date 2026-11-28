"""Image session reuse, expiry and completion ownership on desktop and in the browser."""

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from VesselRaySegmentationLib.monai import browser, sessions
from VesselRaySegmentationLib.monai.contracts import (
    ConnectionSettings,
    InferenceResponse,
    ModelDescriptor,
    MonaiClientError,
)
from VesselRaySegmentationLib.monai.images import InferenceRequest, VolumeSnapshot
from VesselRaySegmentationLib.monai.progress import (
    InferenceCancelled,
    InferenceControl,
    ignore_progress,
)

MODEL = ModelDescriptor("model", "Model", "", (), "image")


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A fake native server behind both transports; ``infer`` may block or raise."""
    snapshot = VolumeSnapshot.capture(np.zeros((2, 3, 4), np.uint8), np.eye(4), ("ct-id", "CT"))
    result, misplaced = tmp_path / "mask.nrrd", tmp_path / "misplaced.nrrd"
    snapshot.write_image(result)
    shifted = np.eye(4)
    shifted[0, 3] = 5.0
    VolumeSnapshot.capture(snapshot.array, shifted, ("other", "Other")).write_image(misplaced)
    state = SimpleNamespace(
        snapshot=snapshot,
        uploads=0,
        writes=0,
        current=None,
        deleted=[],
        inferred=[],
        lookup_error=None,
        outcome=None,
        models={MODEL.name: MODEL},
        image=result.read_bytes(),
        responses={"valid": result.read_bytes(), "misplaced": misplaced.read_bytes()},
    )

    def write_image(_snapshot, path):
        state.writes += 1
        path.write_bytes(b"captured-ct")

    def upload(path):
        assert path.read_bytes() == b"captured-ct"
        state.uploads += 1
        state.current = f"session-{state.uploads}"
        return state.current

    def lookup(session_id):
        if state.lookup_error is not None:
            raise state.lookup_error
        return session_id == state.current

    def respond(session_id):
        state.inferred.append(session_id)
        if state.outcome is not None:
            state.outcome()
        return InferenceResponse(state.image, "mask.nrrd", {})

    class Client:
        def __init__(self, connection, report=ignore_progress):
            self.connection = connection

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def models(self):
            return state.models

        def create_session(self, path):
            return upload(path)

        def session_exists(self, session_id):
            return lookup(session_id)

        def delete_session(self, session_id):
            state.deleted.append(session_id)

        def infer(self, session_id, model, parameters, control):
            return respond(session_id)

    class BrowserClient:
        def __init__(self, connection, report=ignore_progress):
            self.connection = connection

        async def models(self):
            await asyncio.sleep(0)
            return state.models

        async def create_session(self, path):
            await asyncio.sleep(0)
            return upload(path)

        async def session_exists(self, session_id):
            return lookup(session_id)

        async def delete_session(self, session_id):
            state.deleted.append(session_id)

        async def infer(self, session_id, model, parameters, control):
            if state.outcome is not None:
                await state.outcome()
            state.inferred.append(session_id)
            return InferenceResponse(state.image, "mask.nrrd", {})

    monkeypatch.setattr(sessions, "MonaiClient", Client)
    monkeypatch.setattr(browser, "BrowserClient", BrowserClient)
    monkeypatch.setattr(VolumeSnapshot, "write_image", write_image)
    state.request = InferenceRequest(snapshot, ConnectionSettings(), MODEL.name, {}, "image")
    state.owner = sessions.VolumeSession(ConnectionSettings(), snapshot)
    return state


def run(server, owner=None):
    return (owner or server.owner).infer(server.request, ignore_progress, InferenceControl())


def fail_with(error):
    def outcome():
        raise error

    return outcome


def test_unchanged_volume_is_serialized_and_uploaded_once(server):
    for _ in range(3):
        result = run(server)
        np.testing.assert_array_equal(result.mask, server.snapshot.array)
    assert server.uploads == server.writes == 1
    assert server.inferred == ["session-1"] * 3
    server.owner.close()
    server.owner.close()
    assert server.deleted == ["session-1"]


def test_session_refuses_another_snapshot_or_server(server):
    other = VolumeSnapshot.capture(np.zeros((2, 3, 4), np.uint8), np.eye(4), ("ct-id", "CT"))
    for request in (
        InferenceRequest(other, ConnectionSettings(), MODEL.name, {}, "image"),
        InferenceRequest(
            server.snapshot, ConnectionSettings("http://other:8000"), MODEL.name, {}, "image"
        ),
    ):
        with pytest.raises(ValueError, match="does not hold the submitted CT"):
            server.owner.infer(request, ignore_progress, InferenceControl())
    assert server.uploads == 0


def test_changed_model_requirements_fail_before_upload(server):
    server.models = {MODEL.name: ModelDescriptor("model", "Model", "", (), "polylines")}
    with pytest.raises(MonaiClientError, match="input requirements changed"):
        run(server)
    assert server.uploads == 0 and server.inferred == []


def test_expired_session_reuploads_original_snapshot(server):
    run(server)
    server.current = None
    run(server)
    assert server.inferred == ["session-1", "session-2"]
    assert server.uploads == server.writes == 2


def test_begin_close_rejects_new_requests_before_cleanup_is_scheduled(server):
    run(server)
    server.owner.begin_close()
    assert server.deleted == []
    with pytest.raises(MonaiClientError, match="closed"):
        run(server)
    server.owner.close()
    assert server.deleted == ["session-1"]


def test_access_failure_does_not_reupload_or_hide_the_error(server):
    run(server)
    server.lookup_error = MonaiClientError("Access denied", status_code=403)
    with pytest.raises(MonaiClientError, match="Access denied"):
        run(server)
    assert server.uploads == 1 and server.inferred == ["session-1"]


@pytest.mark.parametrize(
    "error",
    [MonaiClientError("Request timed out"), ValueError("Bad preview")]
    + [MonaiClientError("Gateway failure", status_code=status) for status in (502, 503, 504)],
)
def test_uncertain_remote_completion_leaves_upload_to_native_expiry(server, error):
    server.outcome = fail_with(error)
    with pytest.raises(type(error), match=str(error)):
        run(server)
    server.owner.close()
    assert server.deleted == []


def test_later_success_does_not_certify_an_earlier_failed_request_completed(server):
    server.outcome = fail_with(MonaiClientError("Gateway failure", status_code=504))
    with pytest.raises(MonaiClientError, match="Gateway failure"):
        run(server)
    server.outcome = None
    run(server)
    server.owner.close()
    assert server.uploads == 1 and server.deleted == []


@pytest.mark.parametrize("earlier_unknown", [False, True])
def test_only_confirmed_cancellation_releases_current_uncertainty(server, earlier_unknown):
    if earlier_unknown:
        server.outcome = fail_with(MonaiClientError("Gateway failure", status_code=504))
        with pytest.raises(MonaiClientError):
            run(server)
    server.outcome = fail_with(InferenceCancelled("Inference cancelled"))
    with pytest.raises(InferenceCancelled):
        run(server)
    server.owner.close()
    assert server.deleted == ([] if earlier_unknown else ["session-1"])


def test_unconfirmed_cancellation_leaves_session_to_expiry(server):
    server.outcome = fail_with(MonaiClientError("Inference cancelled", status_code=409))
    with pytest.raises(MonaiClientError):
        run(server)
    server.owner.close()
    assert server.deleted == []


def test_recreated_session_has_independent_completion_ownership(server):
    server.outcome = fail_with(MonaiClientError("Gateway failure", status_code=504))
    with pytest.raises(MonaiClientError, match="Gateway failure"):
        run(server)
    server.outcome, server.current = None, None
    run(server)
    server.owner.close()
    assert server.inferred == ["session-1", "session-2"] and server.deleted == ["session-2"]


UNREADABLE_RESULTS = [
    pytest.param(b"not an image", RuntimeError, "Unable to determine ImageIO", id="unreadable"),
    pytest.param("misplaced", ValueError, "physical geometry differs", id="other-grid"),
]


def _returned(server, image):
    return server.responses.get(image, image)


@pytest.mark.parametrize("image, error, message", UNREADABLE_RESULTS)
def test_unreadable_result_of_a_completed_inference_still_deletes_the_upload(
    server, image, error, message
):
    """The server finished the request, so only the result is lost, not the session."""
    server.image = _returned(server, image)
    with pytest.raises(error, match=message):
        run(server)
    server.owner.close()
    assert server.inferred == ["session-1"] and server.deleted == ["session-1"]


def test_lookup_failure_does_not_make_an_unused_session_uncertain(server):
    run(server)
    server.lookup_error = MonaiClientError("Gateway failure", status_code=504)
    with pytest.raises(MonaiClientError, match="Gateway failure"):
        run(server)
    server.owner.close()
    assert server.deleted == ["session-1"]


def _in_thread(server):
    """Run one request on a worker thread and record its outcome."""
    outcome = SimpleNamespace(results=[], errors=[])

    def target():
        try:
            outcome.results.append(run(server))
        except MonaiClientError as error:
            outcome.errors.append(str(error))

    outcome.thread = threading.Thread(target=target)
    outcome.thread.start()
    return outcome


def test_close_during_upload_does_not_start_inference(server, monkeypatch):
    uploading, release = threading.Event(), threading.Event()
    upload = sessions.MonaiClient.create_session

    def blocked_upload(client, path):
        uploading.set()
        assert release.wait(2)
        return upload(client, path)

    monkeypatch.setattr(sessions.MonaiClient, "create_session", blocked_upload)
    request = _in_thread(server)
    assert uploading.wait(2)
    server.owner.begin_close()
    cleanup = threading.Thread(target=server.owner.close)
    cleanup.start()
    assert server.deleted == []
    release.set()
    for thread in (request.thread, cleanup):
        thread.join(2)
        assert not thread.is_alive()
    assert request.errors == ["The server image session is closed."]
    assert server.inferred == [] and server.deleted == ["session-1"]


def test_close_rejects_a_request_waiting_for_the_active_session(server):
    active, release = threading.Event(), threading.Event()

    def hold():
        active.set()
        assert release.wait(2)

    server.outcome = hold
    first = _in_thread(server)
    assert active.wait(2)
    server.outcome = None
    waiting = _in_thread(server)
    server.owner.begin_close()
    cleanup = threading.Thread(target=server.owner.close)
    cleanup.start()
    assert server.deleted == []
    release.set()
    for thread in (first.thread, waiting.thread, cleanup):
        thread.join(2)
        assert not thread.is_alive()
    assert len(first.results) == 1
    assert waiting.errors == ["The server image session is closed."]
    assert server.uploads == 1 and server.deleted == ["session-1"]


def test_close_waits_for_active_request_before_deleting(server):
    entered, release = threading.Event(), threading.Event()

    def hold():
        entered.set()
        assert release.wait(2)

    server.outcome = hold
    request = _in_thread(server)
    assert entered.wait(2)
    cleanup = threading.Thread(target=server.owner.close)
    cleanup.start()
    assert server.deleted == []
    release.set()
    for thread in (request.thread, cleanup):
        thread.join(2)
        assert not thread.is_alive()
    assert server.deleted == ["session-1"]
    with pytest.raises(MonaiClientError, match="closed"):
        run(server)


def test_browser_session_reuses_the_upload_and_deletes_it_on_close(server):
    async def scenario():
        owner = browser.BrowserSession(ConnectionSettings(), server.snapshot)
        for _ in range(2):
            result = await owner.infer(server.request, ignore_progress, InferenceControl())
            np.testing.assert_array_equal(result.mask, server.snapshot.array)
        await owner.close()

    asyncio.run(scenario())
    assert server.uploads == 1 and server.inferred == ["session-1"] * 2
    assert server.deleted == ["session-1"]


@pytest.mark.parametrize("image, error, message", UNREADABLE_RESULTS)
def test_browser_unreadable_result_of_a_completed_inference_still_deletes_the_upload(
    server, image, error, message
):
    server.image = _returned(server, image)

    async def scenario():
        owner = browser.BrowserSession(ConnectionSettings(), server.snapshot)
        with pytest.raises(error, match=message):
            await owner.infer(server.request, ignore_progress, InferenceControl())
        await owner.close()

    asyncio.run(scenario())
    assert server.inferred == ["session-1"] and server.deleted == ["session-1"]


def test_browser_close_waits_for_confirmed_cancellation(server):
    async def scenario():
        owner = browser.BrowserSession(ConnectionSettings(), server.snapshot)
        started, release = asyncio.Event(), asyncio.Event()

        async def cancelled():
            started.set()
            await release.wait()
            raise InferenceCancelled("Inference cancelled")

        server.outcome = cancelled
        pending = asyncio.create_task(
            owner.infer(server.request, ignore_progress, InferenceControl())
        )
        await started.wait()
        closing = asyncio.create_task(owner.close())
        await asyncio.sleep(0)
        assert server.deleted == []
        release.set()
        with pytest.raises(InferenceCancelled):
            await pending
        await closing

    asyncio.run(scenario())
    assert server.deleted == ["session-1"]


@pytest.mark.parametrize("stage", ["models", "upload"])
def test_browser_close_during_discovery_or_upload_prevents_inference(server, monkeypatch, stage):
    async def scenario():
        owner = browser.BrowserSession(ConnectionSettings(), server.snapshot)
        started, release = asyncio.Event(), asyncio.Event()
        held = "models" if stage == "models" else "create_session"
        original = getattr(browser.BrowserClient, held)

        async def hold(client, *args):
            started.set()
            await release.wait()
            return await original(client, *args)

        monkeypatch.setattr(browser.BrowserClient, held, hold)
        pending = asyncio.create_task(
            owner.infer(server.request, ignore_progress, InferenceControl())
        )
        await started.wait()
        closing = asyncio.create_task(owner.close())
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(MonaiClientError, match="session is closed"):
            await pending
        await closing

    asyncio.run(scenario())
    assert server.inferred == []
    assert server.deleted == ([] if stage == "models" else ["session-1"])
