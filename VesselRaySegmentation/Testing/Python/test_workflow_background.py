"""Desktop scheduling owns GIL yielding; the controller owns sessions and outlives its panel."""

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from VesselRaySegmentationLib.monai.contracts import ConnectionSettings
from VesselRaySegmentationLib.monai.images import InferenceRequest, VolumeSnapshot
from VesselRaySegmentationLib.monai.progress import (
    InferenceCancelled,
    RequestPhase,
    RequestProgress,
)
from VesselRaySegmentationLib.tasks import TaskController
from VesselRaySegmentationLib.ui import background


@pytest.fixture
def inference_request():
    snapshot = VolumeSnapshot.capture(np.zeros((2, 3, 4)), np.eye(4), ("ct-id", "CT"))
    return InferenceRequest(snapshot, ConnectionSettings(), "fixture", {}, "image")


@pytest.fixture
def sessions(monkeypatch):
    """An image session to inject; ``work`` runs as each request's inference."""
    created = []

    class Session:
        work = staticmethod(lambda session, request, report, control: session)

        def __init__(self, connection, snapshot):
            self.connection, self.snapshot = connection, snapshot
            self.closing = self.closed = False
            created.append(self)

        def serves(self, request):
            return request.snapshot is self.snapshot and request.connection == self.connection

        def infer(self, request, report, control):
            assert not self.closing, "A released session accepted another request"
            return Session.work(self, request, report, control)

        def begin_close(self):
            self.closing = True

        def close(self):
            self.closed = True

    return SimpleNamespace(type=Session, created=created)


@pytest.fixture
def timers(monkeypatch):
    application = object()
    workers = []

    class Timers(list):
        def join_workers(self):
            for worker in workers:
                if worker.ident is None:
                    continue  # never started
                worker.join(2)
                assert not worker.is_alive()

    timers = Timers()

    class Worker(threading.Thread):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            workers.append(self)

    monkeypatch.setattr(background, "threading", SimpleNamespace(Thread=Worker))

    class Timer:
        def __init__(self, parent):
            assert parent is application
            self.active = False
            self.deleted = False
            self.callback = None
            timers.append(self)

        def setInterval(self, interval):
            self.interval = interval

        def connect(self, signal, callback):
            self.callback = callback

        def disconnect(self, signal, callback):
            assert self.callback is callback
            self.callback = None

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def deleteLater(self):
            self.deleted = True

        def fire(self):
            assert self.active
            assert self.callback is not None
            self.callback()

    monkeypatch.setitem(
        sys.modules,
        "qt",
        SimpleNamespace(
            QTimer=Timer, QCoreApplication=SimpleNamespace(instance=lambda: application)
        ),
    )
    return timers


def test_completion_returns_to_gui_thread_and_releases_timer(timers):
    gui_thread = threading.get_ident()
    release, completed = threading.Event(), threading.Event()
    results = []

    def operation():
        try:
            assert threading.get_ident() != gui_thread
            assert release.wait(2)
            return "result"
        finally:
            completed.set()

    background.run_in_background(
        operation, lambda future: results.append((threading.get_ident(), future.result()))
    )
    assert results == []
    release.set()
    assert completed.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert results == [(gui_thread, "result")]
    assert timers[0].deleted and not timers[0].active and timers[0].callback is None


def test_worker_error_is_delivered_once_without_logging_payload(timers, caplog):
    completed = threading.Event()
    failure = ValueError("private request contents")
    errors = []

    def operation():
        try:
            raise failure
        finally:
            completed.set()

    background.run_in_background(operation, lambda future: errors.append(future.exception()))
    assert completed.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert errors == [failure]
    assert caplog.text == ""
    assert not timers[0].active


def unexpected(value: object) -> None:
    pytest.fail(f"Unexpected delivery: {value}")


def settle(timers):
    """Let finished workers deliver on the 'GUI thread'."""
    timers.join_workers()
    for timer in timers:
        if timer.active:
            timer.fire()


def test_failed_thread_start_releases_timer(timers, monkeypatch, sessions, inference_request):
    start = background.threading.Thread.start

    def fail(_thread):
        raise RuntimeError("Cannot start worker")

    monkeypatch.setattr(background.threading.Thread, "start", fail)
    controller = TaskController(background.run_in_background, open_session=sessions.type)
    with pytest.raises(RuntimeError, match="Cannot start worker"):
        controller.infer(inference_request, unexpected, unexpected)
    assert not controller.busy
    assert timers[0].deleted and not timers[0].active
    monkeypatch.setattr(background.threading.Thread, "start", start)
    delivered = []
    controller.infer(inference_request, delivered.append, unexpected)
    settle(timers)
    assert delivered == [sessions.created[0]], "A failed start must leave the controller usable"


@pytest.mark.parametrize("dispose", [False, True])
def test_controller_drains_progress_before_completion_and_finishes_after_disposal(
    timers, sessions, inference_request, dispose
):
    controller = TaskController(background.run_in_background, open_session=sessions.type)
    release, completed = threading.Event(), threading.Event()
    delivered = []
    update = RequestProgress(RequestPhase.WAITING)

    def work(_session, _request, report, _control):
        try:
            assert release.wait(2)
            report(update)
            return "result"
        finally:
            completed.set()

    sessions.type.work = staticmethod(work)
    controller.infer(inference_request, delivered.append, delivered.append, delivered.append)
    if dispose:
        controller.dispose()
        timers[0].fire()
    assert timers[0].active
    release.set()
    assert completed.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert delivered == ([] if dispose else [update, "result"])
    assert not controller.busy and timers[0].deleted


@pytest.mark.parametrize("cancel_fails", [False, True])
def test_cancel_waits_for_confirmation_and_never_delivers_late_result(
    timers, sessions, inference_request, cancel_fails
):
    controller = TaskController(background.run_in_background, open_session=sessions.type)
    started, cancel_started, confirm, finished = (threading.Event() for _ in range(4))
    observer_closed = threading.Event()
    delivered = []

    def work(_session, _request, _report, control):
        try:
            control.cancellable = True
            control.on_cancel = cancel_started.set
            control.on_discard = observer_closed.set
            started.set()
            assert cancel_started.wait(2)
            assert confirm.wait(2)
            if cancel_fails:
                raise RuntimeError("Cancellation could not be confirmed")
            raise InferenceCancelled("Inference cancelled.")
        finally:
            finished.set()

    sessions.type.work = staticmethod(work)
    controller.infer(inference_request, delivered.append, delivered.append)
    assert started.wait(2)
    controller.cancel()
    assert cancel_started.wait(2)
    assert not observer_closed.is_set(), "Cancel must keep observing the request"
    timers[0].fire()
    assert controller.busy and delivered == [], "Unlocked before cancellation was confirmed"
    confirm.set()
    assert finished.wait(2)
    settle(timers)
    assert not controller.busy and len(delivered) == 1
    if cancel_fails:
        assert "Cancellation could not be confirmed" in str(delivered[0])
    else:
        assert str(delivered[0]) == "Inference cancelled."


@pytest.mark.parametrize("cancellable", [False, True])
def test_discard_stops_progress_without_cancelling_native_request(
    timers, sessions, inference_request, cancellable
):
    """Discard drops the result; Cancel discards too while the model cannot be cancelled."""
    controller = TaskController(background.run_in_background, open_session=sessions.type)
    started, release, finished = (threading.Event() for _ in range(3))
    observed = []

    def work(_session, _request, _report, control):
        try:
            control.cancellable = cancellable
            control.on_discard = lambda: observed.append("observer closed")
            started.set()
            assert release.wait(2)
            assert not control.cancel_requested.is_set()
            return "late result"
        finally:
            finished.set()

    sessions.type.work = staticmethod(work)
    controller.infer(inference_request, observed.append, observed.append)
    assert started.wait(2)
    controller.discard() if cancellable else controller.cancel()
    assert controller.busy and observed == ["observer closed"]
    release.set()
    assert finished.wait(2)
    settle(timers)
    assert str(observed[1]) == "Result discarded. The server request was not cancelled."
    assert not controller.busy


def test_controller_owns_session_reuse_replacement_and_disposal(
    timers, sessions, inference_request
):
    controller = TaskController(background.run_in_background, open_session=sessions.type)
    delivered = []

    def submit(request):
        controller.infer(request, delivered.append, delivered.append)
        settle(timers)
        return delivered[-1]

    original = submit(inference_request)
    assert submit(inference_request) is original
    changed = replace(inference_request, connection=ConnectionSettings("http://localhost:8001"))
    replacement = submit(changed)
    assert replacement is not original and original.closing
    recaptured = replace(
        changed, snapshot=VolumeSnapshot.capture(np.zeros((2, 3, 4)), np.eye(4), ("ct-id", "CT"))
    )
    assert submit(recaptured) is not replacement and replacement.closing
    controller.dispose()
    settle(timers)
    assert [session.closed for session in sessions.created] == [True, True, True]


def test_active_worker_yields_without_publishing_completion(timers, monkeypatch):
    release, completed = threading.Event(), threading.Event()
    calls = []

    def operation():
        try:
            assert release.wait(2)
        finally:
            completed.set()

    monkeypatch.setattr(background.time, "sleep", lambda _seconds: calls.append("yield"))
    background.run_in_background(
        operation, lambda _future: calls.append("finished"), lambda: calls.append("progress")
    )
    try:
        timers[0].fire()
        assert calls == ["yield", "progress"] and timers[0].active
    finally:
        release.set()
        assert completed.wait(2)
        timers.join_workers()
    timers[0].fire()
    assert calls == ["yield", "progress", "finished"]
