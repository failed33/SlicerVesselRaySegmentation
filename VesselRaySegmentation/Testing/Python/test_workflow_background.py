"""Desktop scheduling owns GIL yielding and outlives disposed workflow callbacks."""

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from VesselRaySegmentationLib import tasks
from VesselRaySegmentationLib.monai.contracts import (
    ConnectionSettings,
    InferenceRequest,
    MonaiClientError,
)
from VesselRaySegmentationLib.monai.images import VolumeSnapshot
from VesselRaySegmentationLib.monai.progress import (
    InferenceCancelled,
    RequestPhase,
    RequestProgress,
    ignore_progress,
)
from VesselRaySegmentationLib.tasks import TaskController
from VesselRaySegmentationLib.ui import background


@pytest.fixture
def inference_request():
    snapshot = VolumeSnapshot.capture(np.zeros((2, 3, 4)), np.eye(4), ("ct-id", "CT"))
    return InferenceRequest(snapshot, ConnectionSettings(), "fixture", {}, "image")


@pytest.fixture
def timers(monkeypatch):
    application = object()
    workers = []

    class Timers(list):
        def join_workers(self):
            for worker in workers:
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


def test_failed_thread_start_releases_timer(timers, monkeypatch):
    def fail(_thread):
        raise RuntimeError("Cannot start worker")

    monkeypatch.setattr(background.threading.Thread, "start", fail)
    controller = TaskController()
    with pytest.raises(RuntimeError, match="Cannot start worker"):
        controller._start(lambda: None, lambda _value: None, lambda _error: None)
    assert not controller.busy and controller.callbacks is None
    assert timers[0].deleted and not timers[0].active


@pytest.mark.parametrize("dispose", [False, True])
def test_controller_drains_progress_before_completion_and_finishes_after_disposal(timers, dispose):
    controller = TaskController()
    release, completed = threading.Event(), threading.Event()
    delivered = []
    update = RequestProgress(RequestPhase.WAITING)
    controller.on_progress = lambda value: delivered.append(value)

    def operation():
        try:
            assert release.wait(2)
            controller._report(update)
            return "result"
        finally:
            completed.set()

    controller._start(operation, delivered.append, delivered.append)
    if dispose:
        controller.dispose()
        assert controller.on_progress is ignore_progress and controller.callbacks is None
        timers[0].fire()
    assert timers[0].active
    release.set()
    assert completed.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert delivered == ([] if dispose else [update, "result"])
    assert not controller.busy and controller.callbacks is None
    assert controller.messages.empty() and timers[0].deleted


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


@pytest.mark.parametrize("cancel_fails", [False, True])
def test_cancel_waits_for_confirmation_and_never_delivers_late_result(
    timers, monkeypatch, cancel_fails, inference_request
):
    controller = TaskController()
    started, cancel_started, confirm, finished = (threading.Event() for _ in range(4))
    observer_closed = threading.Event()
    delivered = []

    def infer(_request, _report, control, *, session):
        try:
            control.cancellable = True
            control.on_cancel = cancel_started.set
            control.stop_progress = observer_closed.set
            started.set()
            assert cancel_started.wait(2)
            assert confirm.wait(2)
            if cancel_fails:
                raise RuntimeError("Cancellation could not be confirmed")
            raise InferenceCancelled("Inference cancelled.")
        finally:
            finished.set()

    monkeypatch.setattr(tasks, "run_inference", infer)
    controller.infer(
        inference_request,
        delivered.append,
        delivered.append,
    )
    assert started.wait(2)
    controller.cancel()
    assert cancel_started.wait(2)
    assert not observer_closed.is_set(), "Cancel must retain the registered task observer"
    assert len(timers) == 1
    timers[0].fire()
    assert controller.busy and delivered == [], "Unlocked before cancellation was confirmed"
    confirm.set()
    assert finished.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert not controller.busy
    assert len(delivered) == 1
    if cancel_fails:
        assert "Cancellation could not be confirmed" in str(delivered[0])
    else:
        assert str(delivered[0]) == "Inference cancelled."


def test_discard_closes_progress_without_cancelling_native_request(
    timers, monkeypatch, inference_request
):
    controller = TaskController()
    started, release, finished = (threading.Event() for _ in range(3))
    observed = []

    def infer(_request, _report, control, *, session):
        try:
            control.cancellable = True
            control.stop_progress = lambda: observed.append("observer closed")
            started.set()
            assert release.wait(2)
            assert not control.cancel_requested.is_set()
            return "late result"
        finally:
            finished.set()

    monkeypatch.setattr(tasks, "run_inference", infer)
    controller.infer(
        inference_request,
        observed.append,
        observed.append,
    )
    assert started.wait(2)
    controller.discard()
    assert controller.busy and observed == ["observer closed"]
    release.set()
    assert finished.wait(2)
    timers.join_workers()
    timers[0].fire()
    assert str(observed[1]) == "Result discarded. The server request was not cancelled."
    assert not controller.busy


def test_controller_owns_session_reuse_replacement_and_disposal(
    timers, monkeypatch, inference_request
):
    controller = TaskController()
    delivered = []

    def infer(_request, _report, _control, *, session):
        return session

    def submit(request):
        controller.infer(request, delivered.append, delivered.append)
        timers.join_workers()
        for timer in timers:
            if timer.active:
                timer.fire()
        return delivered[-1]

    def assert_closed(owner):
        with pytest.raises(MonaiClientError, match="session is closed"):
            with owner.use(SimpleNamespace(report=ignore_progress)):
                pytest.fail("A released session accepted another request")

    monkeypatch.setattr(tasks, "run_inference", infer)
    original = submit(inference_request)
    assert submit(inference_request) is original
    changed = replace(inference_request, connection=ConnectionSettings("http://localhost:8001"))
    replacement = submit(changed)
    assert replacement is not original
    assert_closed(original)
    controller.dispose()
    assert_closed(replacement)
    timers.join_workers()
    for timer in timers:
        if timer.active:
            timer.fire()
