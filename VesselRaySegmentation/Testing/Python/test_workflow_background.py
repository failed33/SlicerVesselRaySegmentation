"""Desktop scheduling owns GIL yielding and outlives disposed workflow callbacks."""

import sys
import threading
from types import SimpleNamespace

import pytest
from VesselRaySegmentationLib.monai.progress import RequestPhase, RequestProgress, ignore_progress
from VesselRaySegmentationLib.tasks import TaskController
from VesselRaySegmentationLib.ui import background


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
