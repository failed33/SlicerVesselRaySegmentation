"""Run one server request at a time and deliver it on the host's UI thread."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from typing import Any, Protocol

from .messages import DISCARDED_BEFORE_IMPORT, RESULT_DISCARDED
from .monai import client
from .monai.contracts import (
    CLEANUP_TIMEOUT_SECONDS,
    ConnectionSettings,
    ModelDescriptor,
    MonaiClientError,
)
from .monai.images import InferenceRequest, InferenceResult, VolumeSnapshot
from .monai.progress import InferenceControl, ReportProgress, RequestProgress, ignore_progress
from .monai.sessions import VolumeSession

logger = logging.getLogger(__name__)

# A settled operation: a worker thread's future, or the task of a coroutine.
Settled = Future[Any] | asyncio.Future[Any]
Schedule = Callable[[Callable[[], Any], Callable[[Settled], None], Callable[[], None]], None]
FetchModels = Callable[[ConnectionSettings], Any]


class ImageSession(Protocol):
    """One CT upload on one server and the inferences that use it.

    ``infer`` and ``close`` block, or are coroutines where the host's scheduler awaits them.
    """

    def serves(self, request: InferenceRequest) -> bool: ...

    def infer(
        self, request: InferenceRequest, report: ReportProgress, control: InferenceControl
    ) -> Any: ...

    def begin_close(self) -> None: ...

    def close(self) -> Any: ...


OpenSession = Callable[[ConnectionSettings, VolumeSnapshot], ImageSession]


def _log_close_failure(future: Settled) -> None:
    try:
        future.result()
    except MonaiClientError as error:
        logger.warning("Could not delete MONAI image session: %s", error)


class TaskController:
    """Own the one running request, the image session it uses and its delivery.

    Callbacks and progress arrive on the UI thread, the one that creates the controller. A
    cancelled or discarded request keeps the controller busy until it settles; it then fails
    with the reason its result was dropped. The server gets ``CLEANUP_TIMEOUT_SECONDS`` to
    settle it, the bound of its other short exchanges; after that the request is dropped as
    discarded, its session is released and whatever it delivers later is ignored. The session
    is reused while requests submit the same snapshot to the same server and is released
    when they stop doing so.

    ``run(operation, on_finished, on_tick)`` is the host's scheduler: it runs ``operation``
    off the UI thread's event loop, calls ``on_tick`` on that thread while it runs and
    ``on_finished`` there with the settled operation. ``fetch_models`` and ``open_session``
    are the transport whose operations that scheduler runs: blocking HTTPX by default, or the
    coroutines of ``monai.browser`` with a scheduler that awaits them.
    """

    def __init__(
        self,
        run: Schedule,
        fetch_models: FetchModels = client.fetch_models,
        open_session: OpenSession = VolumeSession,
    ) -> None:
        self._run = run
        self._fetch_models = fetch_models
        self._open_session = open_session
        self._ui_thread = threading.get_ident()
        self.busy = False
        self.cancelled = False
        self.disposed = False
        self.session: ImageSession | None = None
        self.control: InferenceControl | None = None
        self._callbacks: tuple[Callable[[Any], None], Callable[[BaseException], None]] | None = None
        self._on_progress: ReportProgress = ignore_progress
        self._messages: queue.Queue[RequestProgress] = queue.Queue()
        self._current: object | None = None
        self._deadline: float | None = None

    def discover(
        self,
        connection: ConnectionSettings,
        on_done: Callable[[dict[str, ModelDescriptor]], None],
        on_failed: Callable[[BaseException], None],
    ) -> None:
        self._require_idle()
        self.control = None
        self._start(partial(self._fetch_models, connection), on_done, on_failed)

    def prepare_inference(self) -> None:
        """Begin UI-thread capture without retaining the previous request's control."""
        self._require_idle()
        self.cancelled = False
        self.control = None

    def infer(
        self,
        request: InferenceRequest,
        on_done: Callable[[InferenceResult], None],
        on_failed: Callable[[BaseException], None],
        on_progress: ReportProgress = ignore_progress,
    ) -> None:
        self._require_idle()
        if self.session is not None and not self.session.serves(request):
            self.release_session()
        if self.session is None:
            self.session = self._open_session(request.connection, request.snapshot)
        self.control = InferenceControl()
        self._on_progress = on_progress
        self._start(
            partial(self.session.infer, request, partial(self._report, self.control), self.control),
            on_done,
            on_failed,
        )

    def cancel(self) -> None:
        """Cancel on the server when the model allows it; otherwise discard the result."""
        control = self.control
        if control is not None and control.cancellable is False:
            self.discard()
            return
        self.cancelled = True
        self._bound_wait()
        if control is not None and self.busy:
            control.cancel()

    def discard(self) -> None:
        """Drop the pending result and its progress; the server request runs to completion."""
        self.cancelled = True
        self._bound_wait()
        if self.control is not None:
            self.control.discard()

    def _bound_wait(self) -> None:
        """Wait only briefly for a server whose result is no longer wanted."""
        if self.busy and self._deadline is None:
            self._deadline = time.monotonic() + CLEANUP_TIMEOUT_SECONDS

    def _expire(self, run: object) -> None:
        """Drop a request the server did not settle in time; its session may still be in use."""
        if run is self._current:
            self.release_session()
            self._deliver(run, None, RuntimeError(RESULT_DISCARDED))

    def release_session(self) -> None:
        """Reject new requests on the session and delete its upload in the background."""
        session, self.session = self.session, None
        if session is None:
            return
        session.begin_close()
        self._run(session.close, _log_close_failure, lambda: None)

    def dispose(self) -> None:
        self.disposed = True
        self.discard()
        self._callbacks = None
        self._on_progress = ignore_progress
        self.release_session()

    def _require_idle(self) -> None:
        if self.busy or self.disposed:
            raise RuntimeError("A request is already running")

    def _start(
        self,
        operation: Callable[[], Any],
        on_done: Callable[[Any], None],
        on_failed: Callable[[BaseException], None],
    ) -> None:
        self.busy, self.cancelled = True, False
        self._callbacks = (on_done, on_failed)
        run = self._current = object()
        self._deadline = None
        try:
            self._run(operation, partial(self._finished, run), partial(self._tick, run))
        except BaseException:
            self.busy = False
            self._current = None
            self._callbacks = None
            self._on_progress = ignore_progress
            raise

    def _finished(self, run: object, future: Settled) -> None:
        self._drain_progress()
        try:
            result = future.result()
        except BaseException as error:
            self._deliver(run, None, error)
        else:
            self._deliver(run, result, None)

    def _tick(self, run: object) -> None:
        self._drain_progress()
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self._expire(run)

    def _report(self, control: InferenceControl, update: RequestProgress) -> None:
        """Receive progress from the request; a worker thread queues it for the UI thread."""
        if control is not self.control:
            return  # a dropped request's late progress
        if threading.get_ident() == self._ui_thread:
            self._show_progress(update)
        else:
            self._messages.put(update)

    def _drain_progress(self) -> None:
        while True:
            try:
                update = self._messages.get_nowait()
            except queue.Empty:
                return
            self._show_progress(update)

    def _show_progress(self, update: RequestProgress) -> None:
        if not self.cancelled and not self.disposed:
            self._on_progress(update)

    def _deliver(self, run: object, result: Any, error: BaseException | None) -> None:
        if run is not self._current:
            return  # a dropped request settled after all
        self._current = self._deadline = None
        self.busy = False
        self._on_progress = ignore_progress
        callbacks, self._callbacks = self._callbacks, None
        if self.disposed or callbacks is None:
            return
        done, failed = callbacks
        requested = self.control is not None and self.control.cancel_requested.is_set()
        if self.cancelled and not requested:
            failed(RuntimeError(RESULT_DISCARDED))
        elif error is not None:
            failed(error)
        elif self.cancelled:
            failed(RuntimeError(DISCARDED_BEFORE_IMPORT))
        else:
            done(result)
