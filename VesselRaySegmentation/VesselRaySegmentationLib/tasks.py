"""Run server requests off the host's event loop, or on SlicerWeb's asyncio loop."""

from __future__ import annotations

import asyncio
import logging
import queue
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from typing import Any

from .monai import browser, client
from .monai.browser import BrowserSession
from .monai.contracts import (
    CLEANUP_TIMEOUT_SECONDS,
    ConnectionSettings,
    ModelDescriptor,
    MonaiClientError,
)
from .monai.images import InferenceRequest, InferenceResult
from .monai.progress import InferenceControl, ReportProgress, RequestProgress, ignore_progress
from .monai.sessions import VolumeSession

logger = logging.getLogger(__name__)

Schedule = Callable[[Callable[[], Any], Callable[[Future[Any]], None], Callable[[], None]], None]
# What a step reports when a cancel or discard stopped it before it had a result.
CANCELLED_BEFORE_SUBMISSION = "Cancelled before submission."
DISCARDED_BEFORE_IMPORT = "Result discarded before import."
SCENE_CLOSED = "Scene closed. The pending result will be discarded."
RESULT_DISCARDED = "Result discarded. The server request was not cancelled."


def _log_close_failure(future: Future[None] | asyncio.Task[None]) -> None:
    try:
        future.result()
    except MonaiClientError as error:
        logger.warning("Could not delete MONAI image session: %s", error)


class TaskController:
    """Own the one running request, the image session it uses and its delivery.

    Callbacks and progress arrive on the UI thread. A cancelled or discarded request keeps
    the controller busy until it settles; it then fails with the reason its result was
    dropped. The server gets ``CLEANUP_TIMEOUT_SECONDS`` to settle it, the bound of its other
    short exchanges; after that the request is dropped as discarded, its session is released
    and whatever it delivers later is ignored. The session is reused while requests submit
    the same snapshot to the same server and is released when they stop doing so.

    ``run(operation, on_finished, on_tick)`` is the host's scheduler for blocking
    requests: it runs ``operation`` off the event loop, then calls ``on_finished`` with
    its future on that loop, and ``on_tick`` there while it runs. SlicerWeb's requests
    use the browser's Fetch and run as tasks on its asyncio loop instead.
    """

    def __init__(self, run: Schedule) -> None:
        self.browser = sys.platform == "emscripten"
        self._run = run
        self.busy = False
        self.cancelled = False
        self.disposed = False
        self.session: VolumeSession | BrowserSession | None = None
        self.control: InferenceControl | None = None
        self._callbacks: tuple[Callable[[Any], None], Callable[[BaseException], None]] | None = None
        self._on_progress: ReportProgress = ignore_progress
        self._messages: queue.Queue[RequestProgress] = queue.Queue()
        self._tasks: set[asyncio.Task[None]] = set()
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
        fetch_models = browser.fetch_models if self.browser else client.fetch_models
        self._start(partial(fetch_models, connection), on_done, on_failed)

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
            owner = BrowserSession if self.browser else VolumeSession
            self.session = owner(request.connection, request.snapshot)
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
        if not self.busy or self._deadline is not None:
            return
        self._deadline = time.monotonic() + CLEANUP_TIMEOUT_SECONDS
        if self.browser:
            loop = asyncio.get_running_loop()
            loop.call_later(CLEANUP_TIMEOUT_SECONDS, self._expire, self._current)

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
        if isinstance(session, BrowserSession):
            self._keep(asyncio.create_task(session.close())).add_done_callback(_log_close_failure)
        else:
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

    def _keep(self, task: asyncio.Task[None]) -> asyncio.Task[None]:
        """Hold a reference until the task finishes; the loop keeps only weak ones."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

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
        if self.browser:
            self._keep(asyncio.create_task(self._run_async(run, operation)))
            return
        try:
            self._run(operation, partial(self._finished, run), partial(self._tick, run))
        except BaseException:
            self.busy = False
            self._current = None
            self._callbacks = None
            self._on_progress = ignore_progress
            raise

    async def _run_async(self, run: object, operation: Callable[[], Any]) -> None:
        try:
            result = await operation()
        except Exception as error:
            self._deliver(run, None, error)
        else:
            self._deliver(run, result, None)

    def _finished(self, run: object, future: Future[Any]) -> None:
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
        """Receive progress from the request; desktop workers queue it for the UI thread."""
        if control is not self.control:
            return  # a dropped request's late progress
        if self.browser:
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
