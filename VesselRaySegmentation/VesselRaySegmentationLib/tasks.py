"""Run desktop HTTP off the UI thread and browser fetch on its async loop."""

from __future__ import annotations

import asyncio
import logging
import queue
import sys
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

from .monai.client import MonaiClient
from .monai.contracts import (
    ConnectionSettings,
    InferenceRequest,
    InferenceResult,
    ModelDescriptor,
    MonaiClientError,
)
from .monai.progress import (
    InferenceControl,
    ReportProgress,
    RequestProgress,
    ignore_progress,
)
from .monai.sessions import VolumeSession
from .monai.submission import run_inference
from .ui.background import run_in_background

if TYPE_CHECKING:
    from .browser import BrowserSession

logger = logging.getLogger(__name__)


def _session_closed(future: Future[None]) -> None:
    try:
        future.result()
    except MonaiClientError as error:
        logger.warning("Could not delete MONAI image session: %s", error)


class TaskController:
    def __init__(self) -> None:
        self.browser = sys.platform == "emscripten"
        self.busy = False
        self.cancelled = False
        self.disposed = False
        self.browser_session: BrowserSession | None = None
        self.volume_session: VolumeSession | None = None
        self.pending: asyncio.Task[None] | None = None
        self._closing_tasks: set[asyncio.Task[None]] = set()
        self.messages: queue.Queue[RequestProgress] = queue.Queue()
        self.on_progress: ReportProgress = ignore_progress
        self.callbacks: tuple[Callable[[Any], None], Callable[[Exception], None]] | None = None
        self.control: InferenceControl | None = None

    def _start(
        self,
        operation: Callable[[], Any],
        on_done: Callable[[Any], None],
        on_failed: Callable[[Exception], None],
    ) -> None:
        if self.busy or self.disposed:
            raise RuntimeError("A request is already running")
        self.busy, self.cancelled = True, False
        self.callbacks = (on_done, on_failed)
        if self.browser:

            async def run():
                try:
                    self._deliver(await operation(), None)
                except Exception as error:
                    self._deliver(None, error)

            self.pending = asyncio.create_task(run())
            return

        try:
            run_in_background(operation, self._finished, self._poll)
        except BaseException:
            self.busy = False
            self.callbacks = None
            self.on_progress = ignore_progress
            raise

    def _finished(self, future: Future[Any]) -> None:
        try:
            self._poll()
            result = future.result()
        except BaseException as error:
            self._deliver(None, error)
        else:
            self._deliver(result, None)

    def _poll(self) -> None:
        while True:
            try:
                update = self.messages.get_nowait()
            except queue.Empty:
                return
            self._progress(update)

    def _progress(self, update: RequestProgress) -> None:
        if not self.cancelled and not self.disposed:
            self.on_progress(update)

    def _report(self, update: RequestProgress) -> None:
        if self.browser:
            self._progress(update)
        else:
            self.messages.put(update)

    def _deliver(self, result, error) -> None:
        self.busy = False
        self.pending = None
        self.on_progress = ignore_progress
        callbacks, self.callbacks = self.callbacks, None
        if self.disposed or callbacks is None:
            return
        done, failed = callbacks
        if self.cancelled and not (self.control and self.control.cancel_requested.is_set()):
            failed(RuntimeError("Result discarded. The server request was not cancelled."))
        elif error:
            failed(error)
        elif self.cancelled:
            failed(RuntimeError("Result discarded before import."))
        else:
            done(result)

    def _client(self, connection: ConnectionSettings):
        if self.browser:
            from .browser import BrowserClient

            return BrowserClient(connection)
        return MonaiClient(connection)

    def discover(
        self,
        connection: ConnectionSettings,
        on_done: Callable[[dict[str, ModelDescriptor]], None],
        on_failed: Callable[[Exception], None],
    ) -> None:
        if self.busy or self.disposed:
            raise RuntimeError("A request is already running")
        self.control = None
        self._start(self._client(connection).models, on_done, on_failed)

    def prepare_inference(self) -> None:
        """Begin UI-thread capture without retaining the previous request's control."""
        if self.busy or self.disposed:
            raise RuntimeError("A request is already running")
        self.cancelled = False
        self.control = None

    def infer(
        self,
        request: InferenceRequest,
        on_done: Callable[[InferenceResult], None],
        on_failed: Callable[[Exception], None],
        on_progress: ReportProgress = ignore_progress,
    ) -> None:
        if self.busy or self.disposed:
            raise RuntimeError("A request is already running")
        self.on_progress = on_progress
        self.control = InferenceControl()
        control = self.control
        if self.browser:
            from .browser import BrowserSession

            current = self.browser_session
            if current and (
                current.snapshot is not request.snapshot
                or current.client.connection != request.connection
            ):
                self.release_session()
                current = None
            self.browser_session = current or BrowserSession(request.connection, request.snapshot)
            session = self.browser_session
            operation = lambda: session.infer(request, self._report, control)
        else:
            current = self.volume_session
            if current and (
                current.snapshot is not request.snapshot or current.connection != request.connection
            ):
                self.release_session()
                current = None
            self.volume_session = current or VolumeSession(request.connection, request.snapshot)
            session = self.volume_session
            operation = lambda: run_inference(request, self._report, control, session=session)
        self._start(operation, on_done, on_failed)

    def cancel(self) -> None:
        if self.control is not None and self.control.cancellable is False:
            self.discard()
            return
        self.cancelled = True
        control = self.control
        if control is not None and self.busy:
            control.cancel()

    def discard(self) -> None:
        self.cancelled = True
        if self.control is not None:
            self.control.stop_progress()

    def release_session(self) -> None:
        if self.browser_session:
            self.browser_session.begin_close()
            task = asyncio.create_task(self.browser_session.aclose())
            self._closing_tasks.add(task)
            task.add_done_callback(self._closing_tasks.discard)
            self.browser_session = None
        if self.volume_session:
            session, self.volume_session = self.volume_session, None
            session.begin_close()
            run_in_background(session.close, _session_closed)

    def dispose(self) -> None:
        self.disposed = True
        self.discard()
        self.callbacks = None
        self.on_progress = ignore_progress
        self.release_session()
