"""Where each host runs its server requests, off the event loop that paints the panel."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from typing import TypeVar

from ..monai import browser
from ..tasks import TaskController

Result = TypeVar("Result")
TICK_SECONDS = 0.1
# The event loop holds only weak references to its tasks.
_running: set[asyncio.Task[None]] = set()


def host_tasks() -> TaskController:
    """Desktop requests block worker threads; SlicerWeb's await the browser's Fetch."""
    if sys.platform == "emscripten":
        return TaskController(run_on_event_loop, browser.fetch_models, browser.BrowserSession)
    return TaskController(run_in_background)


def run_in_background(
    operation: Callable[[], Result],
    on_finished: Callable[[Future[Result]], None],
    on_tick: Callable[[], None] | None = None,
) -> None:
    """Start on the GUI thread; deliver completion there, even after a panel closes."""
    import qt

    future: Future[Result] = Future()
    timer = qt.QTimer(qt.QCoreApplication.instance())
    timer.setInterval(0)

    def run() -> None:
        try:
            future.set_result(operation())
        except BaseException as error:
            future.set_exception(error)

    def stop() -> None:
        timer.stop()
        timer.disconnect("timeout()", poll)
        timer.deleteLater()

    def poll() -> None:
        # TODO: this is not really clean.
        # Slicer can retain the GIL while idle in Qt. Socket/file I/O releases
        # it in the worker, which then needs the GUI thread to yield it back.
        if not future.done():
            time.sleep(0.01)
        if future.done():
            stop()
            on_finished(future)
        elif on_tick is not None:
            on_tick()

    timer.connect("timeout()", poll)
    timer.start()
    try:
        threading.Thread(target=run, name="vessel-background", daemon=True).start()
    except BaseException:
        stop()
        raise


def run_on_event_loop(
    operation: Callable[[], Awaitable[Result]],
    on_finished: Callable[[asyncio.Future[Result]], None],
    on_tick: Callable[[], None] | None = None,
) -> None:
    """Await ``operation`` on the running asyncio loop, which is SlicerWeb's GUI thread."""

    async def call() -> Result:
        return await operation()

    async def settle() -> None:
        request = asyncio.ensure_future(call())
        while not request.done():
            await asyncio.wait({request}, timeout=TICK_SECONDS)
            if on_tick is not None and not request.done():
                on_tick()
        on_finished(request)

    task = asyncio.create_task(settle())
    _running.add(task)
    task.add_done_callback(_running.discard)
