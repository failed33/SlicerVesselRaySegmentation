"""Run desktop work without starving Python threads in Slicer's Qt event loop."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import TypeVar

Result = TypeVar("Result")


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
