"""What inference work running in a worker thread may touch of its request.

Cancellation is AnyIO's: the inference route runs work in a worker thread inside the
request's cancel scope, and blocking work polls ``check_cancelled`` between steps.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Protocol

from anyio import NoEventLoopError, from_thread


class ProgressSink(Protocol):
    def publish(self, completed: int, total: int) -> None:
        """Record validated patch counts; callable from any thread."""
        ...


current_progress: ContextVar[ProgressSink | None] = ContextVar("current_progress", default=None)


def check_cancelled() -> None:
    """Raise the request's cancellation; a no-op outside an AnyIO worker thread."""
    try:
        from_thread.check_cancelled()
    except NoEventLoopError:
        return  # No host task exists that could cancel this work.
