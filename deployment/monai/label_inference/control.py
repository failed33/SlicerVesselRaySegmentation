"""What inference work running in a worker thread may touch of its request.

The inference route runs work in a worker thread inside the request's cancel scope.
Label calls the model task with only its request dictionary, so the route sets the
request's progress publisher in the thread's context; the task reads it once and
passes it on. Cancellation is AnyIO's: blocking work polls ``check_cancelled``
between steps.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

from anyio import NoEventLoopError, from_thread

# Publishes completed and total patch counts from any thread.
current_progress: ContextVar[Callable[[int, int], None] | None] = ContextVar(
    "current_progress", default=None
)


def check_cancelled() -> None:
    """Raise the request's cancellation; a no-op outside an AnyIO worker thread."""
    try:
        from_thread.check_cancelled()
    except NoEventLoopError:
        return  # No host task exists that could cancel this work.
