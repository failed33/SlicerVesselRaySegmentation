"""Transport facts shared by desktop and browser, with presentation owned by the UI."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum, auto
from uuid import uuid4


class RequestPhase(Enum):
    VALIDATING = auto()
    PREPARING = auto()
    CHECKING_SESSION = auto()
    SESSION_READY = auto()
    UPLOADING = auto()
    WAITING = auto()
    RUNNING = auto()
    RECEIVING = auto()
    READING = auto()


@dataclass(frozen=True)
class RequestProgress:
    phase: RequestPhase
    completed_bytes: int = 0
    total_bytes: int = 0
    bytes_per_second: float = 0
    completed: int = 0
    total: int = 0
    cancellable: bool | None = None

    @classmethod
    def from_counts(cls, value: object) -> RequestProgress:
        if not isinstance(value, dict):
            raise ValueError("Invalid inference progress")
        completed, total = value.get("completed"), value.get("total")
        if type(completed) is not int or type(total) is not int or not 0 <= completed <= total:
            raise ValueError("Invalid inference progress counts")
        return cls(RequestPhase.RUNNING, completed=completed, total=total)


class InferenceCancelled(RuntimeError):
    """The request was cancelled before submission or the endpoint confirmed its stop."""


class InferenceControl:
    """One native request and its progress/cancellation identity."""

    def __init__(self) -> None:
        self.request_id = str(uuid4())
        self.cancel_requested = threading.Event()
        self.cancellable: bool | None = None
        self.completed = False
        self.stop_progress: Callable[[], None] = lambda: None
        self.on_cancel: Callable[[], None] = lambda: None

    def cancel(self) -> None:
        if not self.cancel_requested.is_set():
            self.cancel_requested.set()
            self.on_cancel()

    def check_cancelled(self) -> None:
        if self.cancel_requested.is_set():
            raise InferenceCancelled("Inference cancelled before submission.")


ReportProgress = Callable[[RequestProgress], None]


def ignore_progress(_update: RequestProgress) -> None:
    pass


def upload_chunks(chunks: Iterable[bytes], total: int, report: ReportProgress) -> Iterator[bytes]:
    """Observe HTTPX's encoded body using its documented content-generator pattern."""
    started = updated = time.monotonic()
    completed = 0
    report(RequestProgress(RequestPhase.UPLOADING, total_bytes=total))
    for chunk in chunks:
        yield chunk
        completed += len(chunk)
        now = time.monotonic()
        if now - updated >= 0.25 or completed == total:
            elapsed = max(now - started, 0.001)
            report(
                RequestProgress(
                    RequestPhase.UPLOADING,
                    completed_bytes=completed,
                    total_bytes=total,
                    bytes_per_second=completed / elapsed,
                )
            )
            updated = now
    report(RequestProgress(RequestPhase.WAITING))
