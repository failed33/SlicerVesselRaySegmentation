"""Request progress and cancellation shared by desktop and browser, presented by the UI."""

from __future__ import annotations

import threading
from collections.abc import Callable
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


ReportProgress = Callable[[RequestProgress], None]


def ignore_progress(_update: RequestProgress) -> None:
    pass


def _nothing() -> None:
    pass


class InferenceCancelled(RuntimeError):
    """The request was cancelled before submission or the endpoint confirmed its stop."""


class InferenceControl:
    """The UI thread's cancel and discard requests for one native inference.

    ``cancellable`` is unknown (None) until the request's session has read the model. The
    transport sending the request installs ``on_cancel`` and ``on_discard`` while it can
    honour them and restores no-ops before it returns.
    """

    def __init__(self) -> None:
        self.request_id = str(uuid4())
        self.cancel_requested = threading.Event()
        self.cancellable: bool | None = None
        self.on_cancel: Callable[[], None] = _nothing
        self.on_discard: Callable[[], None] = _nothing

    def cancel(self) -> None:
        if not self.cancel_requested.is_set():
            self.cancel_requested.set()
            self.on_cancel()

    def discard(self) -> None:
        """Stop observing progress; the native request keeps running to completion."""
        self.on_discard()

    def check_cancelled(self) -> None:
        if self.cancel_requested.is_set():
            raise InferenceCancelled("Inference cancelled before submission.")

    def release(self) -> None:
        self.on_cancel = self.on_discard = _nothing
