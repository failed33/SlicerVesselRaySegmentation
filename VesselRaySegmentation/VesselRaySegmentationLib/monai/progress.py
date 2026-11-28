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


PHASE_LABELS = {
    RequestPhase.VALIDATING: "Checking server",
    RequestPhase.PREPARING: "Preparing input",
    RequestPhase.CHECKING_SESSION: "Checking uploaded input",
    RequestPhase.SESSION_READY: "Input available on the server",
    RequestPhase.UPLOADING: "Uploading input",
    RequestPhase.WAITING: "Waiting for response",
    RequestPhase.RUNNING: "Processing",
    RequestPhase.RECEIVING: "Receiving response",
    RequestPhase.READING: "Reading response",
}
MIB = 2**20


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

    def text(self) -> str:
        """The phase as a user reads it, with its measured progress where there is one."""
        if self.phase is RequestPhase.RUNNING and self.total:
            return f"Processing: {self.completed} / {self.total}"
        if not self.total_bytes:
            return PHASE_LABELS[self.phase]
        text = (
            f"{PHASE_LABELS[self.phase]}: {self.completed_bytes / MIB:.1f} "
            f"of {self.total_bytes / MIB:.1f} MiB"
        )
        if self.bytes_per_second:
            text += f" at {self.bytes_per_second / MIB:.1f} MiB/s"
        return text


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
