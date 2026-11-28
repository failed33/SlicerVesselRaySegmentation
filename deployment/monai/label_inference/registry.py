"""In-process state of tracked inference requests: ownership, lifetime, progress, cancellation.

Create registrations and the registry on the server's event loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from uuid import UUID

import anyio
from anyio import to_thread

from .control import current_progress


class RequestNotFound(LookupError):
    """No registration with this ID belongs to the caller."""


class RequestAlreadyUsed(RuntimeError):
    """The registration has already served an inference request."""


class RequestCancelled(RuntimeError):
    """The caller cancelled the request before its work completed."""


@dataclass(frozen=True)
class PatchCounts:
    completed: int
    total: int


class ProgressChannel:
    """Latest patch counts, published by worker threads and observed on the event loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._changed = asyncio.Event()
        self._latest: PatchCounts | None = None
        self._frozen = False
        self._closed = False

    def publish(self, completed: int, total: int) -> None:
        """Record counts from any thread unless the channel is frozen."""
        if self._frozen:
            return
        self._latest = PatchCounts(completed, total)
        try:
            self._loop.call_soon_threadsafe(self._changed.set)
        except RuntimeError:
            pass  # Closing the server's observation loop cannot fail model execution.

    def freeze(self) -> None:
        """Keep the last counts and ignore later ones, e.g. once cancellation is requested."""
        self._frozen = True

    def close(self) -> None:
        """End observation. Call on the event loop."""
        self._closed = True
        self._changed.set()

    async def updates(self) -> AsyncIterator[PatchCounts]:
        """Yield each new count until the channel closes."""
        previous = None
        while True:
            if self._latest is not None and self._latest != previous:
                previous = self._latest
                yield previous
            if self._closed:
                return
            await self._changed.wait()
            self._changed.clear()


def _channel_on_running_loop() -> ProgressChannel:
    return ProgressChannel(asyncio.get_running_loop())


@dataclass(eq=False)
class RequestRegistration:
    """One request's progress and cancellation."""

    owner: str
    progress: ProgressChannel = field(default_factory=_channel_on_running_loop)
    cancel_scope: anyio.CancelScope = field(default_factory=anyio.CancelScope)
    claimed: bool = False

    def cancel(self) -> None:
        """Request cancellation; work that already finished is unaffected."""
        self.progress.freeze()
        self.cancel_scope.cancel()

    def finish(self) -> None:
        self.progress.close()

    async def run_in_worker[T](self, work: Callable[[], T]) -> T:
        """Run blocking work in a worker thread that ``cancel`` stops."""

        def publishing_progress() -> T:
            # Worker threads run in a copy of the caller's context.
            current_progress.set(self.progress.publish)
            return work()

        with self.cancel_scope:
            return await to_thread.run_sync(publishing_progress)
        # The scope absorbs its own cancellation, so only a cancelled run gets here.
        raise RequestCancelled


@dataclass(eq=False)
class _Entry:
    registration: RequestRegistration
    references: int = 0


class RequestRegistry:
    """Registrations by request ID, kept while an observer, upload or claim references them."""

    def __init__(self) -> None:
        self._entries: dict[UUID, _Entry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, request_id: UUID) -> RequestRegistration | None:
        entry = self._entries.get(request_id)
        return entry.registration if entry is not None else None

    def find(self, request_id: UUID, owner: str) -> RequestRegistration:
        registration = self.get(request_id)
        if registration is None or registration.owner != owner:
            raise RequestNotFound(request_id)
        return registration

    @contextmanager
    def observing(self, request_id: UUID, owner: str) -> Generator[RequestRegistration]:
        """Reference the owner's registration, creating it, for one progress observer."""
        self._find_or_create(request_id, owner)
        with self._referenced(request_id) as registration:
            yield registration

    @contextmanager
    def holding(self, request_id: UUID) -> Generator[None]:
        """Keep an existing registration while an unauthenticated upload is read."""
        if request_id not in self._entries:
            yield
            return
        with self._referenced(request_id):
            yield

    @contextmanager
    def claiming(self, request_id: UUID, owner: str) -> Generator[RequestRegistration]:
        """Claim the owner's registration for one inference and finish it on exit."""
        registration = self._find_or_create(request_id, owner)
        if registration.claimed:
            raise RequestAlreadyUsed(request_id)
        registration.claimed = True
        with self._referenced(request_id):
            try:
                yield registration
            finally:
                registration.finish()

    def _find_or_create(self, request_id: UUID, owner: str) -> RequestRegistration:
        if request_id not in self._entries:
            self._entries[request_id] = _Entry(RequestRegistration(owner))
        return self.find(request_id, owner)

    @contextmanager
    def _referenced(self, request_id: UUID) -> Generator[RequestRegistration]:
        entry = self._entries[request_id]
        entry.references += 1
        try:
            yield entry.registration
        finally:
            entry.references -= 1
            if not entry.references:
                entry.registration.finish()
                del self._entries[request_id]
