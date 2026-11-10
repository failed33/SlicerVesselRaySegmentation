"""One native Label upload shared by requests for an immutable CT snapshot."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .client import MonaiClient
from .contracts import ConnectionSettings, MonaiClientError, SessionInput
from .images import VolumeSnapshot
from .progress import InferenceCancelled, RequestPhase, RequestProgress


class VolumeSession:
    def __init__(self, connection: ConnectionSettings, snapshot: VolumeSnapshot) -> None:
        self.connection = connection
        self.snapshot = snapshot
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._session_id: str | None = None
        self._uncertain = False

    def _ensure_session(self, client: MonaiClient) -> str:
        if self._session_id is not None and client.session_exists(self._session_id):
            client.report(RequestProgress(RequestPhase.SESSION_READY))
            return self._session_id
        self._session_id = None
        with TemporaryDirectory(prefix="vessel-monai-upload-") as temporary:
            path = Path(temporary) / "ct.nrrd"
            client.report(RequestProgress(RequestPhase.PREPARING))
            self.snapshot.write_image(path)
            self._session_id = client.create_session(path)
        self._uncertain = False
        return self._session_id

    @contextmanager
    def use(self, client: MonaiClient) -> Iterator[SessionInput]:
        """Serialize access and retain the upload until its request has finished."""
        with self._lock:
            if self._closed.is_set():
                raise MonaiClientError("The server image session is closed.")
            client.report(RequestProgress(RequestPhase.CHECKING_SESSION))
            session_id = self._ensure_session(client)
            if self._closed.is_set():
                raise MonaiClientError("The server image session is closed.")
            try:
                yield SessionInput(session_id)
            except InferenceCancelled:
                raise
            except BaseException:
                # Even an HTTP error may come from a gateway while native work
                # continues. Only successful requests prove remote completion.
                self._uncertain = True
                raise

    def begin_close(self) -> None:
        """Reject new requests immediately, without waiting for an active reader."""
        self._closed.set()

    def close(self) -> None:
        self.begin_close()
        with self._lock:
            session_id, self._session_id = self._session_id, None
            if session_id is not None and not self._uncertain:
                connection = replace(
                    self.connection, timeout_seconds=min(5, self.connection.timeout_seconds)
                )
                MonaiClient(connection).delete_session(session_id)
