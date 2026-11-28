"""Present request phases, measured progress and cancellation."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import timedelta

import qt

from ..monai.progress import RequestPhase, RequestProgress


class RequestFeedback:
    """One step's status line, activity bar, elapsed time and cancellation action.

    While idle, the status line shows the step's missing input, or else its last result.
    """

    def __init__(self, discard: Callable[[], None]) -> None:
        self.discard = discard
        self.started: float | None = None
        self.cancellable = True
        self.result = ""
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status = self._label("")
        self.status.visible = False
        layout.addWidget(self.status)
        self.progress = qt.QProgressBar()
        self.progress.visible = False
        self.progress.toolTip = "Shows request activity and measured progress."
        layout.addWidget(self.progress)
        self.detail = self._label("")
        self.detail.visible = False
        layout.addWidget(self.detail)
        self.discard_button = qt.QPushButton("Cancel")
        self.discard_button.enabled = False
        self.discard_button.visible = False
        self.discard_button.connect("clicked()", self._discard)
        layout.addWidget(self.discard_button)
        self.clock = qt.QTimer()
        self.clock.setInterval(1000)
        self.clock.connect("timeout()", self._tick)

    @staticmethod
    def _label(text: str):
        label = qt.QLabel(text)
        label.setTextFormat(qt.Qt.PlainText)
        label.wordWrap = True
        return label

    def begin(self, text: str, cancellable: bool = True) -> None:
        self.started = time.monotonic()
        self.cancellable = cancellable
        self.discard_button.text = "Cancel"
        self.discard_button.enabled = cancellable
        self.discard_button.visible = cancellable
        self.detail.visible = False
        self.progress.visible = True
        self.clock.start()
        self.step(text)
        self._reveal()

    def step(self, text: str) -> None:
        """Show unmeasured work, such as local preparation or result import."""
        self.progress.setRange(0, 0)
        self.progress.textVisible = False
        self._status(text)

    def show(self, update: RequestProgress) -> None:
        if self.started is None:
            return
        if update.cancellable is not None:
            self.cancellable = update.cancellable
            self.discard_button.text = "Cancel" if update.cancellable else "Discard pending result"
        text = update.text()
        if update.phase is RequestPhase.RUNNING and update.total:
            self.progress.setRange(0, update.total)
            self.progress.value = update.completed
            self.progress.textVisible = True
            self.progress.format = "%v / %m"
        elif update.total_bytes:
            self.progress.setRange(0, 100)
            self.progress.textVisible = True
            self.progress.format = "%p%"
            self.progress.value = round(100 * update.completed_bytes / update.total_bytes)
        else:
            self.step(text)
            return
        self._status(text)

    def discarding(self, text: str) -> None:
        """Keep the bar running: the request still holds the controls until it settles."""
        self.discard_button.enabled = False
        self.step(text)

    def finish(self, text: str) -> None:
        self.started = None
        self.clock.stop()
        self.discard_button.enabled = False
        self.discard_button.visible = False
        self.progress.visible = False
        self.detail.visible = False
        self.notify(text)

    def notify(self, text: str) -> None:
        self.result = text
        self._status(text)

    def require(self, missing: str) -> None:
        """Show what the idle step still needs; once ready, show its last result again."""
        if self.started is None:
            self._status(missing or self.result)

    def _status(self, text: str) -> None:
        self.status.text = text
        self.status.visible = bool(text)

    def elapsed(self) -> timedelta:
        if self.started is None:
            return timedelta()
        return timedelta(seconds=round(time.monotonic() - self.started))

    def stop(self) -> None:
        self.clock.stop()

    def _discard(self) -> None:
        self.discard()
        self.discarding("Cancelling…" if self.cancellable else "Discarding the pending result…")

    def _tick(self) -> None:
        self.detail.text = f"Elapsed {self.elapsed()}."
        self.detail.visible = True

    def _reveal(self) -> None:
        """Scroll the module panel so a request started further down shows its feedback."""
        if hasattr(self.widget, "element"):
            # SlicerWeb's QScrollArea has no ensureWidgetVisible; its panel scrolls the page.
            from js import Object
            from pyodide.ffi import to_js

            options = to_js({"block": "nearest"}, dict_converter=Object.fromEntries)
            self.widget.element().scrollIntoView(options)
            return
        area = self.widget.parentWidget()
        while area is not None and not isinstance(area, qt.QScrollArea):
            area = area.parentWidget()
        if area is not None:
            area.ensureWidgetVisible(self.widget)
