"""One action of the workflow panel: its button, what it needs and its feedback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .feedback import RequestFeedback


class WorkflowStep:
    """Enable the button only when its inputs are valid and show the step's progress below.

    ``missing`` names the input the step still needs, or returns "" when it can run; the
    button's tooltip shows that message in place of ``action``, what the step does.
    """

    def __init__(
        self,
        button: Any,
        feedback: RequestFeedback,
        action: str,
        running: str,
        missing: Callable[[], str],
    ) -> None:
        self.button = button
        self.feedback = feedback
        self._action = action
        self._running = running
        self._idle = str(button.text)
        self._missing = missing

    def validate(self, locked: bool) -> None:
        """``locked`` is whether another step holds the workflow."""
        missing = "" if locked else self._missing()
        self.button.enabled = not locked and not missing
        self.button.toolTip = missing or self._action

    def begin(self, text: str, cancellable: bool = True) -> None:
        self.button.text = self._running
        self.feedback.begin(text, cancellable)

    def finish(self, text: str) -> None:
        self.button.text = self._idle
        self.feedback.finish(text)
