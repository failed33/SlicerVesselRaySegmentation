"""Typed patch progress, independent of image previews and hosting."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PatchProgress:
    """Patch completions and wall time since patch execution began."""

    completed: int
    total: int
    elapsed_seconds: float = 0.0

    def __post_init__(self) -> None:
        if (
            type(self.completed) is not int
            or type(self.total) is not int
            or not 0 <= self.completed <= self.total
        ):
            raise ValueError("Invalid patch progress counts")


ProgressObserver = Callable[[PatchProgress], None]
