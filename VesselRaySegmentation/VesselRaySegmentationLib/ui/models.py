"""A combo box of the models the server offers for one workflow step."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import qt

from ..monai.contracts import ModelDescriptor


class ModelSelector:
    """List the offered models by title; the combo box is usable only while there are some."""

    def __init__(self, combo: Any) -> None:
        self.combo = combo
        self.models: list[ModelDescriptor] = []
        self.combo.enabled = False

    @property
    def enabled(self) -> bool:
        return self.combo.enabled

    @enabled.setter
    def enabled(self, enabled: bool) -> None:
        self.combo.enabled = enabled and bool(self.models)

    def offer(self, models: Iterable[ModelDescriptor]) -> None:
        """Replace the listed models; the first one is selected."""
        self.models = list(models)
        self.combo.clear()
        for index, model in enumerate(self.models):
            self.combo.addItem(model.title)
            self.combo.setItemData(index, model.name, qt.Qt.ToolTipRole)

    def current(self) -> ModelDescriptor:
        index = self.combo.currentIndex
        if not 0 <= index < len(self.models):
            raise ValueError("Initialize and select a model.")
        return self.models[index]
