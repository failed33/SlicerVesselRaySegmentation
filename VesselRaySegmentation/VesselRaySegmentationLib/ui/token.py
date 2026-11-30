"""Keep the access token unreadable on screen in both hosts."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import qt


def mask_token_input(line_edit: Any) -> Callable[[], None]:
    """Mask what is typed into ``line_edit``; the returned function releases the masking."""
    if sys.platform != "emscripten":
        line_edit.setEchoMode(qt.QLineEdit.Password)
        return lambda: None
    # SlicerWeb's Qt shim ignores QLineEdit.setEchoMode, so its HTML input is masked instead.
    from js import MutationObserver, Object
    from pyodide.ffi import create_proxy, to_js

    element = line_edit.element()

    def mask(*_args) -> None:
        field = element.querySelector("input")
        if field is not None:
            field.type = "password"
            field.autocomplete = "off"

    callback = create_proxy(mask)
    observer = MutationObserver.new(callback)
    options = to_js({"childList": True, "subtree": True}, dict_converter=Object.fromEntries)
    observer.observe(element, options)
    mask()

    def release() -> None:
        observer.disconnect()
        callback.destroy()

    return release
