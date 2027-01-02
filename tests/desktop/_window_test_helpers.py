from __future__ import annotations

import contextlib
import sys
import threading
from typing import Any

_MISSING = object()


@contextlib.contextmanager
def _patched_webview_module(module: object):
    previous = sys.modules.get("webview", _MISSING)
    sys.modules["webview"] = module  # type: ignore[assignment]
    try:
        yield
    finally:
        if previous is _MISSING:
            sys.modules.pop("webview", None)
        else:
            sys.modules["webview"] = previous  # type: ignore[assignment]


class _FakeEvents:
    def __init__(self) -> None:
        self.loaded = _EventSlot()
        self.closing = _EventSlot()


class _EventSlot:
    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, cb):
        self.handlers.append(cb)
        return self


class _FakeWindow:
    destroyed: Any
    destroy: Any
    native: Any
    dom: Any

    def __init__(self, dialog_return: object = None) -> None:
        self.dialog_return = dialog_return
        self.events = _FakeEvents()
        self.width: object = 1280
        self.height: object = 820
        self.x: object = 50
        self.y: object = 60
        self.evaluated: list[str] = []
        self.calls: list[tuple] = []
        self.raise_on_eval = False

    def create_file_dialog(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.dialog_return

    def evaluate_js(self, script: str) -> None:
        if self.raise_on_eval:
            raise RuntimeError("js eval failed")
        self.evaluated.append(script)


class _TwoTickEvent(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.wait_calls = 0

    def wait(self, timeout: float | None = None) -> bool:
        self.wait_calls += 1
        return self.wait_calls >= 2
