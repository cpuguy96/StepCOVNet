"""Shared Tk root lifecycle and UI test helpers for generate_ui tests."""

import atexit
import contextlib
import pathlib
import sys
import tkinter as tk
import unittest
from unittest import mock

# Allow importing the script module (scripts/generate_ui.py)
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import generate_ui  # noqa: E402
import torch

TEST_DATA_DIR = pathlib.Path(__file__).resolve().parent / "testdata"


class _GenerateOutputDataStub:
    def __init__(self, text: str) -> None:
        self._text = text

    def generate_txt_output(self) -> str:
        return self._text


def _torch_model_stub(*, predict_return_value=None):
    model = mock.create_autospec(torch.nn.Module, instance=True)
    if predict_return_value is not None:
        model.return_value = predict_return_value
    return model


def _win32_kernel32_stub(*, last_error: int = 0, mutex_handle: int = 12345):
    kernel = mock.Mock(spec=["CreateMutexW", "GetLastError", "CloseHandle"])
    kernel.CreateMutexW.return_value = mutex_handle
    kernel.GetLastError.return_value = last_error
    return kernel


def _win32_user32_stub():
    return mock.Mock(spec=["MessageBoxW"])


_SHARED_TK_ROOT: tk.Tk | None = None


def _destroy_shared_tk_root() -> None:
    global _SHARED_TK_ROOT
    if _SHARED_TK_ROOT is not None:
        with contextlib.suppress(tk.TclError):
            _SHARED_TK_ROOT.destroy()
        _SHARED_TK_ROOT = None


atexit.register(_destroy_shared_tk_root)


def _make_app():
    """Create a fresh Toplevel window on a shared hidden Tk root and _GeneratorApp."""
    global _SHARED_TK_ROOT
    try:
        if _SHARED_TK_ROOT is not None:
            try:
                if not _SHARED_TK_ROOT.winfo_exists():
                    _SHARED_TK_ROOT = None
            except tk.TclError:
                _SHARED_TK_ROOT = None
        if _SHARED_TK_ROOT is None:
            _SHARED_TK_ROOT = tk.Tk()
            _SHARED_TK_ROOT.withdraw()
        win = tk.Toplevel(_SHARED_TK_ROOT)
    except tk.TclError as e:
        raise unittest.SkipTest(f"Tk unavailable: {e}") from e
    win.withdraw()
    app = generate_ui._GeneratorApp(win)
    return win, app
