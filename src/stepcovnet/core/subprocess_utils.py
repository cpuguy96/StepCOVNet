"""Cross-platform subprocess helpers that suppress Windows console windows."""

from __future__ import annotations

import collections.abc
import subprocess
import sys
from typing import Any

CREATE_NO_WINDOW: int = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))


def windows_no_window_kwargs() -> dict[str, int]:
    """Return ``subprocess.run`` kwargs that hide console windows on Windows.

    Returns:
        ``{"creationflags": CREATE_NO_WINDOW}`` on ``win32``, or an empty dict
        on POSIX platforms.
    """
    if sys.platform == "win32":
        return {"creationflags": CREATE_NO_WINDOW}
    return {}


def run_hidden(
    cmd: collections.abc.Sequence[str] | str,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess without flashing a console window on Windows.

    Merges ``CREATE_NO_WINDOW`` into ``creationflags`` on ``win32`` (preserving
    any flags already supplied by the caller) and forwards all other kwargs
    directly to :func:`subprocess.run`.

    Args:
        cmd: Command sequence or shell command string.
        **kwargs: Additional keyword arguments passed to :func:`subprocess.run`.

    Returns:
        Completed process result returned by :func:`subprocess.run`.
    """
    merged = dict(kwargs)
    no_win = windows_no_window_kwargs()
    if no_win:
        existing_flags = int(merged.get("creationflags", 0))
        merged["creationflags"] = existing_flags | no_win["creationflags"]
    return subprocess.run(cmd, **merged)


__all__ = [
    "CREATE_NO_WINDOW",
    "run_hidden",
    "windows_no_window_kwargs",
]
