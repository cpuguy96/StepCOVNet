"""Cross-platform subprocess-isolated native file and folder dialogs."""

from __future__ import annotations

import json
import ntpath
import os
import shutil
import subprocess
import sys
import threading

from stepcovnet.core import subprocess_utils, wsl_gpu

_DIALOG_TIMEOUT_SEC = 120.0
_DIALOG_LOCK = threading.Lock()


class DialogBusyError(RuntimeError):
    """Raised when a native file or folder dialog is already open."""


_FILE_FILTERS: dict[str, list[tuple[str, str]]] = {
    "audio": [
        ("Audio files", "*.mp3 *.wav *.ogg *.flac *.m4a"),
        ("All files", "*.*"),
    ],
    "model": [
        ("PyTorch models", "*.pt"),
        ("All files", "*.*"),
    ],
    "image": [
        ("Image files", "*.png *.jpg *.jpeg *.webp *.gif"),
        ("All files", "*.*"),
    ],
}

_TK_DIALOG_SCRIPT = """
import json, sys, tkinter as tk
from tkinter import filedialog

spec = json.loads(sys.stdin.read())
root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update_idletasks()

mode = spec["mode"]
title = spec.get("title", "")
filetypes = [tuple(pair) for pair in spec.get("filetypes", [])]

if mode == "open_file":
    res = filedialog.askopenfilename(parent=root, title=title, filetypes=filetypes)
    out = {"path": str(res or "")}
elif mode == "open_files":
    res = filedialog.askopenfilenames(parent=root, title=title, filetypes=filetypes)
    out = {"paths": [str(p) for p in (res or ()) if p]}
elif mode == "folder":
    res = filedialog.askdirectory(parent=root, title=title)
    out = {"path": str(res or "")}
elif mode == "save_zip":
    res = filedialog.asksaveasfilename(
        parent=root,
        title=title,
        defaultextension=".zip",
        initialfile=spec.get("default_name", "chart.zip"),
        filetypes=[("ZIP archives", "*.zip"), ("All files", "*.*")],
    )
    out = {"path": str(res or "")}
else:
    out = {"path": ""}

try:
    root.quit()
finally:
    root.destroy()
print(json.dumps(out))
"""


def _has_graphical_display() -> bool:
    """Return ``True`` when the current process can display a local GUI dialog."""
    if sys.platform in {"win32", "darwin"}:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _run_tk_dialog(spec: dict[str, object]) -> dict[str, object] | None:
    """Run an isolated ``tkinter.filedialog`` subprocess and return parsed JSON."""
    if not _has_graphical_display():
        return None
    try:
        proc = subprocess_utils.run_hidden(
            [sys.executable, "-c", _TK_DIALOG_SCRIPT],
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=_DIALOG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _run_zenity_dialog(spec: dict[str, object]) -> dict[str, object] | None:
    """Run ``zenity`` on Linux desktops when available."""
    zenity = shutil.which("zenity")
    if not zenity or not _has_graphical_display():
        return None
    mode = str(spec["mode"])
    title = str(spec.get("title", "StepCOVNet"))
    cmd = [zenity, "--file-selection", f"--title={title}"]
    if mode == "folder":
        cmd.append("--directory")
    elif mode == "open_files":
        cmd.extend(["--multiple", "--separator=\n"])
    elif mode == "save_zip":
        default_name = str(spec.get("default_name", "chart.zip"))
        cmd.extend(["--save", "--confirm-overwrite", f"--filename={default_name}"])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_DIALOG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode == 1:
        return {"paths": []} if mode == "open_files" else {"path": ""}
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    if mode == "open_files":
        return {"paths": [p.strip() for p in raw.splitlines() if p.strip()]}
    return {"path": raw}


def _run_wsl_powershell_folder_dialog(title: str) -> dict[str, object] | None:
    """Fallback Windows folder dialog from headless WSL via ``powershell.exe``."""
    if not wsl_gpu.is_running_in_wsl():
        return None
    ps = shutil.which("powershell.exe")
    if not ps:
        return None
    safe_title = title.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$d.Description = '{safe_title}'; "
        "$d.UseDescriptionForTitle = $true; "
        "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
        "Write-Output $d.SelectedPath }"
    )
    try:
        proc = subprocess.run(
            [ps, "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            timeout=_DIALOG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    win_path = proc.stdout.strip()
    if not win_path:
        return {"path": ""}
    return {"path": wsl_gpu.windows_path_to_wsl(win_path)}


def _dispatch_dialog(spec: dict[str, object]) -> dict[str, object]:
    """Run the best available native dialog backend for ``spec`` (single-flight).

    Raises:
        DialogBusyError: If another native dialog is already open.
        RuntimeError: If no graphical dialog backend is available on this host.
    """
    if not _DIALOG_LOCK.acquire(blocking=False):
        raise DialogBusyError("A file dialog is already open.")
    try:
        if sys.platform.startswith("linux") and not wsl_gpu.is_running_in_wsl():
            zen = _run_zenity_dialog(spec)
            if zen is not None:
                return zen
        tk_res = _run_tk_dialog(spec)
        if tk_res is not None:
            return tk_res
        if spec["mode"] == "folder":
            wsl_res = _run_wsl_powershell_folder_dialog(
                str(spec.get("title", "Choose folder"))
            )
            if wsl_res is not None:
                return wsl_res
        raise RuntimeError(
            "No native dialog available; type or paste the path directly."
        )
    finally:
        _DIALOG_LOCK.release()


def pick_file(kind: str = "audio", *, title: str | None = None) -> str:
    """Open a native single-file picker dialog for ``kind``."""
    clean_kind = kind if kind in _FILE_FILTERS else "audio"
    res = _dispatch_dialog(
        {
            "mode": "open_file",
            "title": title or f"Select {clean_kind} file",
            "filetypes": _FILE_FILTERS[clean_kind],
        }
    )
    return str(res.get("path") or "")


def pick_files(kind: str = "audio", *, title: str | None = None) -> list[str]:
    """Open a native multi-file picker dialog for ``kind``."""
    clean_kind = kind if kind in _FILE_FILTERS else "audio"
    res = _dispatch_dialog(
        {
            "mode": "open_files",
            "title": title or f"Select {clean_kind} files",
            "filetypes": _FILE_FILTERS[clean_kind],
        }
    )
    raw = res.get("paths")
    return [str(p) for p in raw if p] if isinstance(raw, list) else []


def pick_folder(*, title: str = "Select Output Folder") -> str:
    """Open a native directory picker dialog."""
    res = _dispatch_dialog({"mode": "folder", "title": title})
    return str(res.get("path") or "")


def save_zip(*, default_name: str = "chart.zip", title: str = "Export ZIP") -> str:
    """Open a native Save As dialog for exporting a ``.zip`` archive."""
    cleaned = "".join(
        ch for ch in str(default_name or "") if ord(ch) >= 32 and ord(ch) != 127
    )
    tail = ntpath.splitdrive(cleaned.replace("\\", "/"))[1].rstrip("/")
    raw_name = tail.rsplit("/", 1)[-1].strip() if tail else ""
    safe_name = raw_name if raw_name and raw_name not in {".", ".."} else "chart.zip"
    res = _dispatch_dialog(
        {"mode": "save_zip", "title": title, "default_name": safe_name}
    )
    return str(res.get("path") or "")


__all__ = [
    "DialogBusyError",
    "pick_file",
    "pick_files",
    "pick_folder",
    "save_zip",
]
