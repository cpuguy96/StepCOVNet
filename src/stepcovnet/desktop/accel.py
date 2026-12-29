"""Opt-in GPU acceleration detection and portable PyTorch backend switching."""

from __future__ import annotations

import collections.abc
import contextlib
import importlib
import importlib.util
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import threading
import typing
import uuid

from stepcovnet.core import subprocess_utils
from stepcovnet.desktop import logs as desktop_logs

_NVIDIA_PROBE_TIMEOUT_SEC: float = 3.0
_UV_REINSTALL_TIMEOUT_SEC: float = 1800.0
_VALID_BACKENDS: frozenset[str] = frozenset(
    {"cuda", "cpu", "offline_cuda", "offline_cpu"}
)
_OFFLINE_ENGINE_MODULES: tuple[str, ...] = (
    "torch",
    "torchaudio",
    "transformers",
    "librosa",
    "scipy",
)
_SAFE_STAMP_BACKEND_RE = re.compile(r"^[A-Za-z0-9._+-]+$")

_nvidia_gpu_cache_lock = threading.Lock()
_nvidia_gpu_cache_set: bool = False
_nvidia_gpu_cache_value: str | None = None


def reset_nvidia_gpu_cache() -> None:
    """Clear the cached ``nvidia-smi`` GPU probe result (used by tests)."""
    global _nvidia_gpu_cache_set, _nvidia_gpu_cache_value
    with _nvidia_gpu_cache_lock:
        _nvidia_gpu_cache_set = False
        _nvidia_gpu_cache_value = None


def detect_nvidia_gpu(*, force_refresh: bool = False) -> str | None:
    """Detect whether an NVIDIA GPU is present on the host via ``nvidia-smi``.

    Runs with ``CREATE_NO_WINDOW`` on Windows so probing never flashes a console
    window, and caches the result in-process.

    Args:
        force_refresh: Re-run ``nvidia-smi`` instead of returning cached state.

    Returns:
        Primary NVIDIA GPU model name string if detected, else ``None``.
    """
    global _nvidia_gpu_cache_set, _nvidia_gpu_cache_value
    with _nvidia_gpu_cache_lock:
        if _nvidia_gpu_cache_set and not force_refresh:
            return _nvidia_gpu_cache_value

    detected: str | None = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess_utils.run_hidden(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_NVIDIA_PROBE_TIMEOUT_SEC,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    cleaned = line.strip()
                    if cleaned:
                        detected = cleaned
                        break
        except (OSError, subprocess.SubprocessError):
            detected = None

    with _nvidia_gpu_cache_lock:
        _nvidia_gpu_cache_set = True
        _nvidia_gpu_cache_value = detected
    return detected


def resolve_portable_uv_bin(app_root: pathlib.Path) -> pathlib.Path | None:
    """Locate ``uv`` bundled under ``app_root/bin``, ``$STEPCOVNET_BUNDLE_ROOT/bin``, or ``PATH``.

    Args:
        app_root: Portable installation root directory.

    Returns:
        Resolved path to the ``uv`` executable, or ``None`` if unavailable.
    """
    exe_name = "uv.exe" if sys.platform == "win32" else "uv"
    bundled = app_root / "bin" / exe_name
    if bundled.is_file():
        return bundled.resolve()
    bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip()
    if bundle_root:
        bundle_uv = pathlib.Path(bundle_root) / "bin" / exe_name
        if bundle_uv.is_file():
            return bundle_uv.resolve()
    on_path = shutil.which(exe_name) or shutil.which("uv")
    return pathlib.Path(on_path).resolve() if on_path else None


def resolve_bundled_python_bin() -> pathlib.Path | None:
    """Locate a read-only bundled AppImage Python interpreter when present.

    Returns:
        Resolved path to ``$STEPCOVNET_BUNDLE_ROOT/usr/python/bin/python3``, or
        ``None`` when not running from a self-contained AppImage bundle.
    """
    bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip()
    if not bundle_root:
        return None
    cand = pathlib.Path(bundle_root) / "usr" / "python" / "bin" / "python3"
    return cand.resolve() if cand.is_file() else None


def is_offline_engine_installed() -> bool:
    """Return ``True`` when the local offline ML engine packages are installed.

    Uses ``importlib.util.find_spec`` so checking takes <1 ms and never imports
    heavy ML dependencies during Desktop Studio startup.

    Returns:
        ``True`` if PyTorch and all required audio/SSL inference dependencies
        are importable in the active Python environment.
    """
    for mod_name in _OFFLINE_ENGINE_MODULES:
        try:
            if importlib.util.find_spec(mod_name) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def is_portable_runtime(app_root: pathlib.Path) -> bool:
    """Return ``True`` when running inside a portable bundle or self-contained AppImage.

    Checks for ``app/requirements-desktop.txt`` paired with either a writable
    ``.venv`` directory or a bundled AppImage Python interpreter.

    Args:
        app_root: Candidate portable installation root directory.

    Returns:
        ``True`` if portable runtime metadata and a manageable Python runtime exist.
    """
    req_file = app_root / "app" / "requirements-desktop.txt"
    venv_dir = app_root / ".venv"
    return req_file.is_file() and (
        venv_dir.is_dir() or resolve_bundled_python_bin() is not None
    )


def get_acceleration_capabilities(
    app_root: pathlib.Path,
    *,
    cuda_available: bool,
    offline_engine_installed: bool | None = None,
) -> dict[str, typing.Any]:
    """Return hardware GPU detection, offline engine state, and opt-in switching flags.

    Args:
        app_root: Active StepCOVNet root directory.
        cuda_available: Whether the running PyTorch build already has CUDA.
        offline_engine_installed: Optional override for whether the local ML
            engine packages are installed (auto-detected if omitted).

    Returns:
        Dictionary with ``nvidia_gpu_name``, ``offline_engine_installed``,
        ``can_install_offline_engine``, ``can_install_cuda``, and
        ``can_switch_to_cpu`` keys.
    """
    nvidia_gpu = detect_nvidia_gpu()
    offline_ok = (
        is_offline_engine_installed()
        if offline_engine_installed is None
        else bool(offline_engine_installed)
    )
    portable_ok = (
        is_portable_runtime(app_root) and resolve_portable_uv_bin(app_root) is not None
    )
    return {
        "nvidia_gpu_name": nvidia_gpu,
        "offline_engine_installed": offline_ok,
        "can_install_offline_engine": bool(not offline_ok and portable_ok),
        "can_install_cuda": bool(
            offline_ok and not cuda_available and nvidia_gpu is not None and portable_ok
        ),
        "can_switch_to_cpu": bool(offline_ok and cuda_available and portable_ok),
    }


def _load_bundle_manifest(app_root: pathlib.Path) -> dict[str, typing.Any]:
    """Read ``app/bundle_manifest.json`` under ``app_root`` safely."""
    manifest_path = app_root / "app" / "bundle_manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_portable_stamp(
    app_root: pathlib.Path, stamp_id: str, uv_backend: str
) -> bool:
    """Write ``<stamp_id>_<uv_backend>`` into ``.venv/.stepcovnet-stamp``."""
    clean_backend = str(uv_backend or "").strip()
    clean_stamp = str(stamp_id or "").strip()
    if not clean_stamp or not _SAFE_STAMP_BACKEND_RE.fullmatch(clean_backend):
        return False
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    try:
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(f"{clean_stamp}_{clean_backend}\n", encoding="ascii")
        return True
    except OSError:
        return False


def _read_portable_stamp(app_root: pathlib.Path) -> str:
    """Return raw trimmed contents of ``.venv/.stepcovnet-stamp``, or ``""``."""
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    if not stamp_path.is_file():
        return ""
    try:
        return stamp_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _needs_fresh_overlay_venv(
    app_root: pathlib.Path,
    *,
    venv_py: pathlib.Path,
    manifest_stamp_id: str,
) -> bool:
    """Return ``True`` when the AppImage GPU overlay ``.venv`` must be rebuilt."""
    if not venv_py.is_file():
        return True
    if not manifest_stamp_id:
        return False
    current = _read_portable_stamp(app_root)
    return not current.startswith(f"{manifest_stamp_id}_")


def update_portable_stamp_backend(app_root: pathlib.Path, uv_backend: str) -> bool:
    """Update the trailing ``_<backend>`` suffix in ``.venv/.stepcovnet-stamp``.

    Args:
        app_root: Portable installation root directory.
        uv_backend: Target ``uv --torch-backend`` value (``"auto"`` or ``"cpu"``).

    Returns:
        ``True`` if an existing stamp file was updated cleanly.
    """
    clean_backend = str(uv_backend or "").strip()
    if not _SAFE_STAMP_BACKEND_RE.fullmatch(clean_backend):
        return False
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    if not stamp_path.is_file():
        return False
    try:
        current = stamp_path.read_text(encoding="utf-8").strip()
        if "_" not in current:
            return False
        prefix = current.rsplit("_", 1)[0]
        stamp_path.write_text(f"{prefix}_{clean_backend}\n", encoding="ascii")
        return True
    except OSError:
        return False


class TorchBackendManager:
    """Manage opt-in PyTorch CUDA/CPU runtime upgrades inside portable bundles."""

    def __init__(
        self,
        *,
        app_root: pathlib.Path,
        close_window_getter: collections.abc.Callable[
            [], collections.abc.Callable[[], None] | None
        ]
        | None = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._app_root = app_root
        self._close_window_getter = close_window_getter
        self._logs = logs
        self._lock = threading.Lock()
        self._ops: dict[str, dict[str, typing.Any]] = {}
        self._finish_cbs: dict[
            str, collections.abc.Callable[[dict[str, typing.Any]], None]
        ] = {}
        self._subscribers: dict[
            str, list[queue.Queue[dict[str, typing.Any] | None]]
        ] = {}

    def start(
        self,
        backend: str,
        *,
        on_finish: collections.abc.Callable[[dict[str, typing.Any]], None]
        | None = None,
    ) -> dict[str, typing.Any]:
        """Start switching the portable PyTorch runtime to ``"cuda"`` or ``"cpu"``.

        On Windows portable installs with ``app/first_run_setup.ps1``, spawns
        the hidden native WinForms updater with ``-TorchOnly -WaitPid`` and
        closes the current Desktop Studio window so Windows releases locked
        ``torch`` DLLs before upgrading and automatically relaunching. On POSIX
        platforms, runs ``uv pip install --reinstall-package torch`` in a
        background thread streaming progress via SSE.

        Args:
            backend: Target backend identifier (``"cuda"`` or ``"cpu"``).

        Returns:
            Initial operation snapshot dictionary.

        Raises:
            ValueError: If ``backend`` is invalid or portable runtime tools are absent.
        """
        clean = str(backend or "").strip().lower()
        if clean not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported acceleration backend: {backend!r} "
                "(expected 'cuda', 'cpu', 'offline_cuda', or 'offline_cpu')."
            )
        install_offline_engine = clean.startswith("offline_")
        target_compute = "cuda" if clean in {"cuda", "offline_cuda"} else "cpu"
        root = self._app_root.resolve()
        if not is_portable_runtime(root):
            raise ValueError(
                "Opt-in offline engine and GPU switching is only available in portable desktop installs."
            )
        uv_bin = resolve_portable_uv_bin(root)
        if uv_bin is None:
            raise ValueError("Bundled uv executable not found; reinstall StepCOVNet.")

        uv_backend = "auto" if target_compute == "cuda" else "cpu"
        if install_offline_engine and sys.platform == "darwin":
            # Apple Silicon macOS installs unified MPS+CPU wheel via auto.
            uv_backend = "auto"
        op_id = uuid.uuid4().hex[:12]

        ps1_path = root / "app" / "first_run_setup.ps1"
        use_windows_relaunch = sys.platform == "win32" and ps1_path.is_file()
        close_cb = (
            self._close_window_getter()
            if self._close_window_getter is not None
            else None
        )
        if use_windows_relaunch and close_cb is None:
            cli_flag = (
                "--gpu"
                if target_compute == "cuda"
                else "--offline"
                if install_offline_engine
                else "--cpu"
            )
            raise ValueError(
                f"Close StepCOVNet and run Launch StepCOVNet.bat {cli_flag} to "
                "update the local AI engine in browser mode."
            )

        with self._lock:
            if any(
                op.get("status") in {"running", "relaunching"}
                for op in self._ops.values()
            ):
                raise ValueError("Acceleration update is already in progress.")
            if use_windows_relaunch:
                relaunch_msg = (
                    "Installing Offline AI engine with NVIDIA GPU support…"
                    if clean == "offline_cuda"
                    else "Installing Offline AI engine…"
                    if clean == "offline_cpu"
                    else "Switching to NVIDIA GPU acceleration…"
                    if clean == "cuda"
                    else "Switching to lightweight CPU runtime…"
                )
                snapshot: dict[str, typing.Any] = {
                    "op_id": op_id,
                    "backend": clean,
                    "status": "relaunching",
                    "relaunching": True,
                    "restart_required": False,
                    "progress": 0.15,
                    "message": relaunch_msg,
                    "error": None,
                }
            else:
                running_msg = (
                    "Installing Offline AI engine with GPU support…"
                    if clean == "offline_cuda"
                    else "Installing Offline AI engine (PyTorch & audio libraries)…"
                    if clean == "offline_cpu"
                    else "Installing NVIDIA GPU PyTorch…"
                    if clean == "cuda"
                    else "Installing CPU PyTorch…"
                )
                snapshot = {
                    "op_id": op_id,
                    "backend": clean,
                    "status": "running",
                    "relaunching": False,
                    "restart_required": False,
                    "progress": 0.1,
                    "message": running_msg,
                    "error": None,
                }
            self._ops[op_id] = snapshot
            self._subscribers[op_id] = []
            if not use_windows_relaunch and on_finish is not None:
                self._finish_cbs[op_id] = on_finish

        if use_windows_relaunch:
            desktop_logs.log_event(
                self._logs,
                f"Engine update [{op_id}]: launching Windows updater (target={clean})",
            )
            try:
                self._launch_windows_updater(
                    root=root,
                    ps1_path=ps1_path,
                    backend=target_compute,
                    torch_only=not install_offline_engine,
                )
            except Exception as exc:
                desktop_logs.log_exception(
                    self._logs, f"Engine update [{op_id}] failed to launch", exc
                )
                self._finish_op(
                    op_id,
                    status="error",
                    relaunching=False,
                    error=str(exc),
                    message="Acceleration update failed",
                )
                raise
            assert close_cb is not None
            self._schedule_window_close(close_cb)
            return dict(snapshot)

        desktop_logs.log_event(
            self._logs,
            f"Engine update [{op_id}] started: target={clean} (torch_backend={uv_backend})",
        )
        worker = threading.Thread(
            target=self._run_posix_switch,
            args=(op_id, root, uv_bin, uv_backend, clean),
            daemon=True,
        )
        worker.start()
        return dict(snapshot)

    def get(self, op_id: str) -> dict[str, typing.Any] | None:
        """Return latest snapshot for ``op_id`` or ``None``."""
        with self._lock:
            snap = self._ops.get(op_id)
            return dict(snap) if snap is not None else None

    def subscribe(self, op_id: str) -> queue.Queue[dict[str, typing.Any] | None] | None:
        """Subscribe to SSE progress snapshots for ``op_id``."""
        q: queue.Queue[dict[str, typing.Any] | None] = queue.Queue()
        with self._lock:
            snap = self._ops.get(op_id)
            if snap is None:
                return None
            q.put(dict(snap))
            if snap["status"] != "running":
                q.put(None)
            else:
                self._subscribers.setdefault(op_id, []).append(q)
        return q

    def unsubscribe(
        self,
        op_id: str,
        q: queue.Queue[dict[str, typing.Any] | None],
    ) -> None:
        """Remove a subscriber queue from ``op_id``."""
        with self._lock:
            subs = self._subscribers.get(op_id)
            if subs and q in subs:
                subs.remove(q)

    def _finish_op(
        self,
        op_id: str,
        **updates: typing.Any,
    ) -> None:
        with self._lock:
            payload = {**self._ops[op_id], **updates}
            finish_cb = self._finish_cbs.pop(op_id, None)
        try:
            if finish_cb is not None:
                with contextlib.suppress(Exception):
                    finish_cb(payload)
        finally:
            with self._lock:
                self._ops[op_id].update(updates)
                subs = list(self._subscribers.get(op_id, []))
                self._subscribers[op_id] = []
            for q in subs:
                q.put(payload)
                q.put(None)

    def _launch_windows_updater(
        self,
        *,
        root: pathlib.Path,
        ps1_path: pathlib.Path,
        backend: str,
        torch_only: bool = True,
    ) -> None:
        sys_root = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        ps_exe = str(
            pathlib.Path(sys_root)
            / "System32"
            / "WindowsPowerShell"
            / "v1.0"
            / "powershell.exe"
        )
        mode_flag = "-Gpu" if backend == "cuda" else "-Cpu"
        cmd = [
            ps_exe,
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps1_path),
            "-AppRoot",
            str(root),
        ]
        bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip()
        if bundle_root and pathlib.Path(bundle_root).is_dir():
            cmd.extend(["-BundleRoot", bundle_root])
        cmd.append(mode_flag)
        if torch_only:
            cmd.append("-TorchOnly")
        cmd.extend(["-WaitPid", str(os.getpid())])
        popen_kwargs: dict[str, typing.Any] = {
            "cwd": str(root),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
            **subprocess_utils.windows_no_window_kwargs(),
        }
        subprocess.Popen(cmd, **popen_kwargs)

    def _schedule_window_close(self, cb: collections.abc.Callable[[], None]) -> None:
        timer = threading.Timer(0.35, cb)
        timer.daemon = True
        timer.start()

    def _run_uv_step(self, cmd: list[str], *, cwd: pathlib.Path) -> None:
        desktop_logs.log_event(self._logs, f"Running uv: {' '.join(cmd)}")
        proc = subprocess_utils.run_hidden(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_UV_REINSTALL_TIMEOUT_SEC,
            check=False,
        )
        if self._logs is not None:
            if proc.stdout:
                self._logs.append(proc.stdout, stream="stdout")
            if proc.stderr:
                self._logs.append(proc.stderr, stream="stderr")
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = detail[-1] if detail else f"exit code {proc.returncode}"
            raise RuntimeError(f"PyTorch update failed: {tail}")

    def _run_posix_switch(
        self,
        op_id: str,
        root: pathlib.Path,
        uv_bin: pathlib.Path,
        uv_backend: str,
        backend_label: str,
    ) -> None:
        req_path = root / "app" / "requirements-desktop.txt"
        bundled_py = resolve_bundled_python_bin()
        venv_dir = root / ".venv"
        venv_py = venv_dir / "bin" / "python"
        used_overlay_venv = False
        try:
            if backend_label == "cpu" and bundled_py is not None:
                # AppRun falls back to the bundled CPU runtime when the overlay
                # stamp is set to cpu or absent, avoiding redundant downloads.
                manifest = _load_bundle_manifest(root)
                stamp_id = str(manifest.get("stamp_id", "")).strip()
                if stamp_id and venv_dir.is_dir():
                    if not _write_portable_stamp(root, stamp_id, "cpu"):
                        raise RuntimeError(
                            "Failed to update portable runtime stamp for CPU switch."
                        )
                elif not update_portable_stamp_backend(root, "cpu"):
                    stamp_file = venv_dir / ".stepcovnet-stamp"
                    if stamp_file.is_file():
                        stamp_file.unlink()
            elif bundled_py is not None and _needs_fresh_overlay_venv(
                root,
                venv_py=venv_py,
                manifest_stamp_id=str(
                    _load_bundle_manifest(root).get("stamp_id", "")
                ).strip(),
            ):
                used_overlay_venv = True
                # First-time CUDA opt-in or post-upgrade AppImage refresh: install a
                # persistent Python under cache/uv_python so the overlay .venv never
                # symlinks into an ephemeral /tmp/.mount_* AppImage path and always
                # carries the current wheel + stamp_id.
                manifest = _load_bundle_manifest(root)
                py_ver = str(manifest.get("python_version", "3.13")).strip() or "3.13"
                wheel_name = str(manifest.get("wheel_filename", "")).strip()
                stamp_id = str(manifest.get("stamp_id", "")).strip()
                self._run_uv_step(
                    [str(uv_bin), "python", "install", py_ver],
                    cwd=root,
                )
                self._run_uv_step(
                    [
                        str(uv_bin),
                        "venv",
                        str(venv_dir),
                        "--python",
                        py_ver,
                        "--clear",
                    ],
                    cwd=root,
                )
                self._run_uv_step(
                    [
                        str(uv_bin),
                        "pip",
                        "install",
                        "--python",
                        str(venv_py),
                        "--torch-backend",
                        uv_backend,
                        "-r",
                        str(req_path),
                    ],
                    cwd=root,
                )
                wheel_path = root / "app" / wheel_name if wheel_name else None
                if wheel_path is not None and wheel_path.is_file():
                    self._run_uv_step(
                        [
                            str(uv_bin),
                            "pip",
                            "install",
                            "--python",
                            str(venv_py),
                            "--no-deps",
                            "--force-reinstall",
                            str(wheel_path),
                        ],
                        cwd=root,
                    )
                if stamp_id:
                    _write_portable_stamp(root, stamp_id, uv_backend)
                else:
                    _write_portable_stamp(root, f"overlay_py{py_ver}", uv_backend)
            else:
                target_py = str(venv_py) if venv_py.is_file() else sys.executable
                install_offline = backend_label.startswith("offline_")
                cmd = [str(uv_bin), "pip", "install", "--python", target_py]
                if not install_offline:
                    cmd.extend(
                        [
                            "--reinstall-package",
                            "torch",
                            "--reinstall-package",
                            "torchaudio",
                        ]
                    )
                cmd.extend(["--torch-backend", uv_backend, "-r", str(req_path)])
                self._run_uv_step(cmd, cwd=root)
                update_portable_stamp_backend(root, uv_backend)
                importlib.invalidate_caches()
            shutil.rmtree(root / "cache" / "uv_cache", ignore_errors=True)
            is_fresh_offline = backend_label.startswith("offline_")
            needs_restart = (not is_fresh_offline) or used_overlay_venv
            done_msg = (
                "Offline AI engine installed; restart StepCOVNet to apply."
                if is_fresh_offline and used_overlay_venv
                else "Offline AI engine installed and ready."
                if is_fresh_offline
                else "GPU acceleration installed; restart StepCOVNet to apply."
                if backend_label == "cuda"
                else "CPU runtime installed; restart StepCOVNet to apply."
            )
            desktop_logs.log_event(
                self._logs, f"Engine update [{op_id}] complete: {done_msg}"
            )
            self._finish_op(
                op_id,
                status="done",
                progress=1.0,
                restart_required=needs_restart,
                message=done_msg,
            )
        except Exception as exc:  # noqa: BLE001
            desktop_logs.log_exception(
                self._logs, f"Engine update [{op_id}] failed", exc
            )
            self._finish_op(
                op_id,
                status="error",
                error=str(exc),
                message="Acceleration update failed",
            )


__all__ = [
    "TorchBackendManager",
    "detect_nvidia_gpu",
    "get_acceleration_capabilities",
    "is_offline_engine_installed",
    "is_portable_runtime",
    "reset_nvidia_gpu_cache",
    "resolve_bundled_python_bin",
    "resolve_portable_uv_bin",
    "update_portable_stamp_backend",
]
