"""Systemd user timer, validation, git config toggle, and status reporting."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

DEFAULT_WORKSPACE_REMOTE = "gdrive:StepCOVNet/workspace_sync"
DRIVE_SYNC_GIT_CONFIG_KEY = "stepcovnet.driveSync"
SYSTEMD_UNIT_NAME = "stepcovnet-drive-sync"
DEFAULT_TIMER_INTERVAL = "10min"

_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029]")
_TIMESPAN_RE = re.compile(r"^[1-9]\d*(?:ms|s|sec|min|m|h|hr|d|w)$")
_WIN_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z]:[/\\]*$")


def atomic_write_text(dest: pathlib.Path, content: str) -> None:
    """Atomically write UTF-8 text to ``dest`` via a unique temp file.

    Args:
        dest: Target file path.
        content: UTF-8 string payload to write.

    Raises:
        Exception: Propagates any filesystem write or atomic replace error.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(content)
        tmp_path.chmod(0o644)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def validate_no_control_chars(value: str, *, field_name: str) -> str:
    """Reject empty strings or control/line-separator chars in path/CLI fields.

    Args:
        value: Raw input string.
        field_name: Field label included in error messages.

    Returns:
        Validated string.

    Raises:
        ValueError: If ``value`` is empty or contains control/line-break chars.
    """
    if not value or _CTRL_CHARS_RE.search(value):
        raise ValueError(
            f"Invalid {field_name}: must be non-empty and contain no control characters."
        )
    return value


def validate_remote_path(remote: str, *, field_name: str = "remote") -> str:
    """Validate an rclone remote path against roots, traversal, and option injection.

    Args:
        remote: Remote path string (e.g. ``gdrive:StepCOVNet/workspace_sync``).
        field_name: Parameter name included in error messages.

    Returns:
        Trimmed, validated remote path string.

    Raises:
        ValueError: If ``remote`` is empty, starts with ``-``, targets a root
            (``/``, ``C:/``, ``gdrive:``), contains ``..`` segments, or has
            control characters.
    """
    cleaned = remote.strip()
    validate_no_control_chars(cleaned, field_name=field_name)
    if cleaned.startswith("-"):
        raise ValueError(f"Invalid {field_name} {remote!r}: must not start with '-'.")
    if not cleaned.rstrip("/\\") or _WIN_DRIVE_ROOT_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid {field_name} {remote!r}: must target a subdirectory, not a root."
        )
    if ":" in cleaned:
        _, remote_sub = cleaned.split(":", 1)
        if not remote_sub.strip("/\\"):
            raise ValueError(
                f"Invalid {field_name} {remote!r}: remote path must include a subfolder."
            )
    if any(
        ".." in pathlib.PurePosixPath(seg.replace("\\", "/")).parts
        for seg in cleaned.split(":")
    ):
        raise ValueError(
            f"Invalid {field_name} {remote!r}: must not contain '..' segments."
        )
    return cleaned


def validate_timer_interval(interval: str) -> str:
    """Validate a systemd ``OnUnitActiveSec`` timespan token.

    Args:
        interval: Timespan string such as ``"10min"`` or ``"30s"``.

    Returns:
        Trimmed, validated interval string.

    Raises:
        ValueError: If ``interval`` does not match a strict systemd timespan.
    """
    cleaned = interval.strip()
    if not _TIMESPAN_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid systemd interval {interval!r}: expected e.g. '10min', '30s', '1h'."
        )
    return cleaned


def default_state_dir(
    *,
    repo_root: pathlib.Path | None = None,
    remote_base: str | None = None,
    home_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Return local cache dir for bisync state, scoped per ``(repo_root, remote)``.

    Args:
        repo_root: Optional repository root to isolate clones/worktrees.
        remote_base: Optional Drive remote base to isolate multiple remotes.
        home_dir: Optional user home override (defaults to ``Path.home()``).

    Returns:
        Absolute state directory path under ``~/.cache/stepcovnet/drive_sync``.
    """
    base = home_dir if home_dir is not None else pathlib.Path.home()
    root = base / ".cache" / "stepcovnet" / "drive_sync"
    if repo_root is None and remote_base is None:
        return root
    key_repo = str(repo_root.resolve()) if repo_root is not None else ""
    key_remote = (remote_base or "").strip().rstrip("/")
    digest = hashlib.sha256(f"{key_repo}\0{key_remote}".encode()).hexdigest()[:16]
    return root / digest


def _is_executable_file(path: pathlib.Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def resolve_rclone_binary(
    explicit: str | None = None, *, home_dir: pathlib.Path | None = None
) -> str:
    """Locate an executable ``rclone`` binary without importing ML packages.

    Args:
        explicit: Optional explicit command name or path to ``rclone``.
        home_dir: Optional user home override for ``~/.local/bin/rclone``.

    Returns:
        Resolved executable path string.

    Raises:
        ValueError: If ``explicit`` starts with ``-`` or has control chars.
        FileNotFoundError: If an executable ``rclone`` binary cannot be located.
    """
    if explicit is not None:
        clean_explicit = validate_no_control_chars(
            explicit.strip(), field_name="rclone_bin"
        )
        if clean_explicit.startswith("-"):
            raise ValueError(
                f"Invalid rclone_bin {explicit!r}: must not start with '-'."
            )
        found = shutil.which(clean_explicit)
        if found:
            return found
        explicit_path = pathlib.Path(clean_explicit)
        if _is_executable_file(explicit_path):
            return str(explicit_path)
        raise FileNotFoundError(f"Executable rclone binary not found: {explicit}")
    for name in ("rclone", "rclone.exe"):
        found = shutil.which(name)
        if found:
            return found
    base = home_dir if home_dir is not None else pathlib.Path.home()
    local_cand = base / ".local" / "bin" / "rclone"
    if _is_executable_file(local_cand):
        return str(local_cand)
    raise FileNotFoundError(
        "Executable rclone binary not found on PATH or ~/.local/bin/rclone. "
        "Run `bash scripts/colab_cloud_bootstrap.sh` or install rclone first."
    )


def _escape_systemd_arg(value: str, *, field_name: str) -> str:
    """Quote and escape a single argument for systemd ``ExecStart=``.

    Args:
        value: Raw argument value.
        field_name: Parameter name used in validation error messages.

    Returns:
        Double-quoted systemd argument with ``\\``, ``"``, ``%``, and ``$`` escaped.
    """
    clean = validate_no_control_chars(value, field_name=field_name)
    escaped = (
        clean.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("%", "%%")
        .replace("$", "$$")
    )
    return f'"{escaped}"'


def _escape_systemd_path_value(value: str, *, field_name: str) -> str:
    """Escape a value used in systemd ``WorkingDirectory=``.

    Args:
        value: Raw filesystem path string.
        field_name: Parameter name used in validation error messages.

    Returns:
        Validated path string with ``%`` doubled for systemd specifier safety.

    Raises:
        ValueError: If ``value`` ends with a trailing backslash (systemd line join).
    """
    clean = validate_no_control_chars(value, field_name=field_name)
    if clean.endswith("\\"):
        raise ValueError(
            f"Invalid {field_name}: must not end with a trailing backslash."
        )
    return clean.replace("%", "%%")


def render_systemd_units(
    *,
    repo_root: pathlib.Path,
    python_bin: str,
    remote_base: str = DEFAULT_WORKSPACE_REMOTE,
    interval: str = DEFAULT_TIMER_INTERVAL,
    rclone_bin: str | None = None,
) -> tuple[str, str]:
    """Render safe ``systemd --user`` service and timer units for background sync.

    Args:
        repo_root: Absolute repository root directory.
        python_bin: Python executable path used to launch the sync script.
        remote_base: Workspace Drive remote passed via ``--remote``.
        interval: Validated ``OnUnitActiveSec`` cadence (e.g. ``"10min"``).
        rclone_bin: Optional explicit rclone path forwarded to ``--rclone-bin``.

    Returns:
        Tuple ``(service_text, timer_text)``.

    Raises:
        ValueError: If ``rclone_bin`` starts with ``-`` or inputs fail validation.
    """
    clean_remote = validate_remote_path(remote_base, field_name="remote_base")
    clean_interval = validate_timer_interval(interval)
    resolved_root = str(repo_root.resolve())
    script_path = str((repo_root / "scripts" / "workspace_drive_sync.py").resolve())

    exec_parts = [
        _escape_systemd_arg(python_bin, field_name="python_bin"),
        _escape_systemd_arg(script_path, field_name="script_path"),
        "--sync",
        "--repo-root",
        _escape_systemd_arg(resolved_root, field_name="repo_root"),
        "--remote",
        _escape_systemd_arg(clean_remote, field_name="remote_base"),
    ]
    if rclone_bin is not None:
        clean_rclone = validate_no_control_chars(
            rclone_bin.strip(), field_name="rclone_bin"
        )
        if clean_rclone.startswith("-"):
            raise ValueError(
                f"Invalid rclone_bin {rclone_bin!r}: must not start with '-'."
            )
        exec_parts.extend(
            ["--rclone-bin", _escape_systemd_arg(clean_rclone, field_name="rclone_bin")]
        )
    wd = _escape_systemd_path_value(resolved_root, field_name="repo_root")
    service = (
        "[Unit]\n"
        "Description=StepCOVNet Google Drive workspace bisync\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"WorkingDirectory={wd}\n"
        f"ExecStart={' '.join(exec_parts)}\n"
        "Nice=15\n"
        "IOSchedulingClass=best-effort\n"
    )
    timer = (
        "[Unit]\n"
        "Description=Periodic StepCOVNet Google Drive workspace bisync\n\n"
        "[Timer]\n"
        "OnBootSec=2min\n"
        f"OnUnitActiveSec={clean_interval}\n"
        "RandomizedDelaySec=30s\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    return service, timer


def install_systemd_timer(
    *,
    repo_root: pathlib.Path,
    python_bin: str | None = None,
    remote_base: str = DEFAULT_WORKSPACE_REMOTE,
    interval: str = DEFAULT_TIMER_INTERVAL,
    rclone_bin: str | None = None,
    home_dir: pathlib.Path | None = None,
) -> bool:
    """Install and enable the ``systemd --user`` periodic Drive sync timer.

    Args:
        repo_root: Absolute repository root directory.
        python_bin: Python executable path (defaults to ``sys.executable``).
        remote_base: Workspace Drive remote base path.
        interval: Timer interval string (default ``"10min"``).
        rclone_bin: Optional explicit rclone path forwarded to the unit.
        home_dir: Optional user home directory override.

    Returns:
        ``True`` if unit files were installed and enabled via ``systemctl --user``,
        ``False`` when ``systemctl`` is unavailable or fails.
    """
    clean_interval = validate_timer_interval(interval)
    home = home_dir if home_dir is not None else pathlib.Path.home()
    unit_dir = home / ".config" / "systemd" / "user"
    service_text, timer_text = render_systemd_units(
        repo_root=repo_root,
        python_bin=python_bin or sys.executable,
        remote_base=remote_base,
        interval=clean_interval,
        rclone_bin=rclone_bin,
    )
    atomic_write_text(unit_dir / f"{SYSTEMD_UNIT_NAME}.service", service_text)
    atomic_write_text(unit_dir / f"{SYSTEMD_UNIT_NAME}.timer", timer_text)
    if shutil.which("systemctl") is None:
        print(
            "[workspace_drive_sync] Wrote systemd unit files, but systemctl is not "
            "available on this host.",
            file=sys.stderr,
        )
        return False
    for args in (
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", f"{SYSTEMD_UNIT_NAME}.timer"],
    ):
        res = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(
                f"[workspace_drive_sync] {' '.join(args)} failed: {res.stderr.strip()}",
                file=sys.stderr,
            )
            return False
    print(
        f"[workspace_drive_sync] Installed and enabled {SYSTEMD_UNIT_NAME}.timer "
        f"(every {clean_interval})."
    )
    return True


def uninstall_systemd_timer(*, home_dir: pathlib.Path | None = None) -> int:
    """Disable and remove the ``systemd --user`` Drive sync unit files.

    Args:
        home_dir: Optional user home directory override.

    Returns:
        ``0`` on success, or non-zero if ``systemctl --user daemon-reload`` fails.
    """
    home = home_dir if home_dir is not None else pathlib.Path.home()
    unit_dir = home / ".config" / "systemd" / "user"
    has_systemctl = shutil.which("systemctl") is not None
    if has_systemctl:
        subprocess.run(
            ["systemctl", "--user", "disable", "--now", f"{SYSTEMD_UNIT_NAME}.timer"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    for suffix in (".timer", ".service"):
        (unit_dir / f"{SYSTEMD_UNIT_NAME}{suffix}").unlink(missing_ok=True)
    if has_systemctl:
        reload_res = subprocess.run(
            ["systemctl", "--user", "daemon-reload"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if reload_res.returncode != 0:
            print(
                f"[workspace_drive_sync] systemctl daemon-reload failed: "
                f"{reload_res.stderr.strip()}",
                file=sys.stderr,
            )
            return int(reload_res.returncode)
    print(f"[workspace_drive_sync] Removed {SYSTEMD_UNIT_NAME} systemd user timer.")
    return 0


def set_git_drive_sync_enabled(repo_root: pathlib.Path, *, enabled: bool) -> bool:
    """Toggle repo-local ``git config --local stepcovnet.driveSync``.

    Args:
        repo_root: Repository root directory.
        enabled: ``True`` to opt into background hook sync, ``False`` to disable.

    Returns:
        ``True`` if ``git config`` succeeded.
    """
    val = "true" if enabled else "false"
    res = subprocess.run(
        ["git", "config", "--local", "--bool", DRIVE_SYNC_GIT_CONFIG_KEY, val],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def print_status(
    *,
    repo_root: pathlib.Path,
    remote_base: str = DEFAULT_WORKSPACE_REMOTE,
    home_dir: pathlib.Path | None = None,
    state_dir: pathlib.Path | None = None,
) -> int:
    """Print Drive auto-sync configuration, timer state, and last sync summary.

    Args:
        repo_root: Repository root directory.
        remote_base: Validated workspace Drive remote used to locate scoped state.
        home_dir: Optional user home override.
        state_dir: Optional explicit state directory override.

    Returns:
        Always returns ``0``.
    """
    clean_remote = validate_remote_path(remote_base, field_name="remote_base")
    resolved_state = (
        state_dir
        if state_dir is not None
        else default_state_dir(
            repo_root=repo_root, remote_base=clean_remote, home_dir=home_dir
        )
    )
    git_cfg = subprocess.run(
        ["git", "config", "--local", "--bool", "--get", DRIVE_SYNC_GIT_CONFIG_KEY],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    hook_state = git_cfg.stdout.strip() if git_cfg.returncode == 0 else "unset"
    timer_state = "unavailable"
    if shutil.which("systemctl") is not None:
        st = subprocess.run(
            ["systemctl", "--user", "is-active", f"{SYSTEMD_UNIT_NAME}.timer"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        timer_state = (st.stdout or st.stderr).strip() or f"rc={st.returncode}"
    print(f"[workspace_drive_sync] git {DRIVE_SYNC_GIT_CONFIG_KEY}: {hook_state}")
    print(
        f"[workspace_drive_sync] systemd timer ({SYSTEMD_UNIT_NAME}.timer): "
        f"{timer_state}"
    )

    status_path = resolved_state / "status.json"
    if not status_path.is_file():
        print("[workspace_drive_sync] last run: never (run --init first)")
        return 0
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[workspace_drive_sync] last run: unreadable status ({exc})")
        return 0
    if not isinstance(data, dict):
        print("[workspace_drive_sync] last run: malformed status payload")
        return 0
    print(
        f"[workspace_drive_sync] last run: {data.get('timestamp_utc')} "
        f"mode={data.get('mode')} ok={data.get('ok')} "
        f"duration={data.get('duration_sec')}s"
    )
    for item in data.get("pairs", []):
        if not isinstance(item, dict):
            continue
        tag = "OK" if item.get("returncode") == 0 else f"ERR({item.get('returncode')})"
        tail = f" -- {item['stderr_tail']}" if item.get("stderr_tail") else ""
        print(
            f"  [{tag:7s}] {item.get('elapsed_sec', 0):5.2f}s  {item.get('name')}{tail}"
        )
    return 0


__all__ = [
    "DEFAULT_TIMER_INTERVAL",
    "DEFAULT_WORKSPACE_REMOTE",
    "DRIVE_SYNC_GIT_CONFIG_KEY",
    "SYSTEMD_UNIT_NAME",
    "atomic_write_text",
    "default_state_dir",
    "install_systemd_timer",
    "print_status",
    "render_systemd_units",
    "resolve_rclone_binary",
    "set_git_drive_sync_enabled",
    "uninstall_systemd_timer",
    "validate_no_control_chars",
    "validate_remote_path",
    "validate_timer_interval",
]
