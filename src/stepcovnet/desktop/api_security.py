"""Path sanitization, file-manager reveal, HTML injection, and HTTP helpers."""

from __future__ import annotations

import collections.abc
import json
import os
import pathlib
import re
import string
import subprocess
import sys
import tempfile
import typing

from stepcovnet.core import wsl_gpu
from stepcovnet.desktop import state as desktop_state
from stepcovnet.generator import presets

SendJsonFn = collections.abc.Callable[[int, dict[str, typing.Any]], None]

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

DIALOG_KIND_ALLOWLIST: dict[str, str] = {
    "audio": "audio",
    "model": "model",
    "image": "image",
}
DIALOG_TITLE_ALLOWLIST: dict[str, str] = {
    "Select Audio File": "Select Audio File",
    "Select Audio Files": "Select Audio Files",
    "Select Output Folder": "Select Output Folder",
    "Select Auto-Save Folder": "Select Auto-Save Folder",
    "Select Batch Output Folder": "Select Batch Output Folder",
    "Save Chart To Folder": "Save Chart To Folder",
    "Select Audio Folder": "Select Audio Folder",
    "Select Models Folder": "Select Models Folder",
    "Select Model (.pt)": "Select Model (.pt)",
    "Select Cover Image": "Select Cover Image",
    "Select Banner Image": "Select Banner Image",
    "Select Background Image": "Select Background Image",
    "Export ZIP": "Export ZIP",
}


def lexical_abs_normpath(raw: str) -> str:
    """Return a lexically normalized absolute path without touching the filesystem.

    Args:
        raw: Raw path string.

    Returns:
        Normalized absolute path string.
    """
    p = pathlib.Path(raw)
    abs_p = p if p.is_absolute() else pathlib.Path.cwd() / p
    return os.path.normpath(str(abs_p))


def allowed_local_roots(state: desktop_state.DesktopState) -> tuple[str, ...]:
    """Return canonical allowed root directories for local Desktop Studio paths.

    Args:
        state: Active :class:`DesktopState` instance.

    Returns:
        Deduplicated tuple of allowed absolute root directory paths.
    """
    candidates: list[str] = [
        str(pathlib.Path.home()),
        tempfile.gettempdir(),
        str(state.app_root),
        str(state.cache_dir),
    ]
    if sys.platform == "win32":
        for drive in string.ascii_uppercase:
            drive_root = f"{drive}:\\"
            if pathlib.Path(drive_root).is_dir():
                candidates.append(drive_root)
    elif sys.platform == "darwin":
        candidates.append("/Volumes")
    else:
        candidates.extend(("/mnt", "/media", "/run/media"))
    roots: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        for variant in (
            lexical_abs_normpath(raw),
            os.path.normpath(os.path.realpath(raw)),
        ):
            if variant not in seen:
                seen.add(variant)
                roots.append(variant)
    return tuple(roots)


def validate_local_path(
    raw_path: str,
    *,
    allowed_roots: tuple[str, ...],
    field_name: str = "path",
) -> str:
    """Normalize ``raw_path`` and ensure it stays within ``allowed_roots``.

    Args:
        raw_path: Untrusted path string supplied by a request.
        allowed_roots: Canonical allowed root directory prefixes.
        field_name: Field label included in validation errors.

    Returns:
        Validated normalized local path string.

    Raises:
        ValueError: If the path is empty, UNC, contains NUL bytes, or escapes
            ``allowed_roots``.
    """
    clean = str(raw_path or "").strip()
    if not clean or "\x00" in clean:
        raise ValueError(f"Invalid {field_name}.")
    if clean.startswith("\\\\") or clean.startswith("//"):
        raise ValueError(f"Network UNC paths are not allowed for {field_name}.")
    if clean == "~":
        clean = str(pathlib.Path.home())
    elif clean.startswith(("~/", "~\\")):
        suffix = re.sub(r"^[/\\]+", "", clean[2:])
        clean = f"{pathlib.Path.home()}{os.sep}{suffix}"
    p = pathlib.Path(clean)
    abs_p = p if p.is_absolute() else pathlib.Path.cwd() / p
    normalized = os.path.normpath(str(abs_p))
    for root in allowed_roots:
        if normalized == root:
            return os.path.normpath(os.path.realpath(root))
        prefix = root if root.endswith(os.sep) else root + os.sep
        if normalized.startswith(prefix):
            resolved = os.path.normpath(os.path.realpath(normalized))
            for cand_root in allowed_roots:
                real_root = os.path.normpath(os.path.realpath(cand_root))
                if resolved == real_root:
                    return real_root
                real_prefix = (
                    real_root if real_root.endswith(os.sep) else real_root + os.sep
                )
                if resolved.startswith(real_prefix):
                    return resolved
            break
    raise ValueError(f"Path outside allowed local directories for {field_name}.")


def validate_preset_name(raw_preset: object) -> str:
    """Validate ``raw_preset`` against known built-in preset identifiers.

    Args:
        raw_preset: Untrusted preset identifier value.

    Returns:
        Validated preset identifier string.

    Raises:
        ValueError: If the preset name is not in the known allowlist.
    """
    clean = str(raw_preset or "").strip() or "default"
    allowed = {presets.CUSTOM_PRESET_NAME, "default", *presets.list_presets()}
    if clean not in allowed:
        raise ValueError(f"Unknown preset: {clean!r}.")
    return clean


def sanitize_prefs_patch(
    body: dict[str, typing.Any],
    *,
    allowed_roots: tuple[str, ...],
) -> dict[str, typing.Any]:
    """Validate optional path and preset fields inside a ``POST /api/prefs`` patch.

    Args:
        body: Raw JSON request mapping.
        allowed_roots: Canonical allowed root directories.

    Returns:
        Sanitized shallow copy of ``body``.
    """
    sanitized = dict(body)
    raw_saved = sanitized.get("saved_output_dir")
    if isinstance(raw_saved, str) and raw_saved.strip():
        sanitized["saved_output_dir"] = validate_local_path(
            raw_saved, allowed_roots=allowed_roots, field_name="saved_output_dir"
        )
    raw_settings = sanitized.get("settings")
    if isinstance(raw_settings, dict):
        clean_settings = dict(raw_settings)
        if "preset" in clean_settings and clean_settings["preset"] is not None:
            clean_settings["preset"] = validate_preset_name(clean_settings["preset"])
        for key in ("onset_model_path", "arrow_model_path"):
            raw_val = clean_settings.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                clean_settings[key] = validate_local_path(
                    raw_val, allowed_roots=allowed_roots, field_name=key
                )
        sanitized["settings"] = clean_settings
    return sanitized


def host_subprocess_env() -> dict[str, str] | None:
    """Return host env with AppImage ``usr/lib`` stripped from ``LD_LIBRARY_PATH``."""
    orig_ld = os.environ.get("STEPCOVNET_ORIG_LD_LIBRARY_PATH")
    if orig_ld is None:
        return None
    env = dict(os.environ)
    if orig_ld:
        env["LD_LIBRARY_PATH"] = orig_ld
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


def reveal_in_file_manager(target_path: str | pathlib.Path) -> bool:
    """Open the OS file manager displaying ``target_path``.

    Args:
        target_path: Existing file or directory path to reveal.

    Returns:
        ``True`` if the platform opener was invoked, ``False`` otherwise.
    """
    raw = str(target_path)
    if raw.startswith("\\\\") or raw.startswith("//"):
        return False
    path = pathlib.Path(raw)
    if not path.exists():
        return False
    target = path if path.is_dir() else path.parent
    try:
        if sys.platform.startswith("win"):
            if path.is_file():
                subprocess.Popen(["explorer", f"/select,{path}"])
            else:
                os.startfile(str(target))  # type: ignore[attr-defined]  # noqa: S606
            return True
        if sys.platform == "darwin":
            if path.is_file():
                subprocess.Popen(["open", "-R", str(path)])
            else:
                subprocess.Popen(["open", str(target)])
            return True
        if wsl_gpu.is_running_in_wsl():
            wslpath = subprocess.run(
                ["wslpath", "-w", str(target)],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if wslpath.returncode == 0 and wslpath.stdout.strip():
                subprocess.Popen(["explorer.exe", wslpath.stdout.strip()])
                return True
        host_env = host_subprocess_env()
        if host_env is not None:
            subprocess.Popen(["xdg-open", str(target)], env=host_env)
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return True
    except OSError:
        return False


def json_for_inline_script(payload: typing.Any) -> str:
    """Return ``payload`` JSON-encoded safely for an inline HTML ``<script>``.

    Args:
        payload: JSON-serializable object to embed inside a ``<script>`` tag.

    Returns:
        JSON string with HTML/JS-breaking characters escaped.
    """
    return (
        json.dumps(payload, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def inject_token_into_html(
    html: str,
    token: str,
    *,
    dev_reload: bool = False,
    bootstrap: dict[str, typing.Any] | None = None,
) -> str:
    """Inject session token, bootstrap state, and optional dev reload into HTML.

    Args:
        html: Raw HTML document string.
        token: Per-launch session token string.
        dev_reload: Whether to append the dev-mode auto-reload poller.
        bootstrap: Optional initial bootstrap JSON payload.

    Returns:
        Modified HTML document containing the injected inline ``<script>``.
    """
    bootstrap_js = (
        f"window.__STEPCOVNET_BOOTSTRAP__={json_for_inline_script(bootstrap)};"
        if bootstrap is not None
        else ""
    )
    reload_js = (
        ";(function(){var s=null;setInterval(function(){"
        "fetch('/api/dev/stamp',{headers:{"
        "'X-StepCOVNet-Token':window.__STEPCOVNET_TOKEN__||''}})"
        ".then(function(r){if(r.status===401){window.location.reload();return null;}"
        "return r.ok?r.json():null;})"
        ".then(function(d){if(!d||!d.stamp)return;if(s===null){s=d.stamp;}"
        "else if(d.stamp!==s){window.location.reload();}}).catch(function(){});"
        "},1000);})();"
        if dev_reload
        else ""
    )
    snippet = (
        f"<script>window.__STEPCOVNET_TOKEN__={json_for_inline_script(token)};"
        f"{bootstrap_js}{reload_js}</script>"
    )
    lower = html.lower()
    head_close = lower.find("</head>")
    if head_close != -1:
        return f"{html[:head_close]}{snippet}{html[head_close:]}"
    return f"{snippet}{html}"


def parse_range_header(
    header_val: str,
    total_size: int,
) -> tuple[int, int] | None:
    """Parse an HTTP ``Range: bytes=...`` header for a file of ``total_size``.

    Args:
        header_val: Raw ``Range`` header value.
        total_size: Total length of the target file in bytes.

    Returns:
        Inclusive ``(start, end)`` byte range, or ``None`` if invalid/unsatisfiable.
    """
    if total_size <= 0:
        return None
    match = _RANGE_RE.match(header_val.strip())
    if not match:
        return None
    raw_start, raw_end = match.group(1), match.group(2)
    if not raw_start and not raw_end:
        return None
    if not raw_start:
        suffix = int(raw_end)
        if suffix <= 0:
            return None
        start = max(0, total_size - suffix)
        return (start, total_size - 1)
    start = int(raw_start)
    end = int(raw_end) if raw_end else total_size - 1
    if start >= total_size or end < start:
        return None
    return (start, min(end, total_size - 1))


def format_sse(event_name: str, payload: dict[str, typing.Any]) -> bytes:
    """Return one Server-Sent Event frame serialized as UTF-8 bytes.

    Args:
        event_name: SSE ``event:`` header name.
        payload: JSON-serializable event payload dictionary.

    Returns:
        UTF-8 encoded SSE frame terminated by a blank line.
    """
    body = json.dumps(payload, separators=(",", ":"))
    return f"event: {event_name}\ndata: {body}\n\n".encode()


__all__ = [
    "DIALOG_KIND_ALLOWLIST",
    "DIALOG_TITLE_ALLOWLIST",
    "SendJsonFn",
    "allowed_local_roots",
    "format_sse",
    "host_subprocess_env",
    "inject_token_into_html",
    "json_for_inline_script",
    "lexical_abs_normpath",
    "parse_range_header",
    "reveal_in_file_manager",
    "sanitize_prefs_patch",
    "validate_local_path",
    "validate_preset_name",
]
