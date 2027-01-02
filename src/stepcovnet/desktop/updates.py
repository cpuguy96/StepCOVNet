"""Superseded release-checkpoint cleanup and cached in-app update checks."""

from __future__ import annotations

import collections.abc
import contextlib
import importlib.metadata
import json
import math
import os
import pathlib
import re
import time
import tomllib
import typing
import urllib.parse
import urllib.request
import webbrowser

from stepcovnet.core import download_cancel, preset_validators, pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.generator import presets

DEFAULT_RELEASES_API_URL: str = (
    "https://api.github.com/repos/cpuguy96/StepCOVNet/releases/latest"
)
DEFAULT_DOWNLOAD_PAGE_URL: str = "https://stepcov.net/download"
DEFAULT_MS_STORE_URL: str = "https://apps.microsoft.com/detail/9PM43QZT7GFH?mode=direct"
UPDATE_CHECK_URL_ENV_VAR: str = "STEPCOVNET_UPDATE_CHECK_URL"
DISABLE_UPDATE_CHECK_ENV_VAR: str = "STEPCOVNET_DISABLE_UPDATE_CHECK"
RELEASE_CHANNEL_ENV_VAR: str = "STEPCOVNET_RELEASE_CHANNEL"
BUNDLE_ROOT_ENV_VAR: str = "STEPCOVNET_BUNDLE_ROOT"
UPDATE_CACHE_FILENAME: str = "update_check.json"
UPDATE_CACHE_TTL_SEC: float = 6.0 * 3600.0
_MAX_RELEASE_JSON_BYTES: int = 256 * 1024
_RELEASE_WEIGHT_EXTS: frozenset[str] = frozenset(
    {".pt", ".ckpt", ".safetensors", ".part"}
)
_DISABLED_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_SEMVER_RE = re.compile(
    r"^[vV]?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?"
    r"(?P<pre>(?:[-.]?(?:a|alpha|b|beta|rc|dev|post)[\w.-]*)|(?:-[\w.-]+))?"
    r"(?:\+[\w.-]+)?$"
)
_MS_STORE_PRODUCT_ID: str = "9PM43QZT7GFH"


def _is_reparse_or_symlink(path: pathlib.Path) -> bool:
    """Return ``True`` for POSIX/Windows symlinks and Windows NTFS junctions."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def is_portable_or_bundled_root(app_root: str | pathlib.Path) -> bool:
    """Return ``True`` when ``app_root`` is an installed/portable desktop bundle."""
    root = pathlib.Path(app_root)
    return (
        desktop_accel.is_portable_runtime(root)
        or (root / desktop_launch.BUNDLE_MANIFEST_REL.as_posix()).is_file()
    )


def prune_superseded_release_checkpoints(
    app_root: str | pathlib.Path,
    *,
    custom_paths: collections.abc.Iterable[str | pathlib.Path] = (),
    only_if_portable: bool = True,
) -> tuple[int, int]:
    """Delete old unreferenced checkpoints under ``<app_root>/models/release/``.

    Preserves every checkpoint referenced by any active generation preset, any
    user-configured custom checkpoint path, and everything under
    ``models/imported/``. Never traverses symlinks or Windows NTFS junctions,
    and aborts without deleting anything if any active preset fails to load.

    Args:
        app_root: Portable or repository root directory.
        custom_paths: Optional user-selected custom checkpoint paths to protect.
        only_if_portable: When ``True`` (default), skips non-portable dev
            checkouts so research weights in a git repo are never pruned.

    Returns:
        Tuple of ``(removed_files, freed_bytes)``.
    """
    root = pathlib.Path(app_root).resolve()
    if only_if_portable and not is_portable_or_bundled_root(root):
        return 0, 0

    raw_models_root = root / "models"
    raw_release_dir = raw_models_root / "release"
    if (
        _is_reparse_or_symlink(raw_models_root)
        or _is_reparse_or_symlink(raw_release_dir)
        or not raw_release_dir.is_dir()
    ):
        return 0, 0

    preset_names = presets.list_presets(app_root=root)
    if not preset_names:
        return 0, 0

    active_paths: set[pathlib.Path] = set()
    for name in preset_names:
        try:
            loaded = presets.load_preset(name, app_root=root)
        except (FileNotFoundError, ValueError, OSError):
            # Abort safely if any active preset cannot be loaded.
            return 0, 0
        rels: list[str] = [
            spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)
        ]
        if loaded.stage1.combiner_path:
            rels.append(loaded.stage1.combiner_path)
        if loaded.stage2.meta_stacker_path:
            rels.append(loaded.stage2.meta_stacker_path)
        kp_paths, _ = preset_validators.resolve_kind_planner_spec(
            loaded.stage2.decoding.get("selection_kind_planner_path"),
            loaded.stage2.decoding.get("selection_kind_planner_paths"),
            loaded.stage2.decoding.get("selection_kind_planner_weights"),
        )
        rels.extend(kp_paths)
        lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
        if lv_path:
            rels.append(str(lv_path))
        for rel in rels:
            pure = pathlib.PurePosixPath(rel.replace("\\", "/"))
            if pure.is_absolute() or ".." in pure.parts:
                continue
            try:
                active_paths.add((root / pure.as_posix()).resolve())
            except OSError:
                continue

    for raw_custom in custom_paths:
        text = str(raw_custom or "").strip()
        if not text:
            continue
        with contextlib.suppress(OSError):
            active_paths.add(pathlib.Path(text).resolve())

    release_root = raw_release_dir.resolve()
    removed = 0
    freed = 0
    dirs_to_check: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(
        raw_release_dir, topdown=True, followlinks=False
    ):
        cur = pathlib.Path(dirpath)
        kept_subdirs: list[str] = []
        for dname in dirnames:
            sub = cur / dname
            if not _is_reparse_or_symlink(sub):
                kept_subdirs.append(dname)
                dirs_to_check.append(sub)
        dirnames[:] = kept_subdirs
        for fname in filenames:
            fp = cur / fname
            if _is_reparse_or_symlink(fp):
                continue
            if fp.suffix.lower() not in _RELEASE_WEIGHT_EXTS:
                continue
            try:
                resolved_fp = fp.resolve()
                resolved_fp.relative_to(release_root)
            except (OSError, ValueError):
                continue
            if resolved_fp in active_paths:
                continue
            try:
                size = int(fp.stat().st_size)
            except OSError:
                size = 0
            try:
                fp.unlink(missing_ok=True)
                removed += 1
                freed += size
            except OSError:
                continue

    for sub_dir in reversed(dirs_to_check):
        with contextlib.suppress(OSError):
            sub_dir.rmdir()
    return removed, freed


def resolve_release_channel(app_root: str | pathlib.Path | None = None) -> str:
    """Return ``"nightly"`` or ``"stable"`` for the active desktop installation.

    Checks ``STEPCOVNET_RELEASE_CHANNEL`` first, then ``app/bundle_manifest.json``
    under ``STEPCOVNET_BUNDLE_ROOT`` (MSIX read-only payload), ``app_root``, and
    ``STEPCOVNET_APP_ROOT``. Defaults to ``"stable"`` when absent or unreadable.
    """
    env_channel = os.environ.get(RELEASE_CHANNEL_ENV_VAR, "").strip().lower()
    if env_channel in {"nightly", "stable"}:
        return env_channel

    roots: list[pathlib.Path] = []
    bundle_root = os.environ.get(BUNDLE_ROOT_ENV_VAR, "").strip()
    if bundle_root:
        roots.append(pathlib.Path(bundle_root))
    if app_root is not None and str(app_root).strip():
        roots.append(pathlib.Path(app_root))
    env_app_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if env_app_root:
        roots.append(pathlib.Path(env_app_root))

    seen: set[str] = set()
    for root in roots:
        norm_key = os.path.normpath(str(root))
        if norm_key in seen:
            continue
        seen.add(norm_key)
        manifest = root / desktop_launch.BUNDLE_MANIFEST_REL.as_posix()
        if not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            raw_chan = str(data.get("release_channel") or "").strip().lower()
            if raw_chan == "nightly":
                return "nightly"
            if raw_chan == "stable":
                return "stable"
    return "stable"


def get_installed_version(app_root: str | pathlib.Path | None = None) -> str:
    """Return the installed StepCOVNet version string."""
    if app_root is not None:
        root = pathlib.Path(app_root)
        manifest = root / desktop_launch.BUNDLE_MANIFEST_REL.as_posix()
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                raw_ver = data.get("version") if isinstance(data, dict) else None
                ver = raw_ver.strip() if isinstance(raw_ver, str) else ""
                if ver:
                    return ver
            except (OSError, ValueError):
                pass
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            try:
                with pyproject.open("rb") as fh:
                    parsed = tomllib.load(fh)
                project = parsed.get("project")
                raw_ver = project.get("version") if isinstance(project, dict) else None
                ver = raw_ver.strip() if isinstance(raw_ver, str) else ""
                if ver:
                    return ver
            except (OSError, ValueError):
                pass
    try:
        ver = importlib.metadata.version("stepcovnet").strip()
        if ver:
            return ver
    except importlib.metadata.PackageNotFoundError:
        pass
    return "0.0.0"


def parse_semver(raw: str) -> tuple[int, int, int, int] | None:
    """Parse ``raw`` into ``(major, minor, patch, is_final)`` or ``None``.

    ``is_final`` is ``1`` for final releases and ``0`` for prereleases so
    ``2.1.2-rc1`` compares strictly lower than ``2.1.2``.
    """
    match = _SEMVER_RE.match(str(raw or "").strip())
    if match is None:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch") or 0)
    is_final = 0 if match.group("pre") else 1
    return (major, minor, patch, is_final)


def is_newer_version(latest: str, current: str) -> bool:
    """Return ``True`` when ``latest`` is strictly newer than ``current``."""
    parsed_latest = parse_semver(latest)
    parsed_current = parse_semver(current)
    if parsed_latest is None or parsed_current is None:
        return False
    return parsed_latest > parsed_current


def detect_install_channel() -> str:
    """Detect whether this desktop session was launched from Microsoft Store MSIX."""
    if os.environ.get("STEPCOVNET_MSIX", "").strip() == "1":
        return "msix"
    bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip().lower()
    if "windowsapps" in bundle_root:
        return "msix"
    return "direct"


def validate_external_update_url(url: str) -> str:
    """Validate that an external update link targets an allowlisted StepCOVNet host."""
    clean = str(url or "").strip()
    if not clean or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean):
        raise ValueError("Unsupported external URL.")
    parsed = urllib.parse.urlparse(clean)
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
    ):
        raise ValueError("Unsupported external URL.")
    host = (parsed.hostname or "").lower()
    if not host or parsed.netloc.lower() != host or parsed.params:
        raise ValueError("Unsupported external URL.")
    raw_path = parsed.path or "/"
    unquoted = urllib.parse.unquote(raw_path)
    if "\\" in raw_path or "\\" in unquoted:
        raise ValueError("Unsupported external URL.")
    segments = [seg for seg in unquoted.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError("Unsupported external URL.")
    if host == "stepcov.net":
        return clean
    if host == "apps.microsoft.com" and segments == ["detail", _MS_STORE_PRODUCT_ID]:
        return clean
    if (
        host == "github.com"
        and len(segments) >= 2
        and segments[0] == "cpuguy96"
        and segments[1] == "StepCOVNet"
    ):
        return clean
    raise ValueError("Unsupported external URL.")


def open_external_update_url(url: str) -> bool:
    """Open a validated StepCOVNet update URL in the user's default web browser."""
    validated = validate_external_update_url(url)
    try:
        return bool(webbrowser.open(validated, new=2))
    except OSError:
        return False


def _validate_update_api_url(url: str) -> str:
    """Validate the release-metadata API URL (HTTPS, or loopback HTTP in tests)."""
    parsed = urllib.parse.urlparse(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return url.strip()
    if scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return url.strip()
    raise ValueError(f"Unsupported update check URL scheme/host: {url!r}")


def _extract_release_summary(body: object) -> str:
    """Return a concise single-line summary from GitHub release notes markdown."""
    if not isinstance(body, str):
        return ""
    for line in body.splitlines():
        cleaned = re.sub(r"^[#*\->\s]+", "", line).strip()
        if cleaned:
            return cleaned[:180]
    return ""


def _sanitize_cached_update(
    cached_data: object,
    *,
    current_ver: str,
    channel: str,
    now: float,
    default_dl: str,
    fallback: dict[str, typing.Any],
) -> dict[str, typing.Any] | None:
    """Validate a disk-cached update status dict, returning ``None`` if stale/invalid.

    Args:
        cached_data: Decoded JSON object loaded from ``update_check.json``.
        current_ver: Currently installed app version string.
        channel: Active installation channel (``"direct"`` or ``"msix"``).
        now: Current UNIX timestamp in seconds.
        default_dl: Safe fallback download URL for ``channel``.
        fallback: Base fallback update payload dictionary.

    Returns:
        Sanitized cached payload dictionary with allowlisted URLs, or ``None``.
    """
    if not isinstance(cached_data, dict):
        return None
    if (
        cached_data.get("checked") is not True
        or cached_data.get("current_version") != current_ver
        or cached_data.get("channel") != channel
    ):
        return None
    raw_checked_at = cached_data.get("checked_at")
    if isinstance(raw_checked_at, bool) or not isinstance(raw_checked_at, (int, float)):
        return None
    try:
        checked_at = float(raw_checked_at)
    except OverflowError:
        return None
    if not math.isfinite(checked_at) or not (
        0.0 <= now - checked_at < UPDATE_CACHE_TTL_SEC
    ):
        return None
    raw_latest = cached_data.get("latest_version")
    latest_ver = (
        raw_latest.strip()
        if isinstance(raw_latest, str) and raw_latest.strip()
        else current_ver
    )
    raw_rel = cached_data.get("release_url")
    try:
        release_url = validate_external_update_url(
            raw_rel.strip() if isinstance(raw_rel, str) else ""
        )
    except ValueError:
        release_url = DEFAULT_DOWNLOAD_PAGE_URL
    raw_dl = cached_data.get("download_url")
    try:
        download_url = validate_external_update_url(
            raw_dl.strip() if isinstance(raw_dl, str) else ""
        )
    except ValueError:
        download_url = default_dl
    return {
        **fallback,
        "checked": True,
        "latest_version": latest_ver,
        "update_available": is_newer_version(latest_ver, current_ver),
        "release_url": release_url,
        "download_url": download_url,
        "release_notes": _extract_release_summary(cached_data.get("release_notes")),
        "checked_at": checked_at,
        "cached": True,
    }


def check_for_app_update(
    *,
    app_root: str | pathlib.Path | None = None,
    cache_dir: str | pathlib.Path | None = None,
    force: bool = False,
    timeout_sec: float = 4.0,
) -> dict[str, typing.Any]:
    """Check GitHub Releases for a newer StepCOVNet version with 6-hour caching.

    Returns a silent, non-throwing dictionary when offline, disabled, or on any
    network/API error so startup never blocks or shows noisy warnings.

    Args:
        app_root: Optional app root directory for reading ``bundle_manifest.json``.
        cache_dir: Optional cache directory for persisting ``update_check.json``.
        force: Bypass the 6-hour disk cache and query the endpoint immediately.
        timeout_sec: Network timeout in seconds.

    Returns:
        JSON-serializable update status payload matching ``GET /api/updates``.
    """
    current_ver = get_installed_version(app_root)
    channel = detect_install_channel()
    default_dl = (
        DEFAULT_MS_STORE_URL if channel == "msix" else DEFAULT_DOWNLOAD_PAGE_URL
    )
    fallback: dict[str, typing.Any] = {
        "checked": False,
        "current_version": current_ver,
        "latest_version": current_ver,
        "update_available": False,
        "release_url": DEFAULT_DOWNLOAD_PAGE_URL,
        "download_url": default_dl,
        "channel": channel,
        "release_notes": "",
        "checked_at": 0.0,
        "cached": False,
    }

    disabled_raw = os.environ.get(DISABLE_UPDATE_CHECK_ENV_VAR, "").strip().lower()
    if disabled_raw in _DISABLED_VALUES:
        return fallback

    resolved_cache = (
        pathlib.Path(cache_dir)
        if cache_dir is not None
        else pretrained.get_default_cache_dir()
    )
    cache_file = resolved_cache / UPDATE_CACHE_FILENAME
    now = time.time()

    if not force and cache_file.is_file():
        try:
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached_data = None
        sanitized = _sanitize_cached_update(
            cached_data,
            current_ver=current_ver,
            channel=channel,
            now=now,
            default_dl=default_dl,
            fallback=fallback,
        )
        if sanitized is not None:
            return sanitized

    api_url_raw = (
        os.environ.get(UPDATE_CHECK_URL_ENV_VAR, "").strip() or DEFAULT_RELEASES_API_URL
    )
    try:
        api_url = _validate_update_api_url(api_url_raw)
    except ValueError:
        return fallback

    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"StepCOVNet/{current_ver}",
        },
    )
    opener = urllib.request.build_opener(download_cancel.SafeRedirectHandler())
    try:
        with opener.open(req, timeout=float(timeout_sec)) as resp:
            raw_bytes = resp.read(_MAX_RELEASE_JSON_BYTES + 1)
        if len(raw_bytes) > _MAX_RELEASE_JSON_BYTES:
            return fallback
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return fallback

    if not isinstance(payload, dict):
        return fallback
    if payload.get("draft") or payload.get("prerelease"):
        result = dict(fallback)
        result["checked"] = True
        result["checked_at"] = now
    else:
        raw_tag = str(payload.get("tag_name") or "").strip()
        latest_ver = raw_tag.lstrip("vV") or current_ver
        update_avail = is_newer_version(latest_ver, current_ver)
        raw_html = str(payload.get("html_url") or "").strip()
        try:
            release_url = validate_external_update_url(raw_html)
        except ValueError:
            release_url = DEFAULT_DOWNLOAD_PAGE_URL
        result = {
            "checked": True,
            "current_version": current_ver,
            "latest_version": latest_ver,
            "update_available": update_avail,
            "release_url": release_url,
            "download_url": default_dl,
            "channel": channel,
            "release_notes": _extract_release_summary(payload.get("body")),
            "checked_at": now,
            "cached": False,
        }

    with contextlib.suppress(OSError):
        resolved_cache.mkdir(parents=True, exist_ok=True)
        desktop_sm.atomic_write_text(cache_file, json.dumps(result, indent=2) + "\n")
    return result


__all__ = [
    "BUNDLE_ROOT_ENV_VAR",
    "DEFAULT_DOWNLOAD_PAGE_URL",
    "DEFAULT_MS_STORE_URL",
    "DEFAULT_RELEASES_API_URL",
    "DISABLE_UPDATE_CHECK_ENV_VAR",
    "RELEASE_CHANNEL_ENV_VAR",
    "UPDATE_CACHE_TTL_SEC",
    "UPDATE_CHECK_URL_ENV_VAR",
    "check_for_app_update",
    "detect_install_channel",
    "get_installed_version",
    "is_newer_version",
    "is_portable_or_bundled_root",
    "open_external_update_url",
    "parse_semver",
    "prune_superseded_release_checkpoints",
    "resolve_release_channel",
    "validate_external_update_url",
]
