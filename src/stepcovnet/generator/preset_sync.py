"""Remote preset manifest OTA sync, capability gating, and CLI readiness."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import http.client
import json
import math
import os
import pathlib
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from stepcovnet.core import pretrained
from stepcovnet.generator import preset_downloads, preset_loading, presets

DEFAULT_WEIGHTS_BASE_URL = preset_downloads.DEFAULT_WEIGHTS_BASE_URL
WEIGHTS_BASE_URL_ENV_VAR = preset_downloads.WEIGHTS_BASE_URL_ENV_VAR
PresetDownloadItem = preset_downloads.PresetDownloadItem
collect_preset_download_items = preset_downloads.collect_preset_download_items
download_file_verified = preset_downloads.download_file_verified
ensure_preset_weights = preset_downloads.ensure_preset_weights
github_release_asset_name = preset_downloads.github_release_asset_name
is_github_releases_base_url = preset_downloads.is_github_releases_base_url
is_offline_mode = preset_downloads.is_offline_mode
iter_manifest_entries = preset_downloads.iter_manifest_entries
normalize_rel_checkpoint_path = preset_downloads.normalize_rel_checkpoint_path
preset_release_asset_name = preset_downloads.preset_release_asset_name
resolve_weights_base_url = preset_downloads.resolve_weights_base_url
validate_download_url = preset_downloads.validate_download_url

AUTO_UPDATE_PRESETS_ENV_VAR: str = "STEPCOVNET_AUTO_UPDATE_PRESETS"
WEIGHTS_MANIFEST_FILENAME: str = "weights-manifest.json"
SYNC_STATE_FILENAME: str = ".preset_sync_state.json"
DEFAULT_PRESET_SYNC_TTL_SEC: float = 900.0
_MAX_MANIFEST_BYTES: int = 2 * 1024 * 1024
_DISABLED_VALUES: frozenset[str] = frozenset({"0", "false", "off", "none", "disabled"})
_SYNC_LOCKS_GUARD = threading.Lock()
_SYNC_LOCKS: dict[pathlib.Path, threading.Lock] = {}


def _get_overlay_lock(overlay_dir: pathlib.Path) -> threading.Lock:
    key = overlay_dir.resolve()
    with _SYNC_LOCKS_GUARD:
        lock = _SYNC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SYNC_LOCKS[key] = lock
        return lock


@dataclasses.dataclass(frozen=True)
class PresetSyncResult:
    """Summary returned by :func:`sync_remote_presets`.

    Attributes:
        updated_presets: Preset names updated in the local overlay directory.
        incompatible_presets: Remote preset names requiring a newer runtime.
        skipped_reason: Empty when synced, else reason sync was skipped/failed.
    """

    updated_presets: tuple[str, ...] = ()
    incompatible_presets: tuple[str, ...] = ()
    skipped_reason: str = ""


def is_auto_update_presets_enabled() -> bool:
    """Return ``True`` unless offline mode or ``STEPCOVNET_AUTO_UPDATE_PRESETS=0``."""
    if is_offline_mode():
        return False
    raw = os.environ.get(AUTO_UPDATE_PRESETS_ENV_VAR, "").strip().lower()
    return raw not in _DISABLED_VALUES


def read_sync_state(overlay_dir: pathlib.Path) -> dict[str, Any]:
    """Read cached remote preset sync metadata from ``overlay_dir`` safely."""
    state_path = overlay_dir / SYNC_STATE_FILENAME
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_sync_state(overlay_dir: pathlib.Path, payload: dict[str, Any]) -> None:
    tmp_path: pathlib.Path | None = None
    try:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        state_path = overlay_dir / SYNC_STATE_FILENAME
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=overlay_dir,
            prefix=".preset_sync_state.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = pathlib.Path(fh.name)
            fh.write(json.dumps(payload, indent=2) + "\n")
        tmp_path.replace(state_path)
        tmp_path = None
    except OSError:
        pass
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _fetch_json_bounded(url: str, *, timeout_sec: float) -> dict[str, Any]:
    validated_url = validate_download_url(url)
    req = urllib.request.Request(
        validated_url,
        headers={"User-Agent": "StepCOVNet-PresetSync/1.0"},
    )
    opener = urllib.request.build_opener(
        preset_downloads._ValidatedRedirectHandler(  # noqa: SLF001
            preset_downloads._ALLOWED_REDIRECT_SCHEMES  # noqa: SLF001
        )
    )
    with opener.open(req, timeout=timeout_sec) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_MANIFEST_BYTES:
                raise ValueError("Remote weights manifest exceeded size cap.")
            chunks.append(chunk)
    parsed = json.loads(b"".join(chunks).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Remote weights manifest must be a JSON object.")
    return parsed


def _is_remote_version_older_or_same(remote_ver: str, local_ver: str) -> bool:
    if not local_ver:
        return False
    if not remote_ver:
        return True
    if remote_ver == local_ver:
        return True
    r_date = presets.version_date_prefix(remote_ver)
    l_date = presets.version_date_prefix(local_ver)
    if r_date and l_date:
        if r_date < l_date:
            return True
        if r_date > l_date:
            return False
        # Same-day distinct revision: allow adopting the published hotfix.
        return False
    if r_date and not l_date:
        return False
    if l_date and not r_date:
        return True
    return remote_ver <= local_ver


def _validate_safe_asset_name(name: str) -> str:
    clean = name.strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
        raise ValueError(f"Unsafe remote asset name: {name!r}")
    return clean


def sync_remote_presets(
    *,
    overlay_dir: pathlib.Path,
    bundled_presets_dir: pathlib.Path | None = None,
    base_url: str | None = None,
    preset_names: collections.abc.Sequence[str] | None = None,
    ttl_sec: float = DEFAULT_PRESET_SYNC_TTL_SEC,
    force: bool = False,
    timeout_sec: float = 5.0,
) -> PresetSyncResult:
    """Fetch compatible newer preset JSON manifests into ``overlay_dir``.

    Never raises on network errors so offline use stays fast and reliable.
    Only adopts a remote preset when:
    1. All ``required_capabilities`` are supported by this installed runtime.
    2. The downloaded JSON matches its pinned SHA-256 (for HTTP/HTTPS mirrors).
    3. ``presets.load_preset`` validates the schema cleanly with safe relative
       checkpoint paths and pinned checkpoint SHA-256 hashes (for HTTP/HTTPS).

    Args:
        overlay_dir: Writable directory where updated preset JSONs are stored.
        bundled_presets_dir: Optional bundled presets dir for version comparison.
        base_url: Optional override mirror base URL (defaults to public GitHub
            ``weights`` release).
        preset_names: Optional subset of preset names to sync (default: all).
        ttl_sec: Minimum seconds between remote manifest checks unless ``force``.
        force: Bypass TTL throttle when ``True``.
        timeout_sec: Network timeout in seconds.

    Returns:
        :class:`PresetSyncResult` listing updated and incompatible presets.
    """
    if not is_auto_update_presets_enabled():
        return PresetSyncResult(skipped_reason="offline")
    try:
        effective_url = resolve_weights_base_url(base_url)
    except ValueError:
        return PresetSyncResult(skipped_reason="invalid_url")
    if not effective_url:
        return PresetSyncResult(skipped_reason="disabled")

    with _get_overlay_lock(overlay_dir):
        return _sync_remote_presets_locked(
            overlay_dir=overlay_dir,
            bundled_presets_dir=bundled_presets_dir,
            effective_url=effective_url,
            preset_names=preset_names,
            ttl_sec=ttl_sec,
            force=force,
            timeout_sec=timeout_sec,
        )


def _sync_remote_presets_locked(
    *,
    overlay_dir: pathlib.Path,
    bundled_presets_dir: pathlib.Path | None,
    effective_url: str,
    preset_names: collections.abc.Sequence[str] | None,
    ttl_sec: float,
    force: bool,
    timeout_sec: float,
) -> PresetSyncResult:
    now = time.time()
    prev_state = read_sync_state(overlay_dir)
    if not force and ttl_sec > 0.0:
        try:
            checked_at = float(prev_state.get("checked_at", 0.0) or 0.0)
        except (TypeError, ValueError):
            checked_at = 0.0
        if not math.isfinite(checked_at) or checked_at > now:
            checked_at = 0.0
        if now - checked_at < ttl_sec:
            raw_cached = prev_state.get("incompatible_presets")
            cached_incompat = (
                tuple(x for x in raw_cached if isinstance(x, str) and x)
                if isinstance(raw_cached, (list, tuple))
                else ()
            )
            return PresetSyncResult(
                incompatible_presets=cached_incompat,
                skipped_reason="ttl_cached",
            )

    manifest_url = f"{effective_url.rstrip('/')}/{WEIGHTS_MANIFEST_FILENAME}"
    try:
        manifest = _fetch_json_bounded(manifest_url, timeout_sec=timeout_sec)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        ValueError,
    ):
        return PresetSyncResult(skipped_reason="fetch_failed")

    raw_presets = manifest.get("presets")
    if not isinstance(raw_presets, dict):
        _write_sync_state(
            overlay_dir,
            {"checked_at": now, "incompatible_presets": [], "updated_presets": []},
        )
        return PresetSyncResult(skipped_reason="no_presets_in_manifest")

    is_remote_http = effective_url.lower().startswith(("http://", "https://"))
    bundled_dir = bundled_presets_dir or presets.get_default_presets_dir()
    requested = {p.strip() for p in preset_names if p.strip()} if preset_names else None
    updated: list[str] = []
    incompatible: list[str] = []

    for name, entry in sorted(raw_presets.items()):
        if not isinstance(name, str) or not isinstance(entry, dict):
            continue
        if name == "default" or (requested is not None and name not in requested):
            continue
        try:
            preset_release_asset_name(name)
        except ValueError:
            continue

        raw_req_caps = entry.get("required_capabilities")
        if raw_req_caps is None:
            req_caps: set[str] = set()
        elif isinstance(raw_req_caps, (list, tuple)) and all(
            isinstance(c, str) for c in raw_req_caps
        ):
            req_caps = {c.strip() for c in raw_req_caps if c.strip()}
        else:
            incompatible.append(name)
            continue
        if not req_caps.issubset(presets.RUNTIME_PRESET_CAPABILITIES):
            incompatible.append(name)
            continue

        remote_ver = str(entry.get("version", "")).strip()
        bundled_path = bundled_dir / f"{name}.json"
        overlay_path = overlay_dir / f"{name}.json"
        bundled_ver = ""
        if bundled_path.is_file():
            try:
                bundled_ver = presets.load_preset(bundled_path).version
            except (OSError, ValueError):
                bundled_ver = ""
        if bundled_ver and _is_remote_version_older_or_same(remote_ver, bundled_ver):
            if overlay_path.is_file():
                with contextlib.suppress(OSError):
                    overlay_path.unlink(missing_ok=True)
            continue
        if overlay_path.is_file():
            try:
                if presets.load_preset(overlay_path).version == remote_ver:
                    continue
            except (OSError, ValueError):
                pass

        expected_sha = str(entry.get("sha256", "")).strip().lower()
        if is_remote_http and not expected_sha:
            continue
        raw_asset = str(
            entry.get("asset_name") or preset_release_asset_name(name)
        ).strip()
        try:
            safe_asset = _validate_safe_asset_name(raw_asset)
        except ValueError:
            continue

        preset_url = (
            f"{effective_url.rstrip('/')}/{urllib.parse.quote(safe_asset, safe='')}"
        )
        tmp_target = overlay_dir / f".{name}.{uuid.uuid4().hex[:8]}.sync.tmp.json"
        try:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            download_file_verified(
                preset_url,
                tmp_target,
                expected_sha256=expected_sha,
                allow_unverified_remote=not is_remote_http,
                timeout_sec=timeout_sec,
                max_bytes=_MAX_MANIFEST_BYTES,
            )
            loaded = presets.load_preset(tmp_target)
            if loaded.name != name or (remote_ver and loaded.version != remote_ver):
                raise ValueError(
                    f"Downloaded preset identity mismatch: expected "
                    f"({name!r}, {remote_ver!r}), got ({loaded.name!r}, {loaded.version!r})."
                )
            entries = iter_manifest_entries(loaded)
            if is_remote_http and not all(bool(sha) for _, sha in entries):
                raise ValueError("Remote preset contains unhashed checkpoints.")
            inferred = set(presets.infer_preset_capabilities(loaded))
            if not inferred.issubset(presets.RUNTIME_PRESET_CAPABILITIES):
                incompatible.append(name)
                continue
            tmp_target.replace(overlay_path)
            updated.append(name)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
        ):
            continue
        finally:
            with contextlib.suppress(OSError):
                tmp_target.unlink(missing_ok=True)

    _write_sync_state(
        overlay_dir,
        {
            "checked_at": now,
            "incompatible_presets": sorted(set(incompatible)),
            "updated_presets": updated,
        },
    )
    return PresetSyncResult(
        updated_presets=tuple(updated),
        incompatible_presets=tuple(sorted(set(incompatible))),
    )


def get_cli_weights_root() -> pathlib.Path:
    """Return the writable base directory where CLI preset checkpoints live."""
    models_base = os.environ.get(presets.MODELS_BASE_DIR_ENV_VAR, "").strip()
    if models_base:
        return pathlib.Path(models_base).resolve()
    app_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if app_root:
        return pathlib.Path(app_root).resolve()
    repo_dir = presets.repo_root()
    if (repo_dir / ".git").exists() and (repo_dir / "configs" / "generation").is_dir():
        return repo_dir.resolve()
    return pretrained.get_default_cache_dir().resolve()


def get_cli_overlay_dir() -> pathlib.Path | None:
    """Return the writable preset overlay directory used by CLI auto-sync."""
    overlay_dir = presets.get_preset_overlay_dir()
    if overlay_dir is None and not (presets.repo_root() / ".git").exists():
        return pretrained.get_default_cache_dir() / "presets"
    return overlay_dir


def ensure_cli_preset_ready(
    preset: str,
    *,
    auto_download: bool = True,
    base_url: str | None = None,
) -> presets.GenerationPreset:
    """Resolve ``preset``, auto-syncing compatible manifests & missing checkpoints.

    Args:
        preset: Preset name (``"default"``, ``"champion"``, ``"fast"``) or path.
        auto_download: Allow automatic public weight downloads when missing.
        base_url: Optional weights mirror base URL override.

    Returns:
        Loaded :class:`stepcovnet.generator.presets.GenerationPreset`.
    """
    raw = str(preset).strip()
    is_direct_file = pathlib.Path(raw).is_file()
    weights_root = get_cli_weights_root()
    overlay_dir = get_cli_overlay_dir()
    if (
        auto_download
        and not is_direct_file
        and is_auto_update_presets_enabled()
        and overlay_dir is not None
    ):
        sync_remote_presets(overlay_dir=overlay_dir, base_url=base_url)

    loaded = presets.load_preset(preset, overlay_dir=overlay_dir)
    if (
        auto_download
        and not is_offline_mode()
        and not preset_loading.preset_checkpoints_available(
            loaded.source_path or preset, base_dir=weights_root
        )
    ):
        presets_dir = (
            loaded.source_path.parent if loaded.source_path is not None else None
        )
        ensure_preset_weights(
            str(loaded.source_path) if loaded.source_path is not None else preset,
            app_root=weights_root,
            base_url=base_url,
            presets_dir=presets_dir,
        )
    return loaded


__all__ = [
    "AUTO_UPDATE_PRESETS_ENV_VAR",
    "DEFAULT_PRESET_SYNC_TTL_SEC",
    "DEFAULT_WEIGHTS_BASE_URL",
    "PresetDownloadItem",
    "PresetSyncResult",
    "SYNC_STATE_FILENAME",
    "WEIGHTS_BASE_URL_ENV_VAR",
    "WEIGHTS_MANIFEST_FILENAME",
    "collect_preset_download_items",
    "download_file_verified",
    "ensure_cli_preset_ready",
    "ensure_preset_weights",
    "get_cli_overlay_dir",
    "get_cli_weights_root",
    "github_release_asset_name",
    "is_auto_update_presets_enabled",
    "is_github_releases_base_url",
    "is_offline_mode",
    "iter_manifest_entries",
    "normalize_rel_checkpoint_path",
    "preset_release_asset_name",
    "read_sync_state",
    "resolve_weights_base_url",
    "sync_remote_presets",
    "validate_download_url",
]
