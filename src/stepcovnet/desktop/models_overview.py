"""Hardware probe caching and Desktop Studio models/disk overview assembly."""

from __future__ import annotations

import contextlib
import json
import math
import os
import pathlib
import sys
import time
import typing
from typing import TYPE_CHECKING

from stepcovnet.core import pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import models_download, models_storage
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.generator import preset_sync, presets

HARDWARE_PROBE_CACHE_FILENAME = "hardware_probe_cache.json"
_HARDWARE_PROBE_CACHE_TTL_SEC = 24.0 * 3600.0
PRESET_LABELS: dict[str, str] = {
    "fast": "Fast",
    "champion": "Best",
    "custom": "Custom",
}


if TYPE_CHECKING:

    class SessionStatusProvider(typing.Protocol):
        """Minimal protocol satisfied by :class:`ModelSessionCache`."""

        def status(self) -> dict[str, typing.Any]:
            """Return warm cache status payload."""
            ...


def hardware_probe_cache_key(root: pathlib.Path) -> dict[str, typing.Any]:
    """Return environment fingerprint invalidating cached hardware probes on changes."""
    stamp_path = root / ".venv" / ".stepcovnet-stamp"
    stamp_mtime_ns = 0
    with contextlib.suppress(OSError):
        if stamp_path.is_file():
            stamp_mtime_ns = int(stamp_path.stat().st_mtime_ns)
    return {
        "python_executable": sys.executable,
        "app_root": str(root),
        "stamp_mtime_ns": stamp_mtime_ns,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "offline_engine_installed": desktop_accel.is_offline_engine_installed(),
    }


def read_hardware_probe_cache(
    cache_dir: pathlib.Path,
    root: pathlib.Path,
) -> dict[str, typing.Any] | None:
    """Read a valid, non-stale cached hardware & disk probe snapshot if present."""
    path = cache_dir / HARDWARE_PROBE_CACHE_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    saved_at = payload.get("saved_at")
    if (
        isinstance(saved_at, bool)
        or not isinstance(saved_at, (int, float))
        or not math.isfinite(saved_at)
    ):
        return None
    age = time.time() - float(saved_at)
    if age < 0.0 or age > _HARDWARE_PROBE_CACHE_TTL_SEC:
        return None
    if payload.get("key") != hardware_probe_cache_key(root):
        return None
    hw = payload.get("hardware")
    if not isinstance(hw, dict):
        return None
    return payload


def write_hardware_probe_cache(
    cache_dir: pathlib.Path,
    root: pathlib.Path,
    *,
    hardware: dict[str, typing.Any],
    encoders_bytes: int,
    cache_bytes: int,
) -> None:
    """Persist the latest live hardware & disk probe snapshot atomically."""
    payload = {
        "saved_at": time.time(),
        "key": hardware_probe_cache_key(root),
        "hardware": hardware,
        "encoders_bytes": int(encoders_bytes),
        "cache_bytes": int(cache_bytes),
    }
    with contextlib.suppress(OSError):
        desktop_sm.atomic_write_text(
            cache_dir / HARDWARE_PROBE_CACHE_FILENAME,
            json.dumps(payload),
        )


def get_models_overview(
    session_cache: SessionStatusProvider,
    *,
    app_root: str | pathlib.Path | None = None,
    force_cpu: bool = False,
    fast: bool = False,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, typing.Any]:
    """Build hardware, warm cache, disk footprint, and preset readiness summary.

    Args:
        session_cache: Active session cache exposing ``status()``.
        app_root: Optional app root override.
        force_cpu: Whether the user forced CPU inference in preferences.
        fast: When ``True`` (used during initial startup bootstrap), skip
            importing PyTorch, spawning ``nvidia-smi``, and recursively walking
            large cache directories; reuse any fresh persisted hardware probe
            cache or return a provisional ``probing=True`` hardware summary so
            the desktop window opens immediately.
        cache_dir: Optional cache directory override for reading/writing the
            persisted hardware probe cache.

    Returns:
        JSON-ready models overview dictionary matching ``GET /api/models``.
    """
    root = models_storage.resolve_app_root(app_root)
    try:
        mirror_url = desktop_launch.resolve_weights_base_url(app_root=root)
    except ValueError:
        mirror_url = None
    available_presets = presets.list_presets(app_root=root)
    resolved_cache_dir = (
        pathlib.Path(cache_dir).resolve()
        if cache_dir is not None
        else pretrained.get_default_cache_dir()
    )
    overlay_dir = presets.get_preset_overlay_dir(root)
    sync_state = (
        preset_sync.read_sync_state(overlay_dir) if overlay_dir is not None else {}
    )
    raw_incompat = sync_state.get("incompatible_presets")
    incompatible_presets = (
        {name for name in raw_incompat if isinstance(name, str) and name}
        if isinstance(raw_incompat, (list, tuple))
        else set()
    )

    preset_stats: dict[
        str, tuple[bool, int, int, int, str, str, bool, list[tuple[pathlib.Path, int]]]
    ] = {}
    preset_files: dict[str, list[pathlib.Path]] = {}
    all_resolved_preset_files: list[tuple[pathlib.Path, int]] = []
    for key in ("fast", "champion"):
        is_available = key in available_presets
        preset_stats[key] = (
            models_storage.preset_file_stats(key, app_root=root)
            if is_available
            else (False, 0, 0, 0, "", "", False, [])
        )
        preset_files[key] = (
            models_storage.preset_resolved_paths(key, app_root=root)
            if is_available
            else []
        )
        all_resolved_preset_files.extend(preset_stats[key][7])

    preset_entries: list[dict[str, typing.Any]] = []
    for key in ("fast", "champion"):
        is_available = key in available_presets
        (
            ready,
            ready_count,
            file_count,
            total_bytes,
            version,
            desc,
            sha_flag,
            _resolved_files,
        ) = preset_stats[key]
        mirror_ready = bool(
            mirror_url
            and is_available
            and models_download.preset_mirror_downloadable(
                key, mirror_url=mirror_url, app_root=root
            )
        )
        other_ready_files: set[pathlib.Path] = set()
        for other_key, other_paths in preset_files.items():
            if other_key != key and preset_stats[other_key][0]:
                other_ready_files.update(other_paths)
        own_files = preset_files[key]
        exclusive_files = [p for p in own_files if p not in other_ready_files]
        removable_bytes = 0
        for fp in exclusive_files:
            if fp.is_symlink():
                continue
            try:
                removable_bytes += int(fp.stat().st_size)
            except OSError:
                continue
        shared_only = bool(own_files) and not exclusive_files
        preset_entries.append(
            {
                "key": key,
                "label": PRESET_LABELS[key],
                "available": is_available,
                "ready": ready,
                "ready_file_count": ready_count,
                "version": version,
                "description": desc,
                "mirror_available": mirror_ready,
                "file_count": file_count,
                "total_bytes": total_bytes,
                "removable_bytes": removable_bytes,
                "shared_only": shared_only,
                "sha_verified": ready and sha_flag,
                "update_requires_app_upgrade": key in incompatible_presets,
            }
        )

    default_dir = pretrained.get_default_models_dir()
    default_files = [
        default_dir / pretrained._ONSET_FILENAME,  # noqa: SLF001
        default_dir / pretrained._ARROW_FILENAME,  # noqa: SLF001
    ]
    fallback_models_ready = all(df.is_file() for df in default_files)
    preset_entries.append(
        {
            "key": "custom",
            "label": PRESET_LABELS["custom"],
            "available": True,
            "ready": False,
            "ready_file_count": 0,
            "version": "",
            "description": "Local .pt checkpoints",
            "mirror_available": False,
            "file_count": 0,
            "total_bytes": 0,
            "sha_verified": False,
        }
    )

    offline_installed = desktop_accel.is_offline_engine_installed()
    if fast:
        cached = read_hardware_probe_cache(resolved_cache_dir, root)
        presets_bytes = 0
        external_presets_bytes = 0
        raw_models_root = root / "models"
        local_models_root: pathlib.Path | None = None
        if (
            not models_storage.is_reparse_or_symlink(raw_models_root)
            and raw_models_root.is_dir()
        ):
            with contextlib.suppress(OSError):
                local_models_root = raw_models_root.resolve()
        seen_preset_files: set[pathlib.Path] = set()
        for resolved_path, size_bytes in all_resolved_preset_files:
            if resolved_path in seen_preset_files:
                continue
            seen_preset_files.add(resolved_path)
            if local_models_root is not None and resolved_path.is_relative_to(
                local_models_root
            ):
                presets_bytes += size_bytes
            else:
                external_presets_bytes += size_bytes
        if cached is not None:
            cached_hw = cached["hardware"]
            encoders_bytes = int(cached.get("encoders_bytes") or 0)
            cache_bytes = int(cached.get("cache_bytes") or 0)
            cached_offline = bool(
                cached_hw.get("offline_engine_installed", offline_installed)
            )
            hardware_payload = {
                "device_type": "online"
                if not cached_offline
                else "cpu"
                if force_cpu
                else str(cached_hw.get("device_type") or "cpu"),
                "device_name": "Online only"
                if not cached_offline
                else "CPU (forced)"
                if force_cpu
                else str(cached_hw.get("device_name") or "CPU"),
                "cuda_available": bool(cached_hw.get("cuda_available", False)),
                "mps_available": bool(cached_hw.get("mps_available", False)),
                "torch_version": str(cached_hw.get("torch_version") or ""),
                "force_cpu": force_cpu,
                "nvidia_gpu_name": cached_hw.get("nvidia_gpu_name"),
                "offline_engine_installed": cached_offline,
                "can_install_offline_engine": bool(
                    cached_hw.get("can_install_offline_engine", False)
                ),
                "can_install_cuda": bool(cached_hw.get("can_install_cuda", False)),
                "can_switch_to_cpu": bool(cached_hw.get("can_switch_to_cpu", False)),
                "probing": False,
            }
        else:
            encoders_bytes = 0
            cache_bytes = 0
            hardware_payload = {
                "device_type": "online" if not offline_installed else "cpu",
                "device_name": "Online only"
                if not offline_installed
                else "CPU (forced)"
                if force_cpu
                else "Detecting…",
                "cuda_available": False,
                "mps_available": False,
                "torch_version": "",
                "force_cpu": force_cpu,
                "nvidia_gpu_name": None,
                "offline_engine_installed": offline_installed,
                "can_install_offline_engine": False,
                "can_install_cuda": False,
                "can_switch_to_cpu": False,
                "probing": True,
            }
        models_bytes = presets_bytes + encoders_bytes
        return {
            "hardware": hardware_payload,
            "session": session_cache.status(),
            "disk": {
                "app_root": str(root),
                "presets_bytes": presets_bytes,
                "external_presets_bytes": external_presets_bytes,
                "encoders_bytes": encoders_bytes,
                "models_bytes": models_bytes,
                "cache_bytes": cache_bytes,
            },
            "mirror_url": mirror_url,
            "fallback_models_ready": fallback_models_ready,
            "presets": preset_entries,
        }

    accel = desktop_launch.detect_accelerator()
    presets_bytes, external_presets_bytes, encoders_bytes = (
        models_storage.installed_generation_models_breakdown(
            app_root=root,
            default_files=default_files,
            cache_dir=resolved_cache_dir,
            resolved_preset_files=all_resolved_preset_files,
        )
    )
    models_bytes = presets_bytes + encoders_bytes
    cache_bytes = models_storage.feature_cache_bytes(resolved_cache_dir)
    accel_caps = desktop_accel.get_acceleration_capabilities(
        root,
        cuda_available=accel.cuda_available,
        offline_engine_installed=offline_installed,
    )
    resolved_offline_installed = bool(
        accel_caps.get("offline_engine_installed", offline_installed)
    )
    resolved_can_install_offline = bool(
        accel_caps.get("can_install_offline_engine", False)
    )
    raw_hardware = {
        "device_type": accel.device_type,
        "device_name": accel.device_name,
        "cuda_available": accel.cuda_available,
        "mps_available": accel.mps_available,
        "torch_version": accel.torch_version,
        "nvidia_gpu_name": accel_caps["nvidia_gpu_name"],
        "offline_engine_installed": resolved_offline_installed,
        "can_install_offline_engine": resolved_can_install_offline,
        "can_install_cuda": accel_caps["can_install_cuda"],
        "can_switch_to_cpu": accel_caps["can_switch_to_cpu"],
    }
    write_hardware_probe_cache(
        resolved_cache_dir,
        root,
        hardware=raw_hardware,
        encoders_bytes=encoders_bytes,
        cache_bytes=cache_bytes,
    )

    return {
        "hardware": {
            "device_type": "online"
            if not resolved_offline_installed
            else "cpu"
            if force_cpu
            else accel.device_type,
            "device_name": "Online only"
            if not resolved_offline_installed
            else "CPU (forced)"
            if force_cpu
            else accel.device_name,
            "cuda_available": accel.cuda_available,
            "mps_available": accel.mps_available,
            "torch_version": accel.torch_version,
            "force_cpu": force_cpu,
            "nvidia_gpu_name": accel_caps["nvidia_gpu_name"],
            "offline_engine_installed": resolved_offline_installed,
            "can_install_offline_engine": resolved_can_install_offline,
            "can_install_cuda": accel_caps["can_install_cuda"],
            "can_switch_to_cpu": accel_caps["can_switch_to_cpu"],
            "probing": False,
        },
        "session": session_cache.status(),
        "disk": {
            "app_root": str(root),
            "presets_bytes": presets_bytes,
            "external_presets_bytes": external_presets_bytes,
            "encoders_bytes": encoders_bytes,
            "models_bytes": models_bytes,
            "cache_bytes": cache_bytes,
        },
        "mirror_url": mirror_url,
        "fallback_models_ready": fallback_models_ready,
        "presets": preset_entries,
    }


__all__ = [
    "HARDWARE_PROBE_CACHE_FILENAME",
    "PRESET_LABELS",
    "get_models_overview",
    "hardware_probe_cache_key",
    "read_hardware_probe_cache",
    "write_hardware_probe_cache",
]
