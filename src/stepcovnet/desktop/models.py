"""Warm model cache, hardware/disk overview, local import, and model downloads."""

from __future__ import annotations

import collections.abc
import contextlib
import gc
import importlib
import json
import math
import os
import pathlib
import queue
import shutil
import sys
import threading
import time
import typing
import uuid

from stepcovnet.core import preset_validators, pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_loading, preset_sync, presets

HARDWARE_PROBE_CACHE_FILENAME = "hardware_probe_cache.json"
_HARDWARE_PROBE_CACHE_TTL_SEC = 24.0 * 3600.0
_LAZY_MODULES: dict[str, str] = {
    "beat_this_model": "stepcovnet.beat_tracking.beat_this.model",
    "kind_planner": "stepcovnet.stage2.kind_planner",
    "ssl_cache": "stepcovnet.ssl.cache",
    "stems48": "stepcovnet.slot48.stems48",
    "torch": "torch",
}


def _get_loaded_module(alias: str) -> typing.Any | None:
    """Return an optional heavy module only if already imported or bound."""
    bound = globals().get(alias)
    if bound is not None:
        return bound
    return sys.modules.get(_LAZY_MODULES[alias])


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve heavy ML modules so desktop startup stays sub-50 ms."""
    target = _LAZY_MODULES.get(name)
    if target is not None:
        mod = importlib.import_module(target)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _resolve_loaded_cuda(torch_mod: typing.Any | None) -> typing.Any | None:
    """Return ``torch.cuda`` when ``torch_mod`` is loaded and CUDA is available."""
    if torch_mod is None:
        return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None
    try:
        return cuda if bool(cuda.is_available()) else None
    except (AttributeError, RuntimeError):
        return None


_AUX_EVICT_CALLBACKS: tuple[tuple[str, str, dict[str, typing.Any]], ...] = (
    ("ssl_cache", "clear_ssl_model_cache", {"intentional": True}),
    ("stems48", "release_hdemucs_cache", {}),
    ("kind_planner", "release_cached_kind_planners", {}),
    ("beat_this_model", "clear_cached_bundles", {}),
)
_AUX_OFFLOAD_CALLBACKS: tuple[tuple[str, str, dict[str, typing.Any]], ...] = (
    ("ssl_cache", "offload_ssl_models_to_cpu", {}),
    ("stems48", "clear_stems_separation_cache", {}),
    ("kind_planner", "release_cached_kind_planners", {}),
)


def _invoke_loaded_callbacks(
    callbacks: collections.abc.Iterable[tuple[str, str, dict[str, typing.Any]]],
    *,
    loaded_modules: collections.abc.Mapping[str, typing.Any] | None = None,
) -> None:
    """Invoke release/offload callbacks on any already-loaded auxiliary modules."""
    for mod_key, fn_name, kwargs in callbacks:
        mod = (
            loaded_modules.get(mod_key)
            if loaded_modules is not None
            else _get_loaded_module(mod_key)
        )
        if mod is not None:
            with contextlib.suppress(Exception):
                getattr(mod, fn_name)(**kwargs)


def release_aux_feature_models(*, evict: bool = True) -> None:
    """Release cached auxiliary SSL and stem-separation models from VRAM/RAM.

    Args:
        evict: When ``True``, evict cached SSL backbones (OMAR-RQ, MuQ, MERT)
            and HDemucs models completely so idle Desktop Studio does not retain
            multi-GB weights in CPU RAM. When ``False`` (between songs inside an
            active batch queue), offload CUDA-resident SSL backbones to CPU RAM
            and drop the single-song waveform separation buffer only.
    """
    if evict:
        _invoke_loaded_callbacks(_AUX_EVICT_CALLBACKS)
        gc.collect()
    else:
        _invoke_loaded_callbacks(_AUX_OFFLOAD_CALLBACKS)
    cuda = _resolve_loaded_cuda(_get_loaded_module("torch"))
    if cuda is not None:
        with contextlib.suppress(Exception):
            cuda.empty_cache()


_PRESET_LABELS: dict[str, str] = {
    "fast": "Fast",
    "champion": "Best",
    "custom": "Custom",
}


class ModelSessionCache:
    """In-memory cache holding warm Stage-1 and Stage-2 models across runs.

    Attributes:
        warm_preset: Identifier of the currently cached preset or ``None``.
        device: Device string associated with the cached models or ``None``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._onset_model: typing.Any = None
        self._arrow_model: typing.Any = None
        self._preset_key: str | None = None
        self._device: str | None = None
        self._preset_kwargs: dict[str, typing.Any] = {}

    @property
    def warm_preset(self) -> str | None:
        """Currently cached preset key, or ``None`` if cold."""
        with self._lock:
            return self._preset_key

    @property
    def device(self) -> str | None:
        """Device string for the cached models, or ``None`` if cold."""
        with self._lock:
            return self._device

    def get(
        self,
        preset_key: str,
        device_str: str,
    ) -> tuple[typing.Any, typing.Any, dict[str, typing.Any]] | None:
        """Return cached ``(onset_model, arrow_model, preset_kwargs)`` on hit.

        Args:
            preset_key: Canonical cache key identifying preset + model paths.
            device_str: Target PyTorch device string.

        Returns:
            Cached tuple if both key and device match, else ``None``.
        """
        with self._lock:
            if (
                self._onset_model is not None
                and self._arrow_model is not None
                and self._preset_key == preset_key
                and self._device == device_str
            ):
                return (
                    self._onset_model,
                    self._arrow_model,
                    dict(self._preset_kwargs),
                )
        return None

    def put(
        self,
        preset_key: str,
        device_str: str,
        onset_model: typing.Any,
        arrow_model: typing.Any,
        preset_kwargs: dict[str, typing.Any] | None = None,
    ) -> None:
        """Store loaded models in the warm cache, replacing any previous entry.

        Args:
            preset_key: Canonical cache key identifying preset + model paths.
            device_str: Device string the models reside on.
            onset_model: Loaded Stage-1 onset model or ensemble wrapper.
            arrow_model: Loaded Stage-2 arrow model or ensemble wrapper.
            preset_kwargs: Default generation kwargs from the preset manifest.
        """
        with self._lock:
            self._onset_model = onset_model
            self._arrow_model = arrow_model
            self._preset_key = preset_key
            self._device = device_str
            self._preset_kwargs = dict(preset_kwargs or {})

    def unload(self) -> None:
        """Drop cached model references, run GC, and release CUDA allocator cache."""
        with self._lock:
            old_onset = self._onset_model
            old_arrow = self._arrow_model
            self._onset_model = None
            self._arrow_model = None
            self._preset_key = None
            self._device = None
            self._preset_kwargs = {}
        del old_onset, old_arrow
        release_aux_feature_models(evict=True)

    def status(self) -> dict[str, typing.Any]:
        """Return warm cache status including current CUDA memory in MiB."""
        with self._lock:
            warm_preset = (
                self._preset_key.split("|", 1)[0] if self._preset_key else None
            )
            device = self._device
            loaded = self._onset_model is not None and self._arrow_model is not None
        vram_mb = 0.0
        vram_total_mb: float | None = None
        cuda = _resolve_loaded_cuda(_get_loaded_module("torch"))
        if cuda is not None:
            try:
                allocated = float(cuda.memory_allocated())
                reserved = float(cuda.memory_reserved())
                vram_mb = round(max(allocated, reserved) / (1024.0 * 1024.0), 1)
            except Exception:  # noqa: BLE001
                vram_mb = 0.0
            try:
                total_bytes = float(cuda.get_device_properties(0).total_memory)
                vram_total_mb = round(total_bytes / (1024.0 * 1024.0), 1)
            except Exception:  # noqa: BLE001
                vram_total_mb = None
        return {
            "warm_preset": warm_preset,
            "device": device,
            "loaded": loaded,
            "vram_mb": vram_mb,
            "vram_total_mb": vram_total_mb,
        }


def resolve_app_root(app_root: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the active StepCOVNet root directory for portable or repo runs.

    Args:
        app_root: Optional explicit root path override.

    Returns:
        Resolved directory path.
    """
    if app_root is not None and str(app_root).strip():
        return pathlib.Path(app_root).resolve()
    env_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if env_root:
        return pathlib.Path(env_root).resolve()
    return presets.repo_root()


def directory_size_bytes(path: pathlib.Path) -> int:
    """Return total byte size of regular files under ``path`` safely.

    Resolves ``path`` first so symlinked directories (e.g., WSL ext4 workspaces)
    are traversed accurately without following nested file symlinks.

    Args:
        path: Directory path to measure.

    Returns:
        Total file size in bytes (``0`` if directory does not exist).
    """
    try:
        resolved = path.resolve()
    except OSError:
        return 0
    if not resolved.is_dir():
        return 0
    total = 0
    for item in resolved.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += int(item.stat().st_size)
        except OSError:
            continue
    return total


def _is_reparse_or_symlink(path: pathlib.Path) -> bool:
    """Return ``True`` for POSIX/Windows symlinks and Windows NTFS junctions."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def _directory_size_no_follow(path: pathlib.Path) -> int:
    """Return total regular-file bytes inside ``path`` without following links/junctions."""
    if _is_reparse_or_symlink(path) or not path.is_dir():
        return 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        cur = pathlib.Path(dirpath)
        dirnames[:] = [d for d in dirnames if not _is_reparse_or_symlink(cur / d)]
        for fname in filenames:
            fp = cur / fname
            if _is_reparse_or_symlink(fp):
                continue
            try:
                total += int(fp.stat().st_size)
            except OSError:
                continue
    return total


def _installed_generation_models_breakdown(
    *,
    app_root: pathlib.Path,
    default_files: list[pathlib.Path],
    cache_dir: pathlib.Path,
    resolved_preset_files: collections.abc.Iterable[tuple[pathlib.Path, int]] = (),
) -> tuple[int, int, int]:
    """Return ``(presets_bytes, external_presets_bytes, encoders_bytes)`` on disk."""
    seen: set[pathlib.Path] = set()
    presets_total = 0

    def _add_file(file_path: pathlib.Path) -> None:
        nonlocal presets_total
        if _is_reparse_or_symlink(file_path):
            return
        try:
            resolved = file_path.resolve()
            if resolved in seen or not resolved.is_file():
                return
            seen.add(resolved)
            presets_total += int(resolved.stat().st_size)
        except OSError:
            return

    for key in presets.list_presets(app_root=app_root):
        for local_path in _preset_resolved_paths(key, app_root=app_root):
            _add_file(local_path)

    raw_models_root = app_root / "models"
    local_models_root: pathlib.Path | None = None
    if not _is_reparse_or_symlink(raw_models_root):
        if raw_models_root.is_dir():
            with contextlib.suppress(OSError):
                local_models_root = raw_models_root.resolve()
        for extra_dir in (
            raw_models_root / "release",
            raw_models_root / "imported",
        ):
            if _is_reparse_or_symlink(extra_dir) or not extra_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(
                extra_dir, topdown=True, followlinks=False
            ):
                cur = pathlib.Path(dirpath)
                dirnames[:] = [
                    d for d in dirnames if not _is_reparse_or_symlink(cur / d)
                ]
                for fname in filenames:
                    if not fname.endswith(".pt"):
                        continue
                    _add_file(cur / fname)

    for df in default_files:
        if not _is_reparse_or_symlink(df.parent):
            _add_file(df)

    external_presets_total = 0
    for resolved_path, size_bytes in resolved_preset_files:
        if resolved_path in seen:
            continue
        seen.add(resolved_path)
        if local_models_root is not None and resolved_path.is_relative_to(
            local_models_root
        ):
            presets_total += size_bytes
        else:
            external_presets_total += size_bytes

    encoders_total = sum(
        _directory_size_no_follow(aux_model_dir)
        for aux_model_dir in (cache_dir / "hf_cache", cache_dir / "torch_cache")
    )
    return presets_total, external_presets_total, encoders_total


def _installed_generation_models_bytes(
    *,
    app_root: pathlib.Path,
    default_files: list[pathlib.Path],
    cache_dir: pathlib.Path,
) -> int:
    """Return deduplicated disk bytes used by installed model and audio encoder weights."""
    presets_bytes, _external_presets_bytes, encoders_bytes = (
        _installed_generation_models_breakdown(
            app_root=app_root,
            default_files=default_files,
            cache_dir=cache_dir,
        )
    )
    return presets_bytes + encoders_bytes


def _feature_cache_bytes(cache_dir: pathlib.Path) -> int:
    """Return total bytes in clearable temporary caches (excluding model weights)."""
    total = 0
    mert_dir = pretrained.get_default_mert_cache_dir()
    seen_dirs: set[pathlib.Path] = set()
    for cand in (
        mert_dir,
        cache_dir / "desktop_covers",
        cache_dir / "previews",
        cache_dir / "uv_cache",
    ):
        if cand is None or _is_reparse_or_symlink(cand):
            continue
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen_dirs or not resolved.is_dir():
            continue
        seen_dirs.add(resolved)
        total += _directory_size_no_follow(cand)
    return total


def _preset_resolved_paths(
    preset_name: str,
    *,
    app_root: pathlib.Path,
) -> list[pathlib.Path]:
    """Return unique existing checkpoint paths for ``preset_name`` inside ``<app_root>/models``.

    Returns un-resolved local paths inside ``<app_root>/models`` (rejecting
    symlinked parent directories) so deleting a symlinked checkpoint unlinks
    only the symlink itself rather than its target.

    Args:
        preset_name: Generation preset name (e.g. ``"fast"`` or ``"champion"``).
        app_root: Portable or repository root directory.

    Returns:
        List of local file/symlink paths strictly inside ``<app_root>/models``.
    """
    try:
        loaded = presets.load_preset(preset_name, app_root=app_root)
    except (FileNotFoundError, ValueError, OSError):
        return []
    raw_models_root = app_root / "models"
    if _is_reparse_or_symlink(raw_models_root) or not raw_models_root.is_dir():
        return []
    models_root = raw_models_root.resolve()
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
    local_files: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for rel in dict.fromkeys(rels):
        pure = pathlib.PurePosixPath(rel.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts:
            continue
        raw_cand = app_root / pure.as_posix()
        # Reject any symlinked/junctioned intermediate directory between models/ and the file.
        has_symlink_parent = False
        cur = raw_cand.parent
        while cur != raw_models_root and cur != cur.parent:
            if _is_reparse_or_symlink(cur):
                has_symlink_parent = True
                break
            cur = cur.parent
        if has_symlink_parent:
            continue
        try:
            parent_resolved = raw_cand.parent.resolve()
            parent_resolved.relative_to(models_root)
        except (OSError, ValueError):
            continue
        local_path = parent_resolved / raw_cand.name
        if (
            _is_reparse_or_symlink(local_path) or local_path.is_file()
        ) and local_path not in seen:
            seen.add(local_path)
            local_files.append(local_path)
    return local_files


def _prune_empty_dirs(root: pathlib.Path) -> None:
    """Remove empty subdirectories beneath ``root`` bottom-up without removing ``root``."""
    if _is_reparse_or_symlink(root) or not root.is_dir():
        return
    dirs: list[pathlib.Path] = []
    for dirpath, dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
        cur = pathlib.Path(dirpath)
        kept: list[str] = []
        for d in dirnames:
            sub = cur / d
            if not _is_reparse_or_symlink(sub):
                kept.append(d)
                dirs.append(sub)
        dirnames[:] = kept
    for d in reversed(dirs):
        with contextlib.suppress(OSError):
            d.rmdir()


def _preset_file_stats(
    preset_name: str,
    *,
    app_root: pathlib.Path,
) -> tuple[bool, int, int, int, str, str, bool, list[tuple[pathlib.Path, int]]]:
    """Return readiness, counts, byte size, metadata, SHA flag, and resolved files."""
    try:
        loaded = presets.load_preset(preset_name, app_root=app_root)
    except (FileNotFoundError, ValueError, OSError):
        return (False, 0, 0, 0, "", "", False, [])
    paths: list[str] = [
        spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)
    ]
    if loaded.stage1.combiner_path:
        paths.append(loaded.stage1.combiner_path)
    if loaded.stage2.meta_stacker_path:
        paths.append(loaded.stage2.meta_stacker_path)
    kp_paths, _ = preset_validators.resolve_kind_planner_spec(
        loaded.stage2.decoding.get("selection_kind_planner_path"),
        loaded.stage2.decoding.get("selection_kind_planner_paths"),
        loaded.stage2.decoding.get("selection_kind_planner_weights"),
    )
    paths.extend(kp_paths)
    lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
    if lv_path:
        paths.append(str(lv_path))
    unique_rels = list(dict.fromkeys(paths))
    ready_count = 0
    total_bytes = 0
    resolved_files: list[tuple[pathlib.Path, int]] = []
    for rel in unique_rels:
        try:
            resolved = presets.resolve_checkpoint_path(rel, base_dir=app_root)
            resolved_path = resolved.resolve()
            size_bytes = int(resolved_path.stat().st_size)
            total_bytes += size_bytes
            ready_count += 1
            resolved_files.append((resolved_path, size_bytes))
        except (FileNotFoundError, OSError):
            continue
    ready = bool(unique_rels) and ready_count == len(unique_rels)
    sha_present = any(
        bool(spec.sha256) for spec in (*loaded.stage1.models, *loaded.stage2.models)
    )
    return (
        ready,
        ready_count,
        len(unique_rels),
        total_bytes,
        loaded.version,
        loaded.description,
        sha_present,
        resolved_files,
    )


def _hardware_probe_cache_key(root: pathlib.Path) -> dict[str, typing.Any]:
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


def _read_hardware_probe_cache(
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
    if payload.get("key") != _hardware_probe_cache_key(root):
        return None
    hw = payload.get("hardware")
    if not isinstance(hw, dict):
        return None
    return payload


def _write_hardware_probe_cache(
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
        "key": _hardware_probe_cache_key(root),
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
    session_cache: ModelSessionCache,
    *,
    app_root: str | pathlib.Path | None = None,
    force_cpu: bool = False,
    fast: bool = False,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, typing.Any]:
    """Build hardware, warm cache, disk footprint, and preset readiness summary.

    Args:
        session_cache: Active :class:`ModelSessionCache` instance.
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
    root = resolve_app_root(app_root)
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
            _preset_file_stats(key, app_root=root)
            if is_available
            else (False, 0, 0, 0, "", "", False, [])
        )
        preset_files[key] = (
            _preset_resolved_paths(key, app_root=root) if is_available else []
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
            and preset_mirror_downloadable(key, mirror_url=mirror_url, app_root=root)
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
                "label": _PRESET_LABELS[key],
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
            "label": _PRESET_LABELS["custom"],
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
        cached = _read_hardware_probe_cache(resolved_cache_dir, root)
        presets_bytes = 0
        external_presets_bytes = 0
        raw_models_root = root / "models"
        local_models_root: pathlib.Path | None = None
        if not _is_reparse_or_symlink(raw_models_root) and raw_models_root.is_dir():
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
        _installed_generation_models_breakdown(
            app_root=root,
            default_files=default_files,
            cache_dir=resolved_cache_dir,
            resolved_preset_files=all_resolved_preset_files,
        )
    )
    models_bytes = presets_bytes + encoders_bytes
    cache_bytes = _feature_cache_bytes(resolved_cache_dir)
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
    _write_hardware_probe_cache(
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


def preset_mirror_downloadable(
    preset_name: str,
    *,
    mirror_url: str,
    app_root: pathlib.Path,
    desktop_launch_mod: typing.Any = desktop_launch,
) -> bool:
    """Return ``True`` when every checkpoint in ``preset_name`` can be fetched safely.

    Remote HTTP(S) mirrors require every checkpoint entry in the preset manifest
    to have a pinned SHA-256 digest so downloads never fail verification mid-flight.

    Args:
        preset_name: Generation preset name (e.g. ``"fast"`` or ``"champion"``).
        mirror_url: Validated mirror base URL.
        app_root: Portable root directory for resolving target paths.
        desktop_launch_mod: Injectable ``desktop_launch`` module.

    Returns:
        ``True`` if all preset checkpoints are downloadable and verified.
    """
    try:
        items = desktop_launch_mod.collect_preset_download_items(
            preset_name, base_url=mirror_url, app_root=app_root
        )
    except (FileNotFoundError, ValueError, OSError):
        return False
    if not items:
        return False
    is_remote = mirror_url.strip().lower().startswith(("http://", "https://"))
    return all(bool(item.sha256) for item in items) if is_remote else True


def _collect_known_manifest_targets(
    *,
    app_root: pathlib.Path | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build SHA-256 and basename lookup maps from known generation presets.

    Args:
        app_root: Optional app root for resolving bundled + overlay presets.

    Returns:
        Tuple of ``(sha_to_rel_path, basename_to_rel_paths)``.
    """
    sha_map: dict[str, str] = {}
    name_map: dict[str, list[str]] = {}
    for preset_name in presets.list_presets(app_root=app_root):
        try:
            loaded = presets.load_preset(preset_name, app_root=app_root)
        except (FileNotFoundError, ValueError, OSError):
            continue
        entries: list[tuple[str, str]] = [
            (spec.path, spec.sha256)
            for spec in (*loaded.stage1.models, *loaded.stage2.models)
        ]
        if loaded.stage1.combiner_path:
            entries.append((loaded.stage1.combiner_path, loaded.stage1.combiner_sha256))
        if loaded.stage2.meta_stacker_path:
            entries.append(
                (loaded.stage2.meta_stacker_path, loaded.stage2.meta_stacker_sha256)
            )
        kp_multi = loaded.stage2.decoding.get("selection_kind_planner_paths")
        if kp_multi:
            shas = loaded.stage2.kind_planner_sha256s
            for idx, kp_item in enumerate(kp_multi):
                entries.append((str(kp_item), shas[idx] if shas is not None else ""))
        elif kp_path := loaded.stage2.decoding.get("selection_kind_planner_path"):
            entries.append((str(kp_path), loaded.stage2.kind_planner_sha256))
        lv_path = loaded.stage2.decoding.get("selection_learned_verifier_path")
        if lv_path:
            entries.append((str(lv_path), loaded.stage2.learned_verifier_sha256))
        for rel, sha in entries:
            clean_rel = pathlib.PurePosixPath(rel.replace("\\", "/")).as_posix()
            if sha:
                sha_map[sha.lower()] = clean_rel
            base = pathlib.PurePosixPath(clean_rel).name
            bucket = name_map.setdefault(base, [])
            if clean_rel not in bucket:
                bucket.append(clean_rel)
    return sha_map, name_map


def import_local_models_folder(
    folder_path: str | pathlib.Path,
    *,
    app_root: str | pathlib.Path | None = None,
) -> list[str]:
    """Copy and validate local ``.pt`` checkpoints into ``<app_root>/models/``.

    Matches files first by SHA-256 digest against known presets, then by unique
    checkpoint basename, copying matched files into their manifest locations and
    placing unmatched ``.pt`` files under ``models/imported/``.

    Args:
        folder_path: Source folder containing ``.pt`` model checkpoints.
        app_root: Optional portable or repo root override.

    Returns:
        List of destination relative paths imported.

    Raises:
        FileNotFoundError: If ``folder_path`` does not exist or is not a folder.
    """
    src_dir = pathlib.Path(folder_path)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Models folder not found: {src_dir}")
    root = resolve_app_root(app_root)
    sha_map, name_map = _collect_known_manifest_targets(app_root=root)
    imported: list[str] = []

    for candidate in sorted(src_dir.rglob("*.pt")):
        if not candidate.is_file():
            continue
        digest = preset_loading.compute_file_sha256(candidate)
        rel_target: str | None = sha_map.get(digest)
        if rel_target is None:
            matches = name_map.get(candidate.name, [])
            rel_target = matches[0] if len(matches) == 1 else None
        if rel_target is None:
            rel_target = f"models/imported/{candidate.name}"
        pure = pathlib.PurePosixPath(rel_target)
        if pure.is_absolute() or ".." in pure.parts:
            continue
        dest = (root / pure.as_posix()).resolve()
        try:
            dest.relative_to(root)
        except ValueError:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if candidate.resolve() != dest:
            tmp_dest = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
            try:
                shutil.copy2(candidate, tmp_dest)
                tmp_dest.replace(dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_dest.unlink(missing_ok=True)
                raise
        imported.append(pure.as_posix())
    return imported


def _delete_dir_tree_no_follow(
    target_dir: pathlib.Path,
    *,
    remove_root: bool,
) -> tuple[int, int]:
    """Delete files inside ``target_dir`` without following symlinked directories.

    If ``target_dir`` itself is a symlink or does not exist, nothing is deleted
    so user-symlinked shared caches (e.g. ``~/.cache/huggingface``) are never
    traversed or wiped.

    Args:
        target_dir: Local directory path to empty or remove.
        remove_root: Whether to remove ``target_dir`` itself after emptying.

    Returns:
        Tuple of ``(removed_files, freed_bytes)``.
    """
    if _is_reparse_or_symlink(target_dir) or not target_dir.is_dir():
        return 0, 0
    removed = 0
    freed = 0
    dirs_to_rmdir: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(
        target_dir, topdown=True, followlinks=False
    ):
        cur = pathlib.Path(dirpath)
        real_subdirs: list[str] = []
        for dname in dirnames:
            sub = cur / dname
            if _is_reparse_or_symlink(sub):
                # Never descend into symlinks or Windows NTFS junctions; remove only the link.
                try:
                    sub.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    try:
                        sub.rmdir()
                        removed += 1
                    except OSError:
                        pass
            else:
                real_subdirs.append(dname)
                dirs_to_rmdir.append(sub)
        dirnames[:] = real_subdirs
        for fname in filenames:
            fp = cur / fname
            try:
                size = int(fp.stat().st_size) if not _is_reparse_or_symlink(fp) else 0
            except OSError:
                size = 0
            try:
                fp.unlink(missing_ok=True)
                removed += 1
                freed += size
            except OSError:
                pass
    for sub_dir in reversed(dirs_to_rmdir):
        with contextlib.suppress(OSError):
            sub_dir.rmdir()
    if remove_root:
        with contextlib.suppress(OSError):
            target_dir.rmdir()
    return removed, freed


def remove_installed_models(
    target: str,
    *,
    session_cache: ModelSessionCache | None = None,
    app_root: str | pathlib.Path | None = None,
) -> tuple[int, int]:
    """Remove downloaded preset checkpoints or all installed model weights from disk.

    Unloads cached PyTorch models and auxiliary audio encoders first so open
    file handles are released cleanly before deleting files on Windows. Never
    follows symlinked model or cache directories.

    Args:
        target: ``"fast"``, ``"champion"``, ``"encoders"``, or ``"all"``.
        session_cache: Optional active :class:`ModelSessionCache` to unload first.
        app_root: Optional portable or repository root override.

    Returns:
        Tuple of ``(removed_files, freed_bytes)``.

    Raises:
        ValueError: If ``target`` is not ``"fast"``, ``"champion"``,
            ``"encoders"``, or ``"all"``.
    """
    clean_target = str(target or "").strip().lower()
    if clean_target not in {"fast", "champion", "encoders", "all"}:
        raise ValueError(f"Unsupported model removal target: {target!r}")

    if session_cache is not None:
        session_cache.unload()
    release_aux_feature_models(evict=True)

    root = resolve_app_root(app_root)
    raw_models_root = root / "models"
    removed = 0
    freed = 0

    def _unlink_file(path: pathlib.Path) -> None:
        nonlocal removed, freed
        try:
            size = int(path.stat().st_size) if not path.is_symlink() else 0
        except OSError:
            size = 0
        try:
            path.unlink(missing_ok=True)
            removed += 1
            freed += size
        except OSError:
            pass

    if clean_target in {"fast", "champion"}:
        if _is_reparse_or_symlink(raw_models_root):
            return 0, 0
        models_root = raw_models_root.resolve()
        own_files = _preset_resolved_paths(clean_target, app_root=root)
        protected: set[pathlib.Path] = set()
        for other in ("fast", "champion"):
            if other == clean_target:
                continue
            other_ready, *_ = _preset_file_stats(other, app_root=root)
            if other_ready:
                protected.update(_preset_resolved_paths(other, app_root=root))
        for fp in own_files:
            if fp in protected:
                continue
            _unlink_file(fp)
        _prune_empty_dirs(models_root)
        return removed, freed

    if clean_target == "encoders":
        cache_dir = pretrained.get_default_cache_dir()
        for subdir_name in ("hf_cache", "torch_cache"):
            r_sub, f_sub = _delete_dir_tree_no_follow(
                cache_dir / subdir_name, remove_root=True
            )
            removed += r_sub
            freed += f_sub
        return removed, freed

    # target == "all": remove checkpoints under <app_root>/models plus
    # fallback checkpoints and audio encoder weights under cache_dir without
    # following symlinked directories.
    r_mod, f_mod = _delete_dir_tree_no_follow(raw_models_root, remove_root=False)
    removed += r_mod
    freed += f_mod

    cache_dir = pretrained.get_default_cache_dir()
    for subdir_name in ("models", "hf_cache", "torch_cache"):
        r_sub, f_sub = _delete_dir_tree_no_follow(
            cache_dir / subdir_name, remove_root=True
        )
        removed += r_sub
        freed += f_sub
    return removed, freed


def clear_desktop_cache(*, cache_dir: pathlib.Path | None = None) -> int:
    """Clear temporary song feature, cover, preview, and installer wheel caches.

    Preserves downloaded model checkpoints and audio encoder weights
    (``hf_cache``, ``torch_cache``) and never follows symlinked directories.

    Args:
        cache_dir: Optional cache root override (defaults to
            :func:`pretrained.get_default_cache_dir`).

    Returns:
        Total number of removed cache files.
    """
    removed = int(pretrained.clear_mert_cache())
    target_cache = (
        pathlib.Path(cache_dir).resolve()
        if cache_dir is not None
        else pretrained.get_default_cache_dir()
    )
    for subdir_name in (
        "desktop_covers",
        "previews",
        "uv_cache",
    ):
        r_sub, _ = _delete_dir_tree_no_follow(
            target_cache / subdir_name, remove_root=True
        )
        removed += r_sub
    return removed


class ModelDownloadManager:
    """Background preset/default model downloader with SSE subscriber streams."""

    def __init__(
        self,
        *,
        app_root: str | pathlib.Path | None = None,
        custom_paths_getter: (
            collections.abc.Callable[[], collections.abc.Iterable[str]] | None
        ) = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._app_root = app_root
        self._custom_paths_getter = custom_paths_getter
        self._logs = logs
        self._lock = threading.Lock()
        self._downloads: dict[str, dict[str, typing.Any]] = {}
        self._subscribers: dict[
            str, list[queue.Queue[dict[str, typing.Any] | None]]
        ] = {}

    def start(
        self,
        preset_name: str,
        *,
        on_finish: collections.abc.Callable[[], None] | None = None,
    ) -> dict[str, typing.Any]:
        """Launch a background download for ``preset_name``.

        Args:
            preset_name: Preset key (``"fast"``, ``"champion"``, or ``"default"``).
            on_finish: Optional callback invoked once the background worker exits.

        Returns:
            Initial download snapshot containing ``download_id`` and ``status``.
        """
        dl_id = uuid.uuid4().hex[:12]
        snapshot: dict[str, typing.Any] = {
            "download_id": dl_id,
            "preset": preset_name,
            "status": "running",
            "progress": 0.0,
            "current_file": "",
            "bytes_done": 0,
            "total_bytes": 0,
            "message": f"Starting {preset_name} download",
            "error": None,
        }
        with self._lock:
            self._downloads[dl_id] = snapshot
            self._subscribers[dl_id] = []
            initial_snapshot = dict(snapshot)
        thread = threading.Thread(
            target=self._run_download,
            args=(dl_id, preset_name, on_finish),
            daemon=True,
        )
        desktop_logs.log_event(
            self._logs, f"Model download [{dl_id}] started: preset={preset_name}"
        )
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._downloads[dl_id]["status"] = "error"
                self._downloads[dl_id]["error"] = "Failed to start download thread"
            raise
        return initial_snapshot

    def is_running(self) -> bool:
        """Return ``True`` while any model download is currently running."""
        with self._lock:
            return any(
                snap.get("status") == "running" for snap in self._downloads.values()
            )

    def get(self, download_id: str) -> dict[str, typing.Any] | None:
        """Return latest snapshot for ``download_id`` or ``None``."""
        with self._lock:
            snap = self._downloads.get(download_id)
            return dict(snap) if snap is not None else None

    def subscribe(
        self, download_id: str
    ) -> queue.Queue[dict[str, typing.Any] | None] | None:
        """Subscribe to progress events for ``download_id``.

        Args:
            download_id: Target download identifier.

        Returns:
            Queue receiving event snapshots followed by ``None`` at completion,
            or ``None`` if ``download_id`` is unknown.
        """
        q: queue.Queue[dict[str, typing.Any] | None] = queue.Queue()
        with self._lock:
            snap = self._downloads.get(download_id)
            if snap is None:
                return None
            q.put(dict(snap))
            if snap["status"] != "running":
                q.put(None)
            else:
                self._subscribers.setdefault(download_id, []).append(q)
        return q

    def unsubscribe(
        self,
        download_id: str,
        q: queue.Queue[dict[str, typing.Any] | None],
    ) -> None:
        """Remove a subscriber queue from ``download_id``."""
        with self._lock:
            subs = self._subscribers.get(download_id)
            if subs and q in subs:
                subs.remove(q)

    def _emit(
        self,
        dl_id: str,
        *,
        finish: bool = False,
        **updates: typing.Any,
    ) -> None:
        """Update snapshot state and fan out to active subscribers."""
        with self._lock:
            snap = self._downloads[dl_id]
            snap.update(updates)
            payload = dict(snap)
            subs = list(self._subscribers.get(dl_id, []))
            if finish:
                self._subscribers[dl_id] = []
        for q in subs:
            q.put(payload)
            if finish:
                q.put(None)

    def _run_download(
        self,
        dl_id: str,
        preset_name: str,
        on_finish: collections.abc.Callable[[], None] | None = None,
    ) -> None:
        """Execute mirror download or built-in default download inside worker."""
        root = resolve_app_root(self._app_root)
        finish_called = False

        def _invoke_finish_once() -> None:
            nonlocal finish_called
            if not finish_called and on_finish is not None:
                finish_called = True
                on_finish()

        try:
            if preset_name == presets.CUSTOM_PRESET_NAME:
                raise ValueError(
                    "Custom checkpoints cannot be downloaded; pick local .pt files."
                )
            mirror_url = desktop_launch.resolve_weights_base_url(app_root=root)
            if preset_name == "default":
                self._emit(
                    dl_id,
                    progress=0.1,
                    current_file="onset",
                    message="Downloading default onset model",
                )
                pretrained.resolve_onset_model_path(None)
                self._emit(
                    dl_id,
                    progress=0.55,
                    current_file="arrow",
                    message="Downloading default arrow model",
                )
                pretrained.resolve_arrow_model_path(None)
                _invoke_finish_once()
                desktop_logs.log_event(
                    self._logs,
                    f"Model download [{dl_id}] complete: default models ready",
                )
                self._emit(
                    dl_id,
                    finish=True,
                    status="done",
                    progress=1.0,
                    current_file="",
                    message="Default models ready",
                )
                return
            if not mirror_url:
                raise ValueError(
                    f"No download mirror configured for preset {preset_name!r}; "
                    "use Import Folder or choose Default."
                )

            with contextlib.suppress(Exception):
                desktop_launch.refresh_remote_presets(
                    root, base_url=mirror_url, force=True
                )

            try:
                expected_items = desktop_launch.collect_preset_download_items(
                    preset_name, base_url=mirror_url, app_root=root
                )
                file_order = [item.rel_path for item in expected_items]
            except (FileNotFoundError, ValueError, OSError):
                file_order = []
            seen_order: list[str] = []
            logged_files: set[str] = set()

            def _progress(rel_path: str, done: int, total: int | None) -> None:
                if file_order:
                    total_files = len(file_order)
                    file_idx = (
                        file_order.index(rel_path) if rel_path in file_order else 0
                    )
                else:
                    if rel_path not in seen_order:
                        seen_order.append(rel_path)
                    total_files = max(1, len(seen_order))
                    file_idx = seen_order.index(rel_path)
                file_frac = (
                    min(1.0, float(done) / float(total))
                    if total is not None and total > 0
                    else 0.0
                )
                overall = (float(file_idx) + file_frac) / float(total_files)
                short_name = pathlib.PurePosixPath(rel_path).name
                if rel_path not in logged_files:
                    logged_files.add(rel_path)
                    size_note = (
                        f" ({float(total) / (1024 * 1024):.1f} MB)"
                        if total is not None and total > 0
                        else ""
                    )
                    desktop_logs.log_event(
                        self._logs,
                        f"Model download [{dl_id}] {file_idx + 1}/{total_files}: "
                        f"{short_name}{size_note}",
                    )
                self._emit(
                    dl_id,
                    progress=min(0.99, round(overall, 4)),
                    current_file=rel_path,
                    bytes_done=int(done),
                    total_bytes=int(total or 0),
                    message=f"Downloading {file_idx + 1}/{total_files}: {short_name}",
                )

            desktop_launch.ensure_preset_weights(
                preset_name,
                app_root=root,
                base_url=mirror_url,
                progress_cb=_progress,
            )
            with contextlib.suppress(Exception):
                custom_paths = (
                    tuple(self._custom_paths_getter())
                    if self._custom_paths_getter is not None
                    else ()
                )
                desktop_updates.prune_superseded_release_checkpoints(
                    root,
                    custom_paths=custom_paths,
                    only_if_portable=True,
                )
            _invoke_finish_once()
            desktop_logs.log_event(
                self._logs,
                f"Model download [{dl_id}] complete: {preset_name} models ready",
            )
            self._emit(
                dl_id,
                finish=True,
                status="done",
                progress=1.0,
                current_file="",
                message=f"{preset_name} models ready",
            )
        except Exception as exc:  # noqa: BLE001
            _invoke_finish_once()
            desktop_logs.log_exception(
                self._logs, f"Model download [{dl_id}] failed ({preset_name})", exc
            )
            self._emit(
                dl_id,
                finish=True,
                status="error",
                error=str(exc),
                message="Download failed",
            )
        finally:
            _invoke_finish_once()


__all__ = [
    "ModelDownloadManager",
    "ModelSessionCache",
    "clear_desktop_cache",
    "directory_size_bytes",
    "get_models_overview",
    "import_local_models_folder",
    "preset_mirror_downloadable",
    "release_aux_feature_models",
    "remove_installed_models",
    "resolve_app_root",
]
