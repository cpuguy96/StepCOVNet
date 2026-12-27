"""Warm model cache, hardware/disk overview, local import, and model downloads."""

from __future__ import annotations

import contextlib
import gc
import os
import pathlib
import queue
import shutil
import threading
import typing
import uuid

import torch

from stepcovnet.core import pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import preset_loading, preset_sync, presets
from stepcovnet.slot48 import stems48
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.stage2 import kind_planner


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
        with contextlib.suppress(Exception):
            ssl_cache.clear_ssl_model_cache(intentional=True)
        with contextlib.suppress(Exception):
            stems48.release_hdemucs_cache()
        with contextlib.suppress(Exception):
            kind_planner.release_cached_kind_planners()
        gc.collect()
    else:
        with contextlib.suppress(Exception):
            ssl_cache.offload_ssl_models_to_cpu()
        with contextlib.suppress(Exception):
            stems48.clear_stems_separation_cache()
        with contextlib.suppress(Exception):
            kind_planner.release_cached_kind_planners()
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


_PRESET_LABELS: dict[str, str] = {
    "fast": "Fast",
    "champion": "Studio Best",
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
        if torch.cuda.is_available():
            try:
                vram_mb = round(
                    float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 1
                )
            except Exception:  # noqa: BLE001
                vram_mb = 0.0
        return {
            "warm_preset": warm_preset,
            "device": device,
            "loaded": loaded,
            "vram_mb": vram_mb,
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


def _installed_generation_models_bytes(
    *,
    app_root: pathlib.Path,
    default_files: list[pathlib.Path],
) -> int:
    """Return deduplicated disk bytes used by installed generation model weights."""
    seen: set[pathlib.Path] = set()
    total = 0

    def _add_file(file_path: pathlib.Path) -> None:
        nonlocal total
        try:
            resolved = file_path.resolve()
            if resolved in seen or not resolved.is_file():
                return
            seen.add(resolved)
            total += int(resolved.stat().st_size)
        except OSError:
            return

    for key in presets.list_presets(app_root=app_root):
        try:
            loaded = presets.load_preset(key, app_root=app_root)
        except (FileNotFoundError, ValueError, OSError):
            continue
        rels = [spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)]
        if loaded.stage2.meta_stacker_path:
            rels.append(loaded.stage2.meta_stacker_path)
        kp_path = loaded.stage2.decoding.get("selection_kind_planner_path")
        if kp_path:
            rels.append(str(kp_path))
        for rel in rels:
            try:
                _add_file(presets.resolve_checkpoint_path(rel, base_dir=app_root))
            except (FileNotFoundError, ValueError, OSError):
                continue

    for extra_dir in (
        app_root / "models" / "release",
        app_root / "models" / "imported",
    ):
        try:
            resolved_dir = extra_dir.resolve()
        except OSError:
            continue
        if resolved_dir.is_dir():
            for item in resolved_dir.rglob("*.pt"):
                if not item.is_symlink():
                    _add_file(item)

    for df in default_files:
        _add_file(df)
    return total


def _feature_cache_bytes(cache_dir: pathlib.Path) -> int:
    """Return total bytes in clearable temporary caches (excluding saved models)."""
    total = 0
    mert_dir = pretrained.get_default_mert_cache_dir()
    seen_dirs: set[pathlib.Path] = set()
    for cand in (
        mert_dir,
        cache_dir / "desktop_covers",
        cache_dir / "previews",
        cache_dir / "hf_cache",
        cache_dir / "torch_cache",
        cache_dir / "uv_cache",
    ):
        if cand is None:
            continue
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen_dirs or not resolved.is_dir():
            continue
        seen_dirs.add(resolved)
        total += directory_size_bytes(resolved)
    return total


def _preset_file_stats(
    preset_name: str,
    *,
    app_root: pathlib.Path,
) -> tuple[bool, int, int, int, str, str, bool]:
    """Return readiness, ready count, file count, byte size, version, description, and SHA flag."""
    try:
        loaded = presets.load_preset(preset_name, app_root=app_root)
    except (FileNotFoundError, ValueError, OSError):
        return (False, 0, 0, 0, "", "", False)
    paths: list[str] = [
        spec.path for spec in (*loaded.stage1.models, *loaded.stage2.models)
    ]
    if loaded.stage2.meta_stacker_path:
        paths.append(loaded.stage2.meta_stacker_path)
    kp_path = loaded.stage2.decoding.get("selection_kind_planner_path")
    if kp_path:
        paths.append(str(kp_path))
    unique_rels = list(dict.fromkeys(paths))
    ready_count = 0
    total_bytes = 0
    for rel in unique_rels:
        try:
            resolved = presets.resolve_checkpoint_path(rel, base_dir=app_root)
            total_bytes += int(resolved.stat().st_size)
            ready_count += 1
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
    )


def get_models_overview(
    session_cache: ModelSessionCache,
    *,
    app_root: str | pathlib.Path | None = None,
    force_cpu: bool = False,
) -> dict[str, typing.Any]:
    """Build hardware, warm cache, disk footprint, and preset readiness summary.

    Args:
        session_cache: Active :class:`ModelSessionCache` instance.
        app_root: Optional app root override.
        force_cpu: Whether the user forced CPU inference in preferences.

    Returns:
        JSON-ready models overview dictionary matching ``GET /api/models``.
    """
    root = resolve_app_root(app_root)
    accel = desktop_launch.detect_accelerator()
    try:
        mirror_url = desktop_launch.resolve_weights_base_url(app_root=root)
    except ValueError:
        mirror_url = None
    available_presets = presets.list_presets(app_root=root)
    cache_dir = pretrained.get_default_cache_dir()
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

    preset_entries: list[dict[str, typing.Any]] = []
    for key in ("fast", "champion"):
        is_available = key in available_presets
        ready, ready_count, file_count, total_bytes, version, desc, sha_flag = (
            _preset_file_stats(key, app_root=root)
            if is_available
            else (False, 0, 0, 0, "", "", False)
        )
        mirror_ready = bool(
            mirror_url
            and is_available
            and preset_mirror_downloadable(key, mirror_url=mirror_url, app_root=root)
        )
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

    models_bytes = _installed_generation_models_bytes(
        app_root=root,
        default_files=default_files,
    )
    cache_bytes = _feature_cache_bytes(cache_dir)
    accel_caps = desktop_accel.get_acceleration_capabilities(
        root, cuda_available=accel.cuda_available
    )

    return {
        "hardware": {
            "device_type": "cpu" if force_cpu else accel.device_type,
            "device_name": "CPU (forced)" if force_cpu else accel.device_name,
            "cuda_available": accel.cuda_available,
            "mps_available": accel.mps_available,
            "torch_version": accel.torch_version,
            "force_cpu": force_cpu,
            "nvidia_gpu_name": accel_caps["nvidia_gpu_name"],
            "can_install_cuda": accel_caps["can_install_cuda"],
            "can_switch_to_cpu": accel_caps["can_switch_to_cpu"],
        },
        "session": session_cache.status(),
        "disk": {
            "app_root": str(root),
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
        if loaded.stage2.meta_stacker_path:
            entries.append(
                (loaded.stage2.meta_stacker_path, loaded.stage2.meta_stacker_sha256)
            )
        kp_path = loaded.stage2.decoding.get("selection_kind_planner_path")
        if kp_path:
            entries.append((str(kp_path), loaded.stage2.kind_planner_sha256))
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
            shutil.copy2(candidate, dest)
        imported.append(pure.as_posix())
    return imported


def clear_desktop_cache() -> int:
    """Clear temporary audio feature, cover, preview, and tool caches.

    Preserves downloaded model checkpoints so clearing temporary caches matches
    the ``disk.cache_bytes`` meter.

    Returns:
        Total number of removed cache files.
    """
    removed = int(pretrained.clear_mert_cache())
    cache_dir = pretrained.get_default_cache_dir()
    for subdir_name in (
        "desktop_covers",
        "previews",
        "hf_cache",
        "torch_cache",
        "uv_cache",
    ):
        sub_dir = cache_dir / subdir_name
        if not sub_dir.is_dir():
            continue
        for item in list(sub_dir.rglob("*")):
            if item.is_file() or item.is_symlink():
                try:
                    item.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        shutil.rmtree(sub_dir, ignore_errors=True)
    return removed


class ModelDownloadManager:
    """Background preset/default model downloader with SSE subscriber streams."""

    def __init__(self, *, app_root: str | pathlib.Path | None = None) -> None:
        self._app_root = app_root
        self._lock = threading.Lock()
        self._downloads: dict[str, dict[str, typing.Any]] = {}
        self._subscribers: dict[
            str, list[queue.Queue[dict[str, typing.Any] | None]]
        ] = {}

    def start(self, preset_name: str) -> dict[str, typing.Any]:
        """Launch a background download for ``preset_name``.

        Args:
            preset_name: Preset key (``"fast"``, ``"champion"``, or ``"default"``).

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
        thread = threading.Thread(
            target=self._run_download,
            args=(dl_id, preset_name),
            daemon=True,
        )
        thread.start()
        return dict(snapshot)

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

    def _run_download(self, dl_id: str, preset_name: str) -> None:
        """Execute mirror download or built-in default download inside worker."""
        root = resolve_app_root(self._app_root)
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
            self._emit(
                dl_id,
                finish=True,
                status="done",
                progress=1.0,
                current_file="",
                message=f"{preset_name} models ready",
            )
        except Exception as exc:  # noqa: BLE001
            self._emit(
                dl_id,
                finish=True,
                status="error",
                error=str(exc),
                message="Download failed",
            )


__all__ = [
    "ModelDownloadManager",
    "ModelSessionCache",
    "clear_desktop_cache",
    "directory_size_bytes",
    "get_models_overview",
    "import_local_models_folder",
    "preset_mirror_downloadable",
    "release_aux_feature_models",
    "resolve_app_root",
]
