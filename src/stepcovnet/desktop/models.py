"""Warm model cache, hardware/disk overview, local import, and model downloads."""

from __future__ import annotations

import collections.abc
import contextlib
import gc
import importlib
import pathlib
import shutil  # noqa: F401
import sys
import threading
import typing

from stepcovnet.core import pretrained  # noqa: F401
from stepcovnet.desktop import accel as desktop_accel  # noqa: F401
from stepcovnet.desktop import launch as desktop_launch  # noqa: F401
from stepcovnet.desktop import (
    models_download,
    models_manage,
    models_overview,
    models_storage,
)
from stepcovnet.generator import presets  # noqa: F401

HARDWARE_PROBE_CACHE_FILENAME = models_overview.HARDWARE_PROBE_CACHE_FILENAME
_PRESET_LABELS = models_overview.PRESET_LABELS
_hardware_probe_cache_key = models_overview.hardware_probe_cache_key
_installed_generation_models_bytes = models_storage.installed_generation_models_bytes
_preset_file_stats = models_storage.preset_file_stats
_preset_resolved_paths = models_storage.preset_resolved_paths
_collect_known_manifest_targets = models_storage.collect_known_manifest_targets

ModelDownloadManager = models_download.ModelDownloadManager
clear_desktop_cache = models_manage.clear_desktop_cache
directory_size_bytes = models_storage.directory_size_bytes
get_models_overview = models_overview.get_models_overview
import_local_models_folder = models_manage.import_local_models_folder
preset_mirror_downloadable = models_download.preset_mirror_downloadable
resolve_app_root = models_storage.resolve_app_root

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

    def _unload_before_delete() -> None:
        if session_cache is not None:
            session_cache.unload()
        release_aux_feature_models(evict=True)

    return models_manage.remove_installed_model_files(
        target,
        app_root=app_root,
        before_delete=_unload_before_delete,
    )


__all__ = [
    "HARDWARE_PROBE_CACHE_FILENAME",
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
