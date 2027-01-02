"""Shared stage helpers, audio discovery, and warm model resolution for desktop jobs."""

from __future__ import annotations

import collections.abc
import contextlib
import importlib
import pathlib
import threading
import time
import typing
from typing import TYPE_CHECKING

from stepcovnet.core import download_cancel, pretrained
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_loading, presets

if TYPE_CHECKING:
    import torch

    from stepcovnet.stage1 import inference as stage1_inference

LAZY_MODULES: dict[str, str] = {
    "generator": "stepcovnet.generator",
    "runtime": "stepcovnet.runtime",
    "sm_format": "stepcovnet.generator.sm_format",
    "stage1_inference": "stepcovnet.stage1.inference",
    "torch": "torch",
}
_LOADED_MODULES: dict[str, typing.Any] = {}

LOCK_WAIT_POLL_SEC: float = 0.15
DL_UI_THROTTLE_SEC: float = 0.12

STAGE_DEFS: tuple[tuple[str, str], ...] = (
    ("audio", "Audio"),
    ("beats", "Beats"),
    ("stage1", "Timing"),
    ("stage2", "Footwork"),
    ("export", "Export"),
)


class JobCancelledError(RuntimeError):
    """Raised internally when a job's cooperative cancel event is set."""


def require_module(alias: str) -> typing.Any:
    """Return a lazily imported ML/generation module.

    Args:
        alias: Key in :data:`LAZY_MODULES` identifying the target module.

    Returns:
        Imported Python module object.
    """
    existing = _LOADED_MODULES.get(alias)
    if existing is not None:
        return existing
    mod = importlib.import_module(LAZY_MODULES[alias])
    _LOADED_MODULES[alias] = mod
    return mod


def _collect_audio_path(
    candidate: pathlib.Path,
    exts: set[str],
    seen: set[pathlib.Path],
    found: list[pathlib.Path],
) -> None:
    """Resolve ``candidate`` and append it if it is a new supported audio file."""
    try:
        resolved = candidate.resolve(strict=True)
        is_file = resolved.is_file()
    except (OSError, RuntimeError, ValueError):
        return
    if is_file and resolved.suffix.lower() in exts and resolved not in seen:
        seen.add(resolved)
        found.append(resolved)


def discover_audio_files(paths: collections.abc.Sequence[str]) -> list[pathlib.Path]:
    """Expand file and directory paths into deduplicated supported audio files.

    Args:
        paths: Mix of audio file paths and folder paths.

    Returns:
        Ordered, deduplicated list of existing audio file paths.
    """
    exts = set(desktop_sm.SUPPORTED_AUDIO_EXTENSIONS)
    found: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for raw in paths:
        if not raw or not str(raw).strip():
            continue
        try:
            resolved = pathlib.Path(str(raw).strip()).resolve()
            if resolved.is_file():
                if resolved.suffix.lower() in exts and resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
            elif resolved.is_dir():
                for child in sorted(resolved.rglob("*")):
                    _collect_audio_path(child, exts, seen, found)
        except (OSError, RuntimeError, ValueError):
            continue
    return found


def make_initial_stages() -> list[dict[str, typing.Any]]:
    """Build initial pending stage list for a job snapshot.

    Returns:
        List of stage dictionaries initialized to ``pending`` with ``0.0`` progress.
    """
    return [
        {"id": sid, "label": label, "status": "pending", "progress": 0.0}
        for sid, label in STAGE_DEFS
    ]


def set_stage_state(
    stages: list[dict[str, typing.Any]],
    active_id: str,
    *,
    stage_status: str = "active",
    stage_progress: float = 0.0,
) -> list[dict[str, typing.Any]]:
    """Return a copy of ``stages`` updated so preceding stages are ``done``.

    Args:
        stages: Current stage list snapshot.
        active_id: Identifier of the active stage from :data:`STAGE_DEFS`.
        stage_status: Status string for the active stage.
        stage_progress: Fractional progress for the active stage when not ``done``.

    Returns:
        Updated shallow-copied stage list.
    """
    order = [sid for sid, _ in STAGE_DEFS]
    active_idx = order.index(active_id) if active_id in order else 0
    updated: list[dict[str, typing.Any]] = []
    for idx, entry in enumerate(stages):
        row = dict(entry)
        if idx < active_idx:
            row["status"] = "done"
            row["progress"] = 1.0
        elif idx == active_idx:
            row["status"] = stage_status
            row["progress"] = 1.0 if stage_status == "done" else float(stage_progress)
        else:
            row["status"] = "pending"
            row["progress"] = 0.0
        updated.append(row)
    return updated


def dedup_stage_log_line(
    prefix: str,
    stage_id: str,
    message: str,
    bpm: float | None,
    state: list[typing.Any],
) -> str | None:
    """Format a deduplicated stage log line, collapsing per-percent download ticks.

    Args:
        prefix: Job or batch item identifier prefix.
        stage_id: Active pipeline stage identifier.
        message: Human-readable stage status message.
        bpm: Optional detected tempo in beats per minute.
        state: Two-element mutable dedup state ``[last_stage_key, last_dl_prefix]``.

    Returns:
        Formatted log line when the message changed, otherwise ``None``.
    """
    if message.startswith("Downloading "):
        dl_prefix = message.split(" (", 1)[0]
        if dl_prefix != state[1]:
            state[1] = dl_prefix
            state[0] = (stage_id, dl_prefix)
            return f"[{prefix}] [{stage_id}] {dl_prefix}"
        return None
    state[1] = ""
    stage_key = (stage_id, message)
    if stage_key != state[0]:
        state[0] = stage_key
        bpm_suffix = f" ({bpm:.2f} BPM)" if bpm is not None else ""
        return f"[{prefix}] [{stage_id}] {message}{bpm_suffix}"
    return None


def collect_torch_modules(
    obj: typing.Any,
    *,
    seen: set[int] | None = None,
    depth: int = 0,
) -> list[torch.nn.Module]:
    """Collect unique ``torch.nn.Module`` instances from model wrappers.

    Args:
        obj: Model or wrapper object to traverse.
        seen: Optional set of already-visited ``id(module)`` integers.
        depth: Current recursion depth (capped at ``3``).

    Returns:
        List of unique ``torch.nn.Module`` instances discovered.
    """
    if obj is None or depth > 3:
        return []
    torch_mod = require_module("torch")
    visited = seen if seen is not None else set()
    found: list[torch.nn.Module] = []
    if isinstance(obj, torch_mod.nn.Module):
        obj_id = id(obj)
        if obj_id not in visited:
            visited.add(obj_id)
            found.append(obj)
        return found
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found.extend(collect_torch_modules(item, seen=visited, depth=depth + 1))
        return found
    for attr in ("model", "models", "members", "meta_stacker"):
        child = getattr(obj, attr, None)
        if child is not None:
            found.extend(collect_torch_modules(child, seen=visited, depth=depth + 1))
    return found


def resolve_difficulty_presets(
    raw_difficulties: typing.Any,
) -> tuple[stage1_inference.DifficultyPreset, ...]:
    """Filter ``DEFAULT_DIFFICULTY_PACK`` to the user-selected difficulty names.

    Args:
        raw_difficulties: Optional sequence of difficulty names from settings.

    Returns:
        Tuple of matching :class:`DifficultyPreset` entries, or the full pack.
    """
    s1_inf = require_module("stage1_inference")
    pack = s1_inf.DEFAULT_DIFFICULTY_PACK
    if not isinstance(raw_difficulties, (list, tuple)):
        return pack
    wanted = {
        str(item).strip().lower() for item in raw_difficulties if str(item).strip()
    }
    selected = tuple(p for p in pack if p.name.lower() in wanted)
    return selected if selected else pack


def resolve_warm_models(
    session_cache: desktop_models.ModelSessionCache,
    settings: dict[str, typing.Any],
    *,
    app_root: pathlib.Path | None = None,
    cancel_event: threading.Event | None = None,
    on_download_progress: collections.abc.Callable[[str, int, int | None], None]
    | None = None,
    pretrained_mod: typing.Any = pretrained,
    beat_tracking_mod: typing.Any = None,
    generator_mod: typing.Any = None,
    presets_mod: typing.Any = presets,
    preset_loading_mod: typing.Any = preset_loading,
    desktop_launch_mod: typing.Any = desktop_launch,
    logs: desktop_logs.DesktopLogBuffer | None = None,
) -> tuple[typing.Any, typing.Any, dict[str, typing.Any], str]:
    """Load or reuse warm Stage-1 and Stage-2 models matching ``settings``.

    When a named preset's checkpoints are not yet downloaded locally and a
    verified mirror URL is configured, automatically downloads the preset into
    ``<app_root>/models/release/...`` before loading so the Models tab reflects
    the downloaded preset immediately.

    Args:
        session_cache: Active :class:`ModelSessionCache`.
        settings: Merged generation settings dictionary.
        app_root: Optional app root for resolving preset checkpoints.
        cancel_event: Optional cooperative cancellation event checked between
            downloads and checkpoint loads.
        on_download_progress: Optional callback ``(rel_path, done, total)``
            invoked when downloading missing preset weights on demand.
        pretrained_mod: Injectable ``pretrained`` module.
        beat_tracking_mod: Injectable Stage-1 inference module.
        generator_mod: Injectable generator module.
        presets_mod: Injectable ``presets`` module.
        preset_loading_mod: Injectable ``preset_loading`` module.
        desktop_launch_mod: Injectable ``desktop_launch`` module.
        logs: Optional desktop log buffer for load and download telemetry.

    Returns:
        Tuple ``(onset_model, arrow_model, preset_kwargs, preset_label)``.

    Raises:
        JobCancelledError: If ``cancel_event`` is triggered while downloading
            or loading checkpoints.
    """

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled by user.")

    _check_cancel()
    runtime_mod = require_module("runtime")
    if beat_tracking_mod is None:
        beat_tracking_mod = require_module("stage1_inference")
    if generator_mod is None:
        generator_mod = require_module("generator")
    force_cpu = bool(settings.get("force_cpu", False))
    device = runtime_mod.resolve_device("cpu" if force_cpu else "auto")
    device_str = str(device)
    onset_override = str(settings.get("onset_model_path") or "").strip()
    arrow_override = str(settings.get("arrow_model_path") or "").strip()
    raw_preset = str(settings.get("preset") or "").strip() or "fast"
    cache_key = f"{raw_preset}|{onset_override}|{arrow_override}"

    cached = session_cache.get(cache_key, device_str)
    if cached is not None:
        desktop_logs.log_event(
            logs, f"Reusing warm models: preset={raw_preset}, device={device_str}"
        )
        return (cached[0], cached[1], cached[2], raw_preset)

    preset_kwargs: dict[str, typing.Any] = {}
    use_preset = raw_preset not in {presets_mod.CUSTOM_PRESET_NAME, "default"}
    if (
        use_preset
        and not onset_override
        and not arrow_override
        and not preset_loading_mod.preset_checkpoints_available(
            raw_preset, base_dir=app_root, app_root=app_root
        )
    ):
        sync_root = desktop_models.resolve_app_root(app_root)
        try:
            mirror_url = desktop_launch_mod.resolve_weights_base_url(app_root=sync_root)
        except ValueError:
            mirror_url = None
        if mirror_url and desktop_models.preset_mirror_downloadable(
            raw_preset,
            mirror_url=mirror_url,
            app_root=sync_root,
            desktop_launch_mod=desktop_launch_mod,
        ):
            _check_cancel()
            desktop_logs.log_event(
                logs, f"Downloading missing weights for preset={raw_preset}"
            )
            try:
                desktop_launch_mod.ensure_preset_weights(
                    raw_preset,
                    app_root=sync_root,
                    base_url=mirror_url,
                    progress_cb=on_download_progress,
                    cancel_event=cancel_event,
                )
            except download_cancel.DownloadCancelledError as exc:
                raise JobCancelledError("Cancelled by user.") from exc
            _check_cancel()
            with contextlib.suppress(Exception):
                desktop_updates.prune_superseded_release_checkpoints(
                    sync_root,
                    custom_paths=(onset_override, arrow_override),
                    only_if_portable=True,
                )
            use_preset = preset_loading_mod.preset_checkpoints_available(
                raw_preset, base_dir=app_root, app_root=app_root
            )
        else:
            use_preset = False

    effective_preset = (
        raw_preset
        if use_preset
        else (
            presets_mod.CUSTOM_PRESET_NAME
            if (onset_override or arrow_override)
            else "default"
        )
    )
    effective_cache_key = f"{effective_preset}|{onset_override}|{arrow_override}"
    if effective_cache_key != cache_key:
        cached_fallback = session_cache.get(effective_cache_key, device_str)
        if cached_fallback is not None:
            desktop_logs.log_event(
                logs,
                f"Reusing warm models: preset={effective_preset}, device={device_str}",
            )
            return (
                cached_fallback[0],
                cached_fallback[1],
                cached_fallback[2],
                effective_preset,
            )

    _check_cancel()
    load_t0 = time.monotonic()
    desktop_logs.log_event(
        logs, f"Loading models: preset={effective_preset}, device={device_str}"
    )
    if use_preset:
        loaded = presets_mod.load_preset(raw_preset, app_root=app_root)
        preset_kwargs = preset_loading_mod.preset_generate_kwargs(loaded)
        if onset_override:
            onset_model = beat_tracking_mod.load_onset_model_auto(
                pretrained_mod.resolve_onset_model_path(onset_override),
                device=device,
            )
        else:
            onset_model = preset_loading_mod.load_preset_stage1_model(
                loaded,
                device=device,
                beat_tracking_mod=beat_tracking_mod,
                base_dir=app_root,
            )
        _check_cancel()
        if arrow_override:
            arrow_model = generator_mod.load_arrow_model_auto(
                pretrained_mod.resolve_arrow_model_path(arrow_override),
                device=device,
            )
        else:
            arrow_model = preset_loading_mod.load_preset_stage2_model(
                loaded,
                device=device,
                generator_mod=generator_mod,
                base_dir=app_root,
            )
    else:
        onset_path = pretrained_mod.resolve_onset_model_path(onset_override or None)
        _check_cancel()
        arrow_path = pretrained_mod.resolve_arrow_model_path(arrow_override or None)
        _check_cancel()
        onset_model = beat_tracking_mod.load_onset_model_auto(onset_path, device=device)
        _check_cancel()
        arrow_model = generator_mod.load_arrow_model_auto(arrow_path, device=device)

    _check_cancel()
    session_cache.put(
        effective_cache_key, device_str, onset_model, arrow_model, preset_kwargs
    )
    desktop_logs.log_event(
        logs,
        f"Models loaded: preset={effective_preset}, device={device_str} "
        f"({time.monotonic() - load_t0:.1f}s)",
    )
    return (onset_model, arrow_model, preset_kwargs, effective_preset)


__all__ = [
    "DL_UI_THROTTLE_SEC",
    "JobCancelledError",
    "LAZY_MODULES",
    "LOCK_WAIT_POLL_SEC",
    "STAGE_DEFS",
    "collect_torch_modules",
    "dedup_stage_log_line",
    "discover_audio_files",
    "make_initial_stages",
    "require_module",
    "resolve_difficulty_presets",
    "resolve_warm_models",
    "set_stage_state",
]
