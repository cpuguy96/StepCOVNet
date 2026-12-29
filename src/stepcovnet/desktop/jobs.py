"""Background single-song job runner and sequential batch QueueManager."""

from __future__ import annotations

import collections.abc
import contextlib
import datetime
import importlib
import pathlib
import queue
import threading
import time
import typing
import uuid
from typing import TYPE_CHECKING

from stepcovnet.core import audio_metadata, download_cancel, pretrained, sm_media_utils
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import online_jobs as desktop_online_jobs
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_loading, presets

if TYPE_CHECKING:
    import torch

    from stepcovnet.stage1 import inference as stage1_inference

_LAZY_MODULES: dict[str, str] = {
    "generator": "stepcovnet.generator",
    "runtime": "stepcovnet.runtime",
    "sm_format": "stepcovnet.generator.sm_format",
    "stage1_inference": "stepcovnet.stage1.inference",
    "torch": "torch",
}


def _require_module(alias: str) -> typing.Any:
    """Return a lazily imported ML/generation module."""
    existing = globals().get(alias)
    if existing is not None:
        return existing
    mod = importlib.import_module(_LAZY_MODULES[alias])
    globals()[alias] = mod
    return mod


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve heavy ML modules on attribute access."""
    if name in _LAZY_MODULES:
        return _require_module(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_LOCK_WAIT_POLL_SEC: float = 0.15
_DL_UI_THROTTLE_SEC: float = 0.12

STAGE_DEFS: tuple[tuple[str, str], ...] = (
    ("audio", "Audio"),
    ("beats", "Beats"),
    ("stage1", "Timing"),
    ("stage2", "Footwork"),
    ("export", "Export"),
)


class JobCancelledError(RuntimeError):
    """Raised internally when a job's cooperative cancel event is set."""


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
        p = pathlib.Path(str(raw).strip())
        if p.is_file() and p.suffix.lower() in exts:
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in exts:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(resolved)
    return found


def _make_initial_stages() -> list[dict[str, typing.Any]]:
    """Build initial pending stage list for a job snapshot."""
    return [
        {"id": sid, "label": label, "status": "pending", "progress": 0.0}
        for sid, label in STAGE_DEFS
    ]


def _set_stage_state(
    stages: list[dict[str, typing.Any]],
    active_id: str,
    *,
    stage_status: str = "active",
    stage_progress: float = 0.0,
) -> list[dict[str, typing.Any]]:
    """Return a copy of ``stages`` updated so preceding stages are ``done``."""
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


def _collect_torch_modules(
    obj: typing.Any,
    *,
    seen: set[int] | None = None,
    depth: int = 0,
) -> list[torch.nn.Module]:
    """Collect unique ``torch.nn.Module`` instances from model wrappers."""
    if obj is None or depth > 3:
        return []
    torch_mod = _require_module("torch")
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
            found.extend(_collect_torch_modules(item, seen=visited, depth=depth + 1))
        return found
    for attr in ("model", "models", "members", "meta_stacker"):
        child = getattr(obj, attr, None)
        if child is not None:
            found.extend(_collect_torch_modules(child, seen=visited, depth=depth + 1))
    return found


def _resolve_difficulty_presets(
    raw_difficulties: typing.Any,
) -> tuple[stage1_inference.DifficultyPreset, ...]:
    """Filter ``DEFAULT_DIFFICULTY_PACK`` to the user-selected difficulty names."""
    s1_inf = _require_module("stage1_inference")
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
    runtime_mod = _require_module("runtime")
    if beat_tracking_mod is None:
        beat_tracking_mod = _require_module("stage1_inference")
    if generator_mod is None:
        generator_mod = _require_module("generator")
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


def execute_single_generation(
    *,
    audio_path: str,
    output_dir: str,
    settings: dict[str, typing.Any],
    session_cache: desktop_models.ModelSessionCache,
    cancel_event: threading.Event,
    on_stage: collections.abc.Callable[[str, float, str, float | None], None],
    register_media: collections.abc.Callable[[str | pathlib.Path], str],
    title: str | None = None,
    artist: str | None = None,
    subtitle: str | None = None,
    pack_name: str | None = None,
    preview_dir: pathlib.Path | None = None,
    evict_aux_models: bool = True,
    app_root: pathlib.Path | None = None,
    pretrained_mod: typing.Any = pretrained,
    beat_tracking_mod: typing.Any = None,
    generator_mod: typing.Any = None,
    logs: desktop_logs.DesktopLogBuffer | None = None,
) -> dict[str, typing.Any]:
    """Run one end-to-end generation task and return a ``ChartPayload`` dict.

    Args:
        audio_path: Input audio file path.
        output_dir: Optional destination directory. When blank and
            ``preview_dir`` is provided, generates into temporary preview
            staging with ``saved=False``.
        settings: Generation options dictionary.
        session_cache: Warm model cache shared across jobs and queue items.
        cancel_event: Cooperative cancellation signal.
        on_stage: Callback receiving ``(stage_id, progress, message, bpm)``.
        register_media: Callback returning served ``/api/media/<id>`` URL.
        title: Optional title override.
        artist: Optional artist override.
        subtitle: Optional subtitle override.
        pack_name: Optional subfolder inside ``output_dir`` for batch packs.
        preview_dir: Optional staging directory for unsaved Studio previews.
        evict_aux_models: When ``True`` (default, single-song runs), evict
            auxiliary SSL and HDemucs feature models after inference so idle
            memory stays low. Pass ``False`` between items of an active batch
            queue to keep feature extractors warm until the batch finishes.
        app_root: Optional app root override.
        pretrained_mod: Injectable ``pretrained`` module.
        beat_tracking_mod: Injectable Stage-1 inference module.
        generator_mod: Injectable generator module.

    Returns:
        Completed ``ChartPayload`` dictionary.

    Raises:
        ValueError: If ``audio_path`` is missing, or ``output_dir`` is blank
            without ``preview_dir``.
        FileNotFoundError: If ``audio_path`` does not exist.
        JobCancelledError: If ``cancel_event`` is triggered.
    """

    def _check_cancel() -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Cancelled by user.")

    _check_cancel()
    clean_out = str(output_dir or "").strip()
    is_saved = bool(clean_out)
    if not is_saved and preview_dir is None:
        raise ValueError("Please choose an output folder.")
    src_audio = pathlib.Path(str(audio_path or "").strip())
    if not str(audio_path or "").strip():
        raise ValueError("Please select an audio file.")
    if not src_audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {src_audio}")

    on_stage("audio", 0.08, "Reading audio", None)
    meta = audio_metadata.read_audio_metadata(src_audio)
    resolved_title = (title or meta.title or src_audio.stem).strip() or src_audio.stem
    resolved_artist = (artist if artist is not None else meta.artist).strip()
    resolved_subtitle = (subtitle if subtitle is not None else meta.subtitle).strip()

    _check_cancel()
    on_stage("beats", 0.22, "Loading models", None)

    state_lock = threading.Lock()
    dl_throttle = {"ts": 0.0, "label": "", "pct": -1}
    max_progress = [0.22]
    current_stage = ["beats"]

    def _emit_download_stage(
        label: str,
        done: int,
        total: int | None,
        *,
        progress_val: float,
    ) -> None:
        _check_cancel()
        emit_args: tuple[str, float, str] | None = None
        with state_lock:
            pct = (
                int(round(100.0 * min(done, total) / total))
                if total is not None and total > 0
                else -1
            )
            now = time.monotonic()
            finished = total is not None and total > 0 and done >= total
            if (
                label != dl_throttle["label"]
                or finished
                or (
                    pct >= 0
                    and pct != dl_throttle["pct"]
                    and now - float(dl_throttle["ts"]) >= _DL_UI_THROTTLE_SEC
                )
                or now - float(dl_throttle["ts"]) >= _DL_UI_THROTTLE_SEC * 2.0
            ):
                dl_throttle["ts"] = now
                dl_throttle["label"] = label
                dl_throttle["pct"] = pct
                pct_str = f" ({pct}%)" if pct >= 0 else ""
                clamped = max(max_progress[0], progress_val)
                max_progress[0] = clamped
                emit_args = (
                    current_stage[0],
                    clamped,
                    f"Downloading {label}{pct_str}",
                )
        if emit_args is not None:
            on_stage(emit_args[0], emit_args[1], emit_args[2], None)

    def _on_weight_dl(rel_path: str, done: int, total: int | None) -> None:
        short_name = pathlib.PurePosixPath(rel_path).name
        _emit_download_stage(short_name, done, total, progress_val=0.22)

    def _on_aux_dl(label: str, done: int, total: int | None) -> None:
        _emit_download_stage(label, done, total, progress_val=0.24)

    with download_cancel.cancellable_third_party_downloads(
        cancel_event,
        on_progress=_on_aux_dl,
    ):
        try:
            onset_model, arrow_model, preset_kwargs, preset_label = resolve_warm_models(
                session_cache,
                settings,
                app_root=app_root,
                cancel_event=cancel_event,
                on_download_progress=_on_weight_dl,
                pretrained_mod=pretrained_mod,
                beat_tracking_mod=beat_tracking_mod,
                generator_mod=generator_mod,
                logs=logs,
            )
        except download_cancel.DownloadCancelledError as exc:
            raise JobCancelledError("Cancelled by user.") from exc
        except Exception:
            _check_cancel()
            raise

        _check_cancel()
        with state_lock:
            max_progress[0] = max(max_progress[0], 0.25)
        on_stage("beats", 0.25, "Tracking beats & audio features", None)
        raw_bpm = settings.get("bpm")
        bpm_override: int | None = None
        if raw_bpm not in (None, ""):
            bpm_override = int(raw_bpm)

        selected_presets = _resolve_difficulty_presets(settings.get("difficulties"))
        s1_inf = _require_module("stage1_inference")
        if generator_mod is None:
            generator_mod = _require_module("generator")
        is_full_pack = len(selected_presets) == len(s1_inf.DEFAULT_DIFFICULTY_PACK)
        gen_kwargs = dict(preset_kwargs)
        gen_kwargs.update(
            {
                "audio_path": str(src_audio),
                "song_title": resolved_title,
                "bpm": bpm_override,
                "onset_model": onset_model,
                "arrow_model": arrow_model,
                "all_difficulties": True,
            }
        )
        if not is_full_pack:
            gen_kwargs["difficulties"] = selected_presets

        stage1_entered = [False]
        stage2_entered = [False]
        hook_handles: list[typing.Any] = []

        def _stage1_pre_hook(
            _mod: torch.nn.Module, _args: tuple[typing.Any, ...]
        ) -> None:
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            should_emit = False
            with state_lock:
                if not stage1_entered[0]:
                    stage1_entered[0] = True
                    current_stage[0] = "stage1"
                    max_progress[0] = max(max_progress[0], 0.50)
                    should_emit = True
            if should_emit:
                on_stage("stage1", 0.50, "Predicting step timing", None)

        def _stage2_pre_hook(
            _mod: torch.nn.Module, _args: tuple[typing.Any, ...]
        ) -> None:
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            should_emit = False
            with state_lock:
                if not stage2_entered[0]:
                    stage2_entered[0] = True
                    current_stage[0] = "stage2"
                    max_progress[0] = max(max_progress[0], 0.72)
                    should_emit = True
            if should_emit:
                on_stage("stage2", 0.72, "Placing footwork", None)

        for mod in _collect_torch_modules(onset_model):
            hook_handles.append(mod.register_forward_pre_hook(_stage1_pre_hook))
        for mod in _collect_torch_modules(arrow_model):
            hook_handles.append(mod.register_forward_pre_hook(_stage2_pre_hook))

        try:
            output_data = generator_mod.generate_output_data(**gen_kwargs)
        except download_cancel.DownloadCancelledError as exc:
            raise JobCancelledError("Cancelled by user.") from exc
        except Exception:
            _check_cancel()
            raise
        finally:
            for handle in hook_handles:
                with contextlib.suppress(Exception):
                    handle.remove()
            desktop_models.release_aux_feature_models(evict=evict_aux_models)

    _check_cancel()
    if not stage1_entered[0]:
        on_stage("stage1", 0.50, "Predicting step timing", None)
    if not stage2_entered[0]:
        on_stage("stage2", 0.80, "Finalizing footwork", None)

    beat_grid = getattr(output_data, "beat_grid", None)
    detected_bpm = float(beat_grid.bpm if beat_grid is not None else output_data.bpm)
    tracker_name = getattr(beat_grid, "tracker", None)
    n_beats = getattr(beat_grid, "n_beats", None)
    if tracker_name is not None and n_beats is not None:
        desktop_logs.log_event(
            logs,
            f"Beat grid: {detected_bpm:.2f} BPM ({n_beats} beats, tracker={tracker_name})",
        )
    else:
        desktop_logs.log_event(logs, f"Beat grid: {detected_bpm:.2f} BPM")
    on_stage("export", 0.88, "Exporting chart", round(detected_bpm, 2))

    if is_saved:
        base_dir = pathlib.Path(clean_out)
        if pack_name and pack_name.strip():
            base_dir = base_dir / sm_media_utils.sanitize_song_folder_name(
                pack_name.strip()
            )
    else:
        assert preview_dir is not None
        base_dir = pathlib.Path(preview_dir) / f"preview_{uuid.uuid4().hex[:8]}"
    base_dir.mkdir(parents=True, exist_ok=True)

    # Always stage a playable folder in preview mode so Previewer & Save work cleanly.
    export_folder = (
        True if not is_saved else bool(settings.get("export_song_folder", True))
    )
    cover_url = ""
    banner_url = ""
    bg_url = ""
    served_audio_path = str(src_audio.resolve())

    if export_folder:
        exported = generator_mod.export_stepmania_song_folder(
            output_data,
            audio_path=str(src_audio),
            output_dir=base_dir,
        )
        song_dir_str = str(pathlib.Path(exported.song_dir).resolve())
        sm_path = pathlib.Path(exported.sm_path)
        sm_text = sm_path.read_text(encoding="utf-8")
        if (
            getattr(exported, "audio_path", None)
            and pathlib.Path(exported.audio_path).is_file()
        ):
            served_audio_path = str(pathlib.Path(exported.audio_path).resolve())
        if (
            getattr(exported, "jacket_path", None)
            and pathlib.Path(exported.jacket_path).is_file()
        ):
            cover_url = register_media(exported.jacket_path)
        if (
            getattr(exported, "banner_path", None)
            and pathlib.Path(exported.banner_path).is_file()
        ):
            banner_url = register_media(exported.banner_path)
        if (
            getattr(exported, "background_path", None)
            and pathlib.Path(exported.background_path).is_file()
        ):
            bg_url = register_media(exported.background_path)
        missing_art_keys = [
            key
            for key, val in (
                ("cover_url", cover_url),
                ("banner_url", banner_url),
                ("bg_url", bg_url),
            )
            if not val
        ]
        if missing_art_keys:
            folder_art = desktop_sm.resolve_song_dir_art_urls(
                song_dir_str, sm_text, register_media, keys=missing_art_keys
            )
            cover_url = cover_url or folder_art.get("cover_url", "")
            banner_url = banner_url or folder_art.get("banner_url", "")
            bg_url = bg_url or folder_art.get("bg_url", "")
        art_parts = [
            name
            for name, url in (
                ("banner", banner_url),
                ("bg", bg_url),
                ("jacket", cover_url),
            )
            if url
        ]
        desktop_logs.log_event(
            logs,
            f"Exported song folder: {song_dir_str} "
            f"(art: {', '.join(art_parts) if art_parts else 'none'})",
        )
    else:
        song_dir_str = ""
        safe_stem = sm_media_utils.sanitize_song_folder_name(resolved_title)
        sm_path = base_dir / f"{safe_stem}.sm"
        sm_text = output_data.generate_sm_output(music_filename=src_audio.name)
        desktop_sm.atomic_write_text(sm_path, sm_text)
        desktop_logs.log_event(logs, f"Exported chart file: {sm_path}")

    raw_offset = desktop_sm.read_sm_tag(sm_text, "OFFSET")
    offset_sec = (
        desktop_sm.read_sm_float_tag(sm_text, "OFFSET", 0.0)
        if raw_offset
        else float(getattr(output_data, "offset", 0.0))
    )
    sample_start_sec = desktop_sm.read_sm_float_tag(sm_text, "SAMPLESTART", 0.0)
    sample_length_sec = desktop_sm.read_sm_float_tag(sm_text, "SAMPLELENGTH", 15.0)
    resolved_genre = desktop_sm.read_sm_tag(sm_text, "GENRE")
    resolved_credit = desktop_sm.read_sm_tag(sm_text, "CREDIT") or "StepCOVNet"

    difficulties = desktop_sm.summarize_sm_difficulties(sm_text)
    chart_id = uuid.uuid4().hex[:12]
    audio_url = register_media(served_audio_path)
    return {
        "id": chart_id,
        "title": resolved_title,
        "artist": resolved_artist,
        "subtitle": resolved_subtitle,
        "genre": resolved_genre,
        "credit": resolved_credit,
        "bpm": round(detected_bpm, 2),
        "offset_sec": round(offset_sec, 6),
        "sample_start_sec": round(sample_start_sec, 3),
        "sample_length_sec": round(sample_length_sec, 3),
        "sm_path": str(sm_path.resolve()),
        "output_dir": str(base_dir.resolve()) if is_saved else "",
        "song_dir": song_dir_str,
        "audio_path": served_audio_path,
        "audio_url": audio_url,
        "cover_url": cover_url,
        "banner_url": banner_url,
        "bg_url": bg_url,
        "sm_text": sm_text,
        "preset": preset_label,
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "difficulties": difficulties,
        "playability_errors": sum(
            int(d.get("validity_errors", 0)) for d in difficulties
        ),
        "saved": is_saved,
    }


def _dedup_stage_log_line(
    prefix: str,
    stage_id: str,
    message: str,
    bpm: float | None,
    state: list[typing.Any],
) -> str | None:
    """Format a deduplicated stage log line, collapsing per-percent download ticks."""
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


class JobManager:
    """Single-song generation job manager with SSE event streaming."""

    def __init__(
        self,
        session_cache: desktop_models.ModelSessionCache,
        register_media: collections.abc.Callable[[str | pathlib.Path], str],
        on_chart_created: collections.abc.Callable[[dict[str, typing.Any]], None],
        *,
        app_root: pathlib.Path | None = None,
        preview_dir: pathlib.Path | None = None,
        generator_mod: typing.Any = None,
        beat_tracking_mod: typing.Any = None,
        pretrained_mod: typing.Any = pretrained,
        is_other_busy: collections.abc.Callable[[], bool] | None = None,
        exec_lock: threading.Lock | None = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._session_cache = session_cache
        self._register_media = register_media
        self._on_chart_created = on_chart_created
        self._app_root = app_root
        self._preview_dir = preview_dir
        self._generator_mod = generator_mod
        self._beat_tracking_mod = beat_tracking_mod
        self._pretrained_mod = pretrained_mod
        self._is_other_busy = is_other_busy
        self._logs = logs
        self._lock = threading.Lock()
        self._exec_lock = exec_lock if exec_lock is not None else threading.Lock()
        self._jobs: dict[str, dict[str, typing.Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._subscribers: dict[
            str, list[queue.Queue[tuple[str, dict[str, typing.Any]] | None]]
        ] = {}
        self._active_job_id: str | None = None

    def is_running(self) -> bool:
        """Return ``True`` while a single-song generation job is active."""
        with self._lock:
            if self._active_job_id is None:
                return False
            snap = self._jobs.get(self._active_job_id)
            return snap is not None and snap.get("status") == "running"

    def get_active_job(self) -> dict[str, typing.Any] | None:
        """Return currently running job snapshot or ``None``."""
        with self._lock:
            if self._active_job_id is None:
                return None
            snap = self._jobs.get(self._active_job_id)
            return dict(snap) if snap is not None else None

    def get_job(self, job_id: str) -> dict[str, typing.Any] | None:
        """Return latest snapshot for ``job_id`` or ``None``."""
        with self._lock:
            snap = self._jobs.get(job_id)
            return dict(snap) if snap is not None else None

    def start_job(
        self,
        *,
        audio_path: str,
        output_dir: str = "",
        settings: dict[str, typing.Any],
        title: str | None = None,
        artist: str | None = None,
        subtitle: str | None = None,
        pack_name: str | None = None,
        turnstile_token: str = "",
    ) -> dict[str, typing.Any]:
        """Validate and launch a background single-song generation job.

        Args:
            audio_path: Input audio file path.
            output_dir: Optional output directory path. When blank and
                ``preview_dir`` is configured, stages an unsaved preview chart.
            settings: Merged settings dictionary.
            title: Optional song title override.
            artist: Optional artist override.
            subtitle: Optional subtitle override.
            pack_name: Optional pack folder inside ``output_dir``.
            turnstile_token: Optional Cloudflare Turnstile token required when
                ``settings["run_mode"] == "online"``.

        Returns:
            Initial job snapshot dictionary.

        Raises:
            ValueError: If ``audio_path`` is empty, ``output_dir`` is blank
                with no ``preview_dir``, or mode prerequisites are unmet.
        """
        if not str(output_dir or "").strip() and self._preview_dir is None:
            raise ValueError("Please choose an output folder.")
        if not str(audio_path or "").strip():
            raise ValueError("Please select an audio file.")
        if self._is_other_busy is not None and self._is_other_busy():
            raise ValueError("Batch queue is currently running.")
        run_mode = str(settings.get("run_mode") or "").strip().lower()
        if run_mode == "online":
            if not str(turnstile_token or "").strip():
                raise ValueError(
                    "Online verification is required before uploading. Please retry."
                )
        elif (
            self._generator_mod is None
            and not desktop_accel.is_offline_engine_installed()
        ):
            raise ValueError(
                "Offline AI engine is not installed yet. Install it in Models or "
                "switch to Online mode."
            )
        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        snapshot: dict[str, typing.Any] = {
            "job_id": job_id,
            "status": "running",
            "stage": "audio",
            "stages": _set_stage_state(_make_initial_stages(), "audio"),
            "progress": 0.0,
            "elapsed_sec": 0.0,
            "bpm": None,
            "message": "Starting",
            "error": None,
            "chart": None,
        }
        with self._lock:
            if self._active_job_id is not None:
                raise ValueError("Generation already in progress.")
            self._jobs[job_id] = snapshot
            self._cancel_events[job_id] = cancel_event
            self._subscribers[job_id] = []
            self._active_job_id = job_id

        worker = threading.Thread(
            target=self._run_job,
            kwargs={
                "job_id": job_id,
                "audio_path": audio_path,
                "output_dir": output_dir,
                "settings": dict(settings),
                "title": title,
                "artist": artist,
                "subtitle": subtitle,
                "pack_name": pack_name,
                "turnstile_token": str(turnstile_token or "").strip(),
                "cancel_event": cancel_event,
            },
            daemon=True,
        )
        mode_label = run_mode or "offline"
        preset_val = str(settings.get("preset") or "fast")
        diffs = settings.get("difficulties")
        diffs_label = (
            ",".join(str(d) for d in diffs)
            if isinstance(diffs, (list, tuple)) and diffs
            else "all"
        )
        bpm_val = settings.get("bpm")
        bpm_label = str(bpm_val) if bpm_val not in (None, "") else "auto"
        out_label = str(output_dir or "").strip() or "preview"
        desktop_logs.log_event(
            self._logs,
            f"Started generation [{job_id}]: {pathlib.Path(audio_path).name} "
            f"(mode={mode_label}, preset={preset_val}, diffs={diffs_label}, "
            f"bpm={bpm_label}, output={out_label})",
        )
        worker.start()
        return dict(snapshot)

    def cancel_job(self, job_id: str) -> dict[str, typing.Any] | None:
        """Signal cooperative cancellation and immediately notify subscribers."""
        with self._lock:
            snap = self._jobs.get(job_id)
            if snap is None:
                return None
            was_running = snap.get("status") == "running"
            self._cancel_events[job_id].set()
        if was_running:
            self._emit(
                job_id,
                "cancelled",
                finish=True,
                status="cancelled",
                message="Cancelled",
            )
        return self.get_job(job_id)

    def subscribe(
        self, job_id: str
    ) -> queue.Queue[tuple[str, dict[str, typing.Any]] | None] | None:
        """Subscribe to SSE events for ``job_id``."""
        q: queue.Queue[tuple[str, dict[str, typing.Any]] | None] = queue.Queue()
        with self._lock:
            snap = self._jobs.get(job_id)
            if snap is None:
                return None
            ev_name = "stage" if snap["status"] == "running" else str(snap["status"])
            q.put((ev_name, dict(snap)))
            if snap["status"] != "running":
                q.put(None)
            else:
                self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(
        self,
        job_id: str,
        q: queue.Queue[tuple[str, dict[str, typing.Any]] | None],
    ) -> None:
        """Remove subscriber queue from ``job_id``."""
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs and q in subs:
                subs.remove(q)

    def _emit(
        self,
        job_id: str,
        event_name: str,
        *,
        finish: bool = False,
        **updates: typing.Any,
    ) -> None:
        """Apply updates to job snapshot and notify all subscribers."""
        with self._lock:
            snap = self._jobs[job_id]
            if snap.get("status") != "running":
                return
            snap.update(updates)
            payload = dict(snap)
            subs = list(self._subscribers.get(job_id, []))
            if finish:
                self._subscribers[job_id] = []
                self._active_job_id = None
        for q in subs:
            q.put((event_name, payload))
            if finish:
                q.put(None)

    def _run_job(
        self,
        *,
        job_id: str,
        audio_path: str,
        output_dir: str,
        settings: dict[str, typing.Any],
        title: str | None,
        artist: str | None,
        subtitle: str | None,
        pack_name: str | None,
        turnstile_token: str = "",
        cancel_event: threading.Event,
    ) -> None:
        """Run generation work with periodic elapsed timer heartbeats."""
        start_ts = time.monotonic()
        done_flag = threading.Event()
        stage_log_state: list[typing.Any] = [None, ""]

        def _heartbeat() -> None:
            while not done_flag.wait(0.5):
                self._emit(
                    job_id,
                    "heartbeat",
                    elapsed_sec=round(time.monotonic() - start_ts, 2),
                )

        hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        hb_thread.start()

        def _on_stage(
            stage_id: str, progress: float, message: str, bpm: float | None
        ) -> None:
            with self._lock:
                cur_stages = list(self._jobs[job_id]["stages"])
                cur_bpm = self._jobs[job_id]["bpm"]
                log_line = _dedup_stage_log_line(
                    job_id, stage_id, message, bpm, stage_log_state
                )
            if log_line is not None:
                desktop_logs.log_event(self._logs, log_line)
            updates: dict[str, typing.Any] = {
                "stage": stage_id,
                "stages": _set_stage_state(cur_stages, stage_id, stage_progress=0.5),
                "progress": round(progress, 3),
                "elapsed_sec": round(time.monotonic() - start_ts, 2),
                "message": message,
            }
            if bpm is not None:
                updates["bpm"] = bpm
            elif cur_bpm is not None:
                updates["bpm"] = cur_bpm
            self._emit(job_id, "stage", **updates)

        try:
            acquired = self._exec_lock.acquire(blocking=False)
            if not acquired:
                self._emit(
                    job_id,
                    "stage",
                    stage="audio",
                    progress=0.02,
                    elapsed_sec=round(time.monotonic() - start_ts, 2),
                    message="Waiting for previous run to stop…",
                )
                while not acquired:
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled by user.")
                    acquired = self._exec_lock.acquire(timeout=_LOCK_WAIT_POLL_SEC)
            try:
                if str(settings.get("run_mode") or "").strip().lower() == "online":
                    chart = desktop_online_jobs.execute_online_generation(
                        audio_path=audio_path,
                        output_dir=output_dir,
                        settings=settings,
                        cancel_event=cancel_event,
                        on_stage=_on_stage,
                        register_media=self._register_media,
                        turnstile_token=turnstile_token,
                        title=title,
                        artist=artist,
                        subtitle=subtitle,
                        pack_name=pack_name,
                        preview_dir=self._preview_dir,
                        logs=self._logs,
                    )
                else:
                    chart = execute_single_generation(
                        audio_path=audio_path,
                        output_dir=output_dir,
                        settings=settings,
                        session_cache=self._session_cache,
                        cancel_event=cancel_event,
                        on_stage=_on_stage,
                        register_media=self._register_media,
                        title=title,
                        artist=artist,
                        subtitle=subtitle,
                        pack_name=pack_name,
                        preview_dir=self._preview_dir,
                        app_root=self._app_root,
                        pretrained_mod=self._pretrained_mod,
                        beat_tracking_mod=self._beat_tracking_mod,
                        generator_mod=self._generator_mod,
                        logs=self._logs,
                    )
            finally:
                self._exec_lock.release()
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            self._on_chart_created(chart)
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            final_stages = _set_stage_state(
                _make_initial_stages(), "export", stage_status="done"
            )
            elapsed_done = round(time.monotonic() - start_ts, 2)
            n_charts = len(chart.get("difficulties") or ())
            play_errs = int(chart.get("playability_errors") or 0)
            desktop_logs.log_event(
                self._logs,
                f"Generation complete [{job_id}] in {elapsed_done:.1f}s: "
                f"{chart.get('title', '')} ({chart.get('bpm', '')} BPM, {n_charts} chart(s), "
                f"{play_errs} playability issue(s)) -> {chart.get('sm_path', '')}",
            )
            self._emit(
                job_id,
                "done",
                finish=True,
                status="done",
                stage="export",
                stages=final_stages,
                progress=1.0,
                elapsed_sec=elapsed_done,
                bpm=chart["bpm"],
                message="Chart ready",
                chart=chart,
            )
        except (JobCancelledError, desktop_online_jobs.OnlineJobCancelledError):
            elapsed_cancel = round(time.monotonic() - start_ts, 2)
            desktop_logs.log_event(
                self._logs,
                f"Generation cancelled [{job_id}] after {elapsed_cancel:.1f}s",
                level="warning",
            )
            self._emit(
                job_id,
                "cancelled",
                finish=True,
                status="cancelled",
                elapsed_sec=elapsed_cancel,
                message="Cancelled",
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_err = round(time.monotonic() - start_ts, 2)
            if cancel_event.is_set():
                desktop_logs.log_event(
                    self._logs,
                    f"Generation cancelled [{job_id}] after {elapsed_err:.1f}s",
                    level="warning",
                )
                self._emit(
                    job_id,
                    "cancelled",
                    finish=True,
                    status="cancelled",
                    elapsed_sec=elapsed_err,
                    message="Cancelled",
                )
                return
            with self._lock:
                cur_stage = str(self._jobs[job_id]["stage"])
                cur_stages = list(self._jobs[job_id]["stages"])
            desktop_logs.log_exception(
                self._logs,
                f"Generation failed [{job_id}] at stage '{cur_stage}' after {elapsed_err:.1f}s",
                exc,
            )
            self._emit(
                job_id,
                "error",
                finish=True,
                status="error",
                stages=_set_stage_state(
                    cur_stages, cur_stage, stage_status="error", stage_progress=0.0
                ),
                elapsed_sec=elapsed_err,
                error=str(exc),
                message="Generation failed",
            )
        finally:
            done_flag.set()


class QueueManager:
    """Sequential batch queue reusing warm models and streaming SSE snapshots."""

    def __init__(
        self,
        session_cache: desktop_models.ModelSessionCache,
        register_media: collections.abc.Callable[[str | pathlib.Path], str],
        on_chart_created: collections.abc.Callable[[dict[str, typing.Any]], None],
        *,
        app_root: pathlib.Path | None = None,
        preview_dir: pathlib.Path | None = None,
        generator_mod: typing.Any = None,
        beat_tracking_mod: typing.Any = None,
        pretrained_mod: typing.Any = pretrained,
        is_other_busy: collections.abc.Callable[[], bool] | None = None,
        exec_lock: threading.Lock | None = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._session_cache = session_cache
        self._register_media = register_media
        self._on_chart_created = on_chart_created
        self._app_root = app_root
        self._preview_dir = preview_dir
        self._generator_mod = generator_mod
        self._beat_tracking_mod = beat_tracking_mod
        self._pretrained_mod = pretrained_mod
        self._is_other_busy = is_other_busy
        self._logs = logs
        self._lock = threading.Lock()
        self._exec_lock = exec_lock if exec_lock is not None else threading.Lock()
        self._status = "idle"
        self._pack_name = ""
        self._output_dir = ""
        self._items: list[dict[str, typing.Any]] = []
        self._item_attempts: dict[str, str] = {}
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._settings: dict[str, typing.Any] = {}
        self._worker: threading.Thread | None = None
        self._subscribers: list[queue.Queue[dict[str, typing.Any]]] = []

    def is_running(self) -> bool:
        """Return ``True`` while a non-cancelled batch queue worker is active."""
        with self._lock:
            return (
                self._worker is not None
                and self._worker.is_alive()
                and self._status != "cancelled"
                and not self._cancel_event.is_set()
            )

    def snapshot(self) -> dict[str, typing.Any]:
        """Return current queue snapshot dictionary."""
        with self._lock:
            return {
                "status": self._status,
                "pack_name": self._pack_name,
                "output_dir": self._output_dir,
                "items": [dict(item) for item in self._items],
            }

    def subscribe(self) -> queue.Queue[dict[str, typing.Any]]:
        """Register an SSE subscriber queue seeded with the current snapshot."""
        q: queue.Queue[dict[str, typing.Any]] = queue.Queue()
        snap = self.snapshot()
        q.put(snap)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, typing.Any]]) -> None:
        """Unregister an SSE subscriber queue."""
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self) -> None:
        """Send current snapshot to all subscribers."""
        snap = self.snapshot()
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            q.put(snap)

    def add_paths(
        self,
        paths: collections.abc.Sequence[str],
        *,
        pack_name: str | None = None,
        output_dir: str | None = None,
    ) -> dict[str, typing.Any]:
        """Add audio files or folders (recursively expanded) to the batch queue."""
        discovered = discover_audio_files(paths)
        with self._lock:
            if pack_name is not None:
                self._pack_name = pack_name.strip()
            if output_dir is not None:
                self._output_dir = output_dir.strip()
            for audio in discovered:
                meta = audio_metadata.read_audio_metadata(audio)
                self._items.append(
                    {
                        "id": uuid.uuid4().hex[:10],
                        "audio_path": str(audio),
                        "filename": audio.name,
                        "title": meta.title or audio.stem,
                        "status": "queued",
                        "progress": 0.0,
                        "stage": "",
                        "message": "Queued",
                        "error": None,
                        "chart_id": None,
                        "chart": None,
                    }
                )
        self._broadcast()
        return self.snapshot()

    def start(
        self,
        *,
        settings: dict[str, typing.Any],
        pack_name: str | None = None,
        output_dir: str | None = None,
    ) -> dict[str, typing.Any]:
        """Start or resume sequential batch execution.

        Raises:
            ValueError: If ``output_dir`` is empty.
        """
        if self._is_other_busy is not None and self._is_other_busy():
            raise ValueError("A Studio generation job is currently running.")
        if (
            self._generator_mod is None
            and not desktop_accel.is_offline_engine_installed()
        ):
            raise ValueError(
                "Batch Queue runs locally offline. Install the Offline AI engine in Models first."
            )
        if str(settings.get("run_mode") or "").strip().lower() == "online":
            raise ValueError(
                "Batch Queue requires Offline mode. Switch to Offline mode to run batch packs."
            )
        with self._lock:
            if pack_name is not None:
                self._pack_name = pack_name.strip()
            if output_dir is not None:
                self._output_dir = output_dir.strip()
            if not self._output_dir:
                raise ValueError("Please choose an output folder.")
            self._pause_event.clear()
            self._settings = dict(settings)
            new_worker: threading.Thread | None = None
            if (
                self._worker is not None
                and self._worker.is_alive()
                and not self._cancel_event.is_set()
            ):
                self._status = "running"
            else:
                run_cancel_event = threading.Event()
                self._cancel_event = run_cancel_event
                self._status = "running"
                new_worker = threading.Thread(
                    target=self._run_loop,
                    args=(run_cancel_event,),
                    daemon=True,
                )
                self._worker = new_worker
            queued_count = sum(1 for item in self._items if item["status"] == "queued")
            out_snapshot = self._output_dir
        desktop_logs.log_event(
            self._logs,
            f"Batch queue started: {queued_count} queued track(s), "
            f"preset={settings.get('preset', 'fast')}, output={out_snapshot}",
        )
        if new_worker is not None:
            new_worker.start()
        self._broadcast()
        return self.snapshot()

    def pause(self) -> dict[str, typing.Any]:
        """Pause processing after the active item completes."""
        with self._lock:
            self._pause_event.set()
            if self._status == "running":
                self._status = "paused"
        desktop_logs.log_event(self._logs, "Batch queue paused", level="warning")
        self._broadcast()
        return self.snapshot()

    def cancel(self) -> dict[str, typing.Any]:
        """Cancel the active item and stop the batch queue."""
        with self._lock:
            self._cancel_event.set()
            self._pause_event.clear()
            self._status = "cancelled"
            for item in self._items:
                if item["status"] == "running":
                    item["status"] = "cancelled"
                    item["message"] = "Cancelled"
                    self._item_attempts.pop(str(item["id"]), None)
        desktop_logs.log_event(self._logs, "Batch queue cancelled", level="warning")
        self._broadcast()
        return self.snapshot()

    def retry_item(self, item_id: str) -> dict[str, typing.Any]:
        """Reset an errored or cancelled item back to ``queued``."""
        with self._lock:
            for item in self._items:
                if item["id"] == item_id:
                    if item["status"] == "running":
                        break
                    item["status"] = "queued"
                    item["progress"] = 0.0
                    item["stage"] = ""
                    item["message"] = "Queued"
                    item["error"] = None
                    self._item_attempts.pop(item_id, None)
                    break
        self._broadcast()
        return self.snapshot()

    def remove_item(self, item_id: str) -> dict[str, typing.Any]:
        """Remove a non-running item from the queue."""
        with self._lock:
            self._items = [
                item
                for item in self._items
                if item["id"] != item_id or item["status"] == "running"
            ]
        self._broadcast()
        return self.snapshot()

    def clear(self) -> dict[str, typing.Any]:
        """Clear all non-running items from the queue."""
        with self._lock:
            self._items = [item for item in self._items if item["status"] == "running"]
            if not self._items:
                self._status = "idle"
        self._broadcast()
        return self.snapshot()

    def get_completed_chart(self, chart_id: str) -> dict[str, typing.Any] | None:
        """Return a copy of a completed batch item's chart matching ``chart_id``."""
        with self._lock:
            for item in self._items:
                chart = item.get("chart")
                if item.get("chart_id") == chart_id and isinstance(chart, dict):
                    return dict(chart)
        return None

    def update_completed_chart(self, chart: dict[str, typing.Any]) -> bool:
        """Sync an updated chart payload back into any matching batch item."""
        chart_id = str(chart.get("id", "")).strip()
        if not chart_id:
            return False
        updated = False
        with self._lock:
            for item in self._items:
                if item.get("chart_id") == chart_id and isinstance(
                    item.get("chart"), dict
                ):
                    item["chart"] = dict(chart)
                    updated = True
        if updated:
            self._broadcast()
        return updated

    def discard_completed_chart(self, chart_id: str) -> None:
        """Clear a deleted chart payload from matching batch items."""
        changed = False
        with self._lock:
            for item in self._items:
                if item.get("chart_id") == chart_id and item.get("chart") is not None:
                    item["chart"] = None
                    changed = True
        if changed:
            self._broadcast()

    def prune_missing_completed_charts(
        self,
        exists_fn: collections.abc.Callable[
            [collections.abc.Mapping[str, typing.Any]], bool
        ],
    ) -> list[str]:
        """Clear completed batch items whose files no longer exist on disk."""
        pruned_ids: list[str] = []
        with self._lock:
            for item in self._items:
                chart = item.get("chart")
                if isinstance(chart, dict) and not exists_fn(chart):
                    item["chart"] = None
                    pruned_ids.append(
                        str(item.get("chart_id") or chart.get("id") or "")
                    )
        if pruned_ids:
            self._broadcast()
        return [cid for cid in pruned_ids if cid]

    def _run_loop(self, run_cancel_event: threading.Event) -> None:
        """Process queued items sequentially on a background worker thread."""
        current_thread = threading.current_thread()
        while True:
            while True:
                next_item: dict[str, typing.Any] | None = None
                attempt_id = ""
                stop_status: str | None = None
                with self._lock:
                    if run_cancel_event.is_set():
                        stop_status = "cancelled"
                    elif self._pause_event.is_set():
                        stop_status = "paused"
                    else:
                        for item in self._items:
                            if item["status"] == "queued":
                                attempt_id = uuid.uuid4().hex[:8]
                                self._item_attempts[str(item["id"])] = attempt_id
                                item["status"] = "running"
                                item["stage"] = "audio"
                                item["progress"] = 0.05
                                item["message"] = "Starting"
                                item["error"] = None
                                next_item = item
                                pack_name = self._pack_name
                                output_dir = self._output_dir
                                run_settings = dict(self._settings)
                                break
                        if next_item is None:
                            stop_status = "idle"
                    if stop_status is not None and self._worker is current_thread:
                        self._status = stop_status
                if stop_status is not None:
                    self._broadcast()
                    break

                assert next_item is not None
                self._broadcast()
                item_ref = next_item
                item_id = str(item_ref["id"])
                desktop_logs.log_event(
                    self._logs,
                    f"Batch item [{item_id}] started: {item_ref['filename']}",
                )

                def _owns_item_locked(
                    _id: str = item_id,
                    _attempt: str = attempt_id,
                    _item: dict[str, typing.Any] = item_ref,
                ) -> bool:
                    return (
                        self._item_attempts.get(_id) == _attempt
                        and _item["status"] == "running"
                    )

                q_stage_log_state: list[typing.Any] = [None, ""]

                def _on_stage(
                    stage_id: str,
                    progress: float,
                    message: str,
                    bpm: float | None,
                    *,
                    _item: dict[str, typing.Any] = item_ref,
                    _owns: collections.abc.Callable[[], bool] = _owns_item_locked,
                    _id: str = item_id,
                    _state: list[typing.Any] = q_stage_log_state,
                ) -> None:
                    log_line: str | None = None
                    with self._lock:
                        if not _owns():
                            return
                        _item["stage"] = stage_id
                        _item["progress"] = round(progress, 3)
                        _item["message"] = message
                        log_line = _dedup_stage_log_line(
                            f"batch:{_id}", stage_id, message, bpm, _state
                        )
                    if log_line is not None:
                        desktop_logs.log_event(self._logs, log_line)
                    self._broadcast()

                try:
                    acquired = self._exec_lock.acquire(blocking=False)
                    if not acquired:
                        with self._lock:
                            if _owns_item_locked():
                                item_ref["message"] = (
                                    "Waiting for previous run to stop…"
                                )
                        self._broadcast()
                        while not acquired:
                            if run_cancel_event.is_set():
                                raise JobCancelledError("Cancelled by user.")
                            acquired = self._exec_lock.acquire(
                                timeout=_LOCK_WAIT_POLL_SEC
                            )
                    try:
                        chart = execute_single_generation(
                            audio_path=str(item_ref["audio_path"]),
                            output_dir=output_dir,
                            pack_name=pack_name or None,
                            evict_aux_models=False,
                            settings=run_settings,
                            session_cache=self._session_cache,
                            cancel_event=run_cancel_event,
                            on_stage=_on_stage,
                            register_media=self._register_media,
                            title=str(item_ref["title"]),
                            app_root=self._app_root,
                            pretrained_mod=self._pretrained_mod,
                            beat_tracking_mod=self._beat_tracking_mod,
                            generator_mod=self._generator_mod,
                            logs=self._logs,
                        )
                    finally:
                        self._exec_lock.release()
                    with self._lock:
                        if run_cancel_event.is_set() or not _owns_item_locked():
                            raise JobCancelledError("Cancelled by user.")
                    self._on_chart_created(chart)
                    with self._lock:
                        if run_cancel_event.is_set() or not _owns_item_locked():
                            raise JobCancelledError("Cancelled by user.")
                        self._item_attempts.pop(item_id, None)
                        item_ref["status"] = "done"
                        item_ref["stage"] = "export"
                        item_ref["progress"] = 1.0
                        item_ref["message"] = "Done"
                        item_ref["chart_id"] = chart["id"]
                        item_ref["chart"] = chart
                    desktop_logs.log_event(
                        self._logs,
                        f"Batch item [{item_id}] done: {chart.get('title', '')} "
                        f"({chart.get('bpm', '')} BPM) -> {chart.get('sm_path', '')}",
                    )
                except JobCancelledError:
                    desktop_logs.log_event(
                        self._logs,
                        f"Batch item [{item_id}] cancelled: {item_ref['filename']}",
                        level="warning",
                    )
                    with self._lock:
                        if _owns_item_locked():
                            self._item_attempts.pop(item_id, None)
                            item_ref["status"] = "cancelled"
                            item_ref["message"] = "Cancelled"
                except Exception as exc:  # noqa: BLE001
                    desktop_logs.log_exception(
                        self._logs,
                        f"Batch item [{item_id}] failed ({item_ref['filename']})",
                        exc,
                    )
                    with self._lock:
                        if _owns_item_locked():
                            self._item_attempts.pop(item_id, None)
                            item_ref["status"] = "error"
                            item_ref["error"] = str(exc)
                            item_ref["message"] = "Failed"
                self._broadcast()

            if self._exec_lock.acquire(blocking=False):
                try:
                    with self._lock:
                        is_current = self._worker is current_thread
                    if is_current:
                        desktop_models.release_aux_feature_models(evict=True)
                finally:
                    self._exec_lock.release()
            with self._lock:
                if (
                    self._worker is current_thread
                    and self._status == "running"
                    and not run_cancel_event.is_set()
                    and not self._pause_event.is_set()
                ):
                    continue
                if self._worker is current_thread:
                    self._worker = None
                return


__all__ = [
    "JobCancelledError",
    "JobManager",
    "QueueManager",
    "STAGE_DEFS",
    "discover_audio_files",
    "execute_single_generation",
    "resolve_warm_models",
]
