"""Background single-song job runner and sequential batch QueueManager."""

from __future__ import annotations

import collections.abc
import contextlib
import datetime
import pathlib
import queue
import threading
import time
import typing
import uuid

import torch

from stepcovnet import generator, runtime
from stepcovnet.core import audio_metadata, pretrained
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.generator import preset_loading, presets, sm_format
from stepcovnet.stage1 import inference as stage1_inference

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
    visited = seen if seen is not None else set()
    found: list[torch.nn.Module] = []
    if isinstance(obj, torch.nn.Module):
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
    pack = stage1_inference.DEFAULT_DIFFICULTY_PACK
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
    on_download_progress: collections.abc.Callable[[str, int, int | None], None]
    | None = None,
    pretrained_mod: typing.Any = pretrained,
    beat_tracking_mod: typing.Any = stage1_inference,
    generator_mod: typing.Any = generator,
    presets_mod: typing.Any = presets,
    preset_loading_mod: typing.Any = preset_loading,
    desktop_launch_mod: typing.Any = desktop_launch,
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
    """
    force_cpu = bool(settings.get("force_cpu", False))
    device = runtime.resolve_device("cpu" if force_cpu else "auto")
    device_str = str(device)
    onset_override = str(settings.get("onset_model_path") or "").strip()
    arrow_override = str(settings.get("arrow_model_path") or "").strip()
    raw_preset = str(settings.get("preset") or "").strip() or "fast"
    cache_key = f"{raw_preset}|{onset_override}|{arrow_override}"

    cached = session_cache.get(cache_key, device_str)
    if cached is not None:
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
            desktop_launch_mod.ensure_preset_weights(
                raw_preset,
                app_root=sync_root,
                base_url=mirror_url,
                progress_cb=on_download_progress,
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
            return (
                cached_fallback[0],
                cached_fallback[1],
                cached_fallback[2],
                effective_preset,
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
        arrow_path = pretrained_mod.resolve_arrow_model_path(arrow_override or None)
        onset_model = beat_tracking_mod.load_onset_model_auto(onset_path, device=device)
        arrow_model = generator_mod.load_arrow_model_auto(arrow_path, device=device)

    session_cache.put(
        effective_cache_key, device_str, onset_model, arrow_model, preset_kwargs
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
    beat_tracking_mod: typing.Any = stage1_inference,
    generator_mod: typing.Any = generator,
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
    clean_out = str(output_dir or "").strip()
    is_saved = bool(clean_out)
    if not is_saved and preview_dir is None:
        raise ValueError("Please choose an output folder.")
    src_audio = pathlib.Path(str(audio_path or "").strip())
    if not str(audio_path or "").strip():
        raise ValueError("Please select an audio file.")
    if not src_audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {src_audio}")

    def _check_cancel() -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Cancelled by user.")

    _check_cancel()
    on_stage("audio", 0.08, "Reading audio", None)
    meta = audio_metadata.read_audio_metadata(src_audio)
    resolved_title = (title or meta.title or src_audio.stem).strip() or src_audio.stem
    resolved_artist = (artist if artist is not None else meta.artist).strip()
    resolved_subtitle = (subtitle if subtitle is not None else meta.subtitle).strip()

    _check_cancel()
    on_stage("beats", 0.22, "Loading models", None)

    def _on_weight_dl(rel_path: str, done: int, total: int | None) -> None:
        _check_cancel()
        short_name = pathlib.PurePosixPath(rel_path).name
        pct_str = (
            f" ({int(round(100.0 * done / total))}%)"
            if total is not None and total > 0
            else ""
        )
        on_stage("beats", 0.22, f"Downloading {short_name}{pct_str}", None)

    onset_model, arrow_model, preset_kwargs, preset_label = resolve_warm_models(
        session_cache,
        settings,
        app_root=app_root,
        on_download_progress=_on_weight_dl,
        pretrained_mod=pretrained_mod,
        beat_tracking_mod=beat_tracking_mod,
        generator_mod=generator_mod,
    )

    _check_cancel()
    on_stage("beats", 0.25, "Tracking beats & audio features", None)
    raw_bpm = settings.get("bpm")
    bpm_override: int | None = None
    if raw_bpm not in (None, ""):
        bpm_override = int(raw_bpm)

    selected_presets = _resolve_difficulty_presets(settings.get("difficulties"))
    is_full_pack = len(selected_presets) == len(
        stage1_inference.DEFAULT_DIFFICULTY_PACK
    )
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

    def _stage1_pre_hook(_mod: torch.nn.Module, _args: tuple[typing.Any, ...]) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Cancelled by user.")
        if not stage1_entered[0]:
            stage1_entered[0] = True
            on_stage("stage1", 0.50, "Predicting step timing", None)

    def _stage2_pre_hook(_mod: torch.nn.Module, _args: tuple[typing.Any, ...]) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Cancelled by user.")
        if not stage2_entered[0]:
            stage2_entered[0] = True
            on_stage("stage2", 0.72, "Placing footwork", None)

    for mod in _collect_torch_modules(onset_model):
        hook_handles.append(mod.register_forward_pre_hook(_stage1_pre_hook))
    for mod in _collect_torch_modules(arrow_model):
        hook_handles.append(mod.register_forward_pre_hook(_stage2_pre_hook))

    try:
        output_data = generator_mod.generate_output_data(**gen_kwargs)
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

    detected_bpm = float(
        output_data.beat_grid.bpm
        if getattr(output_data, "beat_grid", None) is not None
        else output_data.bpm
    )
    on_stage("export", 0.88, "Exporting chart", round(detected_bpm, 2))

    if is_saved:
        base_dir = pathlib.Path(clean_out)
        if pack_name and pack_name.strip():
            base_dir = base_dir / sm_format.sanitize_song_folder_name(pack_name.strip())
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
    else:
        song_dir_str = ""
        safe_stem = sm_format.sanitize_song_folder_name(resolved_title)
        sm_path = base_dir / f"{safe_stem}.sm"
        sm_text = output_data.generate_sm_output(music_filename=src_audio.name)
        desktop_sm.atomic_write_text(sm_path, sm_text)

    raw_offset = desktop_sm.read_sm_tag(sm_text, "OFFSET")
    try:
        offset_sec = (
            float(raw_offset)
            if raw_offset
            else float(getattr(output_data, "offset", 0.0))
        )
    except ValueError:
        offset_sec = 0.0

    difficulties = desktop_sm.summarize_sm_difficulties(sm_text)
    chart_id = uuid.uuid4().hex[:12]
    audio_url = register_media(served_audio_path)
    return {
        "id": chart_id,
        "title": resolved_title,
        "artist": resolved_artist,
        "subtitle": resolved_subtitle,
        "bpm": round(detected_bpm, 2),
        "offset_sec": round(offset_sec, 6),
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
        "saved": is_saved,
    }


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
        generator_mod: typing.Any = generator,
        beat_tracking_mod: typing.Any = stage1_inference,
        pretrained_mod: typing.Any = pretrained,
        is_other_busy: collections.abc.Callable[[], bool] | None = None,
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
        self._lock = threading.Lock()
        self._exec_lock = threading.Lock()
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

        Returns:
            Initial job snapshot dictionary.

        Raises:
            ValueError: If ``audio_path`` is empty, or ``output_dir`` is blank
                with no ``preview_dir``.
        """
        if not str(output_dir or "").strip() and self._preview_dir is None:
            raise ValueError("Please choose an output folder.")
        if not str(audio_path or "").strip():
            raise ValueError("Please select an audio file.")
        if self._is_other_busy is not None and self._is_other_busy():
            raise ValueError("Batch queue is currently running.")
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
                "cancel_event": cancel_event,
            },
            daemon=True,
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
        cancel_event: threading.Event,
    ) -> None:
        """Run generation work with periodic elapsed timer heartbeats."""
        start_ts = time.monotonic()
        done_flag = threading.Event()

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
            with self._exec_lock:
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled by user.")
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
                )
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            self._on_chart_created(chart)
            final_stages = _set_stage_state(
                _make_initial_stages(), "export", stage_status="done"
            )
            self._emit(
                job_id,
                "done",
                finish=True,
                status="done",
                stage="export",
                stages=final_stages,
                progress=1.0,
                elapsed_sec=round(time.monotonic() - start_ts, 2),
                bpm=chart["bpm"],
                message="Chart ready",
                chart=chart,
            )
        except JobCancelledError:
            self._emit(
                job_id,
                "cancelled",
                finish=True,
                status="cancelled",
                elapsed_sec=round(time.monotonic() - start_ts, 2),
                message="Cancelled",
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                cur_stage = str(self._jobs[job_id]["stage"])
                cur_stages = list(self._jobs[job_id]["stages"])
            self._emit(
                job_id,
                "error",
                finish=True,
                status="error",
                stages=_set_stage_state(
                    cur_stages, cur_stage, stage_status="error", stage_progress=0.0
                ),
                elapsed_sec=round(time.monotonic() - start_ts, 2),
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
        generator_mod: typing.Any = generator,
        beat_tracking_mod: typing.Any = stage1_inference,
        pretrained_mod: typing.Any = pretrained,
        is_other_busy: collections.abc.Callable[[], bool] | None = None,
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
        self._lock = threading.Lock()
        self._status = "idle"
        self._pack_name = ""
        self._output_dir = ""
        self._items: list[dict[str, typing.Any]] = []
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._settings: dict[str, typing.Any] = {}
        self._worker: threading.Thread | None = None
        self._subscribers: list[queue.Queue[dict[str, typing.Any]]] = []

    def is_running(self) -> bool:
        """Return ``True`` while a batch queue worker is actively processing."""
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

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
        with self._lock:
            if pack_name is not None:
                self._pack_name = pack_name.strip()
            if output_dir is not None:
                self._output_dir = output_dir.strip()
            if not self._output_dir:
                raise ValueError("Please choose an output folder.")
            self._pause_event.clear()
            self._cancel_event.clear()
            self._settings = dict(settings)
            if self._worker is not None and self._worker.is_alive():
                self._status = "running"
            else:
                self._status = "running"
                self._worker = threading.Thread(
                    target=self._run_loop,
                    daemon=True,
                )
                self._worker.start()
        self._broadcast()
        return self.snapshot()

    def pause(self) -> dict[str, typing.Any]:
        """Pause processing after the active item completes."""
        with self._lock:
            self._pause_event.set()
            if self._status == "running":
                self._status = "paused"
        self._broadcast()
        return self.snapshot()

    def cancel(self) -> dict[str, typing.Any]:
        """Cancel the active item and stop the batch queue."""
        with self._lock:
            self._cancel_event.set()
            self._pause_event.clear()
            self._status = "cancelled"
        self._broadcast()
        return self.snapshot()

    def retry_item(self, item_id: str) -> dict[str, typing.Any]:
        """Reset an errored or cancelled item back to ``queued``."""
        with self._lock:
            for item in self._items:
                if item["id"] == item_id:
                    item["status"] = "queued"
                    item["progress"] = 0.0
                    item["stage"] = ""
                    item["message"] = "Queued"
                    item["error"] = None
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

    def _run_loop(self) -> None:
        """Process queued items sequentially on a background worker thread."""
        while True:
            while True:
                if self._cancel_event.is_set():
                    with self._lock:
                        self._status = "cancelled"
                    self._broadcast()
                    break
                if self._pause_event.is_set():
                    with self._lock:
                        self._status = "paused"
                    self._broadcast()
                    break

                next_item: dict[str, typing.Any] | None = None
                with self._lock:
                    for item in self._items:
                        if item["status"] == "queued":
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
                    with self._lock:
                        self._status = "idle"
                    self._broadcast()
                    break

                self._broadcast()
                item_ref = next_item

                def _on_stage(
                    stage_id: str,
                    progress: float,
                    message: str,
                    _bpm: float | None,
                    *,
                    _item: dict[str, typing.Any] = item_ref,
                ) -> None:
                    with self._lock:
                        _item["stage"] = stage_id
                        _item["progress"] = round(progress, 3)
                        _item["message"] = message
                    self._broadcast()

                try:
                    chart = execute_single_generation(
                        audio_path=str(item_ref["audio_path"]),
                        output_dir=output_dir,
                        pack_name=pack_name or None,
                        evict_aux_models=False,
                        settings=run_settings,
                        session_cache=self._session_cache,
                        cancel_event=self._cancel_event,
                        on_stage=_on_stage,
                        register_media=self._register_media,
                        title=str(item_ref["title"]),
                        app_root=self._app_root,
                        pretrained_mod=self._pretrained_mod,
                        beat_tracking_mod=self._beat_tracking_mod,
                        generator_mod=self._generator_mod,
                    )
                    self._on_chart_created(chart)
                    with self._lock:
                        item_ref["status"] = "done"
                        item_ref["stage"] = "export"
                        item_ref["progress"] = 1.0
                        item_ref["message"] = "Done"
                        item_ref["chart_id"] = chart["id"]
                        item_ref["chart"] = chart
                except JobCancelledError:
                    with self._lock:
                        item_ref["status"] = "cancelled"
                        item_ref["message"] = "Cancelled"
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        item_ref["status"] = "error"
                        item_ref["error"] = str(exc)
                        item_ref["message"] = "Failed"
                self._broadcast()

            desktop_models.release_aux_feature_models(evict=True)
            with self._lock:
                if (
                    self._status == "running"
                    and not self._cancel_event.is_set()
                    and not self._pause_event.is_set()
                ):
                    continue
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
