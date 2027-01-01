"""Single-song offline chart generation executor for Desktop Studio."""

from __future__ import annotations

import collections.abc
import contextlib
import datetime
import pathlib
import threading
import time
import typing
import uuid
from typing import TYPE_CHECKING

from stepcovnet.core import audio_metadata, download_cancel, pretrained, sm_media_utils
from stepcovnet.desktop import jobs_models
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import sm as desktop_sm

if TYPE_CHECKING:
    import torch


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
        logs: Optional desktop log buffer for beat-grid and export telemetry.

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
            raise jobs_models.JobCancelledError("Cancelled by user.")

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
                    and now - float(dl_throttle["ts"]) >= jobs_models.DL_UI_THROTTLE_SEC
                )
                or now - float(dl_throttle["ts"])
                >= jobs_models.DL_UI_THROTTLE_SEC * 2.0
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
            onset_model, arrow_model, preset_kwargs, preset_label = (
                jobs_models.resolve_warm_models(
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
            )
        except download_cancel.DownloadCancelledError as exc:
            raise jobs_models.JobCancelledError("Cancelled by user.") from exc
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

        selected_presets = jobs_models.resolve_difficulty_presets(
            settings.get("difficulties")
        )
        s1_inf = jobs_models.require_module("stage1_inference")
        if generator_mod is None:
            generator_mod = jobs_models.require_module("generator")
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
                raise jobs_models.JobCancelledError("Cancelled by user.")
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
                raise jobs_models.JobCancelledError("Cancelled by user.")
            should_emit = False
            with state_lock:
                if not stage2_entered[0]:
                    stage2_entered[0] = True
                    current_stage[0] = "stage2"
                    max_progress[0] = max(max_progress[0], 0.72)
                    should_emit = True
            if should_emit:
                on_stage("stage2", 0.72, "Placing footwork", None)

        for mod in jobs_models.collect_torch_modules(onset_model):
            hook_handles.append(mod.register_forward_pre_hook(_stage1_pre_hook))
        for mod in jobs_models.collect_torch_modules(arrow_model):
            hook_handles.append(mod.register_forward_pre_hook(_stage2_pre_hook))

        try:
            output_data = generator_mod.generate_output_data(**gen_kwargs)
        except download_cancel.DownloadCancelledError as exc:
            raise jobs_models.JobCancelledError("Cancelled by user.") from exc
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


__all__ = ["execute_single_generation"]
