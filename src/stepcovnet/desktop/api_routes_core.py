"""Core chart, job, dialog, system, and batch queue POST route handlers."""

from __future__ import annotations

import collections.abc
import pathlib
import re
import typing
import urllib.parse

from stepcovnet.desktop import api_security
from stepcovnet.desktop import dialogs as desktop_dialogs
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import updates as desktop_updates


def handle_post_core(
    path: str,
    body: dict[str, typing.Any],
    state: desktop_state.DesktopState,
    *,
    send_json: api_security.SendJsonFn,
    reveal_fn: collections.abc.Callable[[str | pathlib.Path], bool] | None = None,
) -> bool:
    """Dispatch core Desktop Studio ``POST /api/*`` routes.

    Args:
        path: Request URL path (without query string).
        body: Parsed JSON request body dictionary.
        state: Active :class:`DesktopState` instance.
        send_json: Response callback accepting ``(status_code, payload_dict)``.
        reveal_fn: Optional file-manager reveal helper (defaults at call time
            to :func:`api_security.reveal_in_file_manager`).

    Returns:
        ``True`` if ``path`` matched and was handled, else ``False``.

    Raises:
        ValueError: If request parameters fail validation.
        FileNotFoundError: If a requested local file is missing.
        desktop_dialogs.DialogBusyError: If a native file dialog is already open.
        RuntimeError: If chart/job state invariants fail.
    """
    allowed_roots = api_security.allowed_local_roots(state)
    if path == "/api/prefs":
        clean_patch = api_security.sanitize_prefs_patch(
            body, allowed_roots=allowed_roots
        )
        updated = state.update_prefs(clean_patch)
        send_json(200, updated.to_dict())
        return True
    if path == "/api/track/inspect":
        raw_audio = str(body.get("audio_path") or "").strip()
        if not raw_audio:
            raise ValueError("Missing audio_path.")
        audio_path = api_security.validate_local_path(
            raw_audio, allowed_roots=allowed_roots, field_name="audio_path"
        )
        info = desktop_state.inspect_track(
            audio_path,
            media_registry=state.media,
            cache_dir=state.cache_dir,
        )
        send_json(200, info)
        return True
    if path == "/api/jobs":
        raw_audio = str(body.get("audio_path") or "").strip()
        audio_path = (
            api_security.validate_local_path(
                raw_audio, allowed_roots=allowed_roots, field_name="audio_path"
            )
            if raw_audio
            else ""
        )
        raw_out = str(body.get("output_dir") or "").strip()
        output_dir = (
            api_security.validate_local_path(
                raw_out, allowed_roots=allowed_roots, field_name="output_dir"
            )
            if raw_out
            else ""
        )
        raw_settings = (
            body.get("settings") if isinstance(body.get("settings"), dict) else None
        )
        if raw_settings is not None:
            raw_settings = api_security.sanitize_prefs_patch(
                {"settings": raw_settings}, allowed_roots=allowed_roots
            )["settings"]
        settings = state.merged_settings(raw_settings)
        with state.admission_lock():
            if state.downloads.is_running() or state.is_model_op_active():
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active model download, import, or removal "
                            "to finish before generating."
                        )
                    },
                )
                return True
            snap = state.jobs.start_job(
                audio_path=audio_path,
                output_dir=output_dir,
                settings=settings,
                title=body.get("title"),
                artist=body.get("artist"),
                subtitle=body.get("subtitle"),
                pack_name=body.get("pack_name"),
                turnstile_token=str(body.get("turnstile_token") or "").strip(),
            )
        send_json(202, {"job_id": snap["job_id"], "job": snap})
        return True
    if m := re.fullmatch(r"/api/jobs/([^/]+)/cancel", path):
        snap = state.jobs.cancel_job(m.group(1))
        if snap is None:
            send_json(404, {"error": "Job not found."})
        else:
            send_json(200, {"ok": True, "job": snap})
        return True
    if m := re.fullmatch(r"/api/charts/([^/]+)/polish", path):
        chart = state.get_chart(urllib.parse.unquote(m.group(1)))
        if chart is None:
            send_json(404, {"error": "Chart not found."})
            return True

        def _opt_img_path(field: str) -> str | None:
            raw_val = body.get(field)
            if isinstance(raw_val, str) and raw_val.strip():
                return api_security.validate_local_path(
                    raw_val, allowed_roots=allowed_roots, field_name=field
                )
            return None

        updated = desktop_sm.apply_quick_polish(
            chart,
            offset_delta_ms=body.get("offset_delta_ms"),
            offset_sec=body.get("offset_sec"),
            title=body.get("title"),
            artist=body.get("artist"),
            subtitle=body.get("subtitle"),
            genre=body.get("genre"),
            sample_start_sec=body.get("sample_start_sec"),
            sample_length_sec=body.get("sample_length_sec"),
            cover_image_path=_opt_img_path("cover_image_path"),
            clear_cover=bool(body.get("clear_cover", False)),
            banner_image_path=_opt_img_path("banner_image_path"),
            clear_banner=bool(body.get("clear_banner", False)),
            bg_image_path=_opt_img_path("bg_image_path"),
            clear_bg=bool(body.get("clear_bg", False)),
            register_media=state.media.media_url,
        )
        hydrated = state.hydrate_chart(updated)
        state.update_chart_record(hydrated)
        desktop_logs.log_event(
            state.logs, f"Updated chart polish: {hydrated.get('title', '')}"
        )
        send_json(200, hydrated)
        return True
    if path == "/api/logs/clear":
        state.logs.clear()
        send_json(200, {"ok": True})
        return True
    if m := re.fullmatch(r"/api/charts/([^/]+)/save", path):
        raw_out = str(body.get("output_dir") or "").strip()
        if not raw_out:
            raise ValueError("Please choose an output folder.")
        output_dir = api_security.validate_local_path(
            raw_out, allowed_roots=allowed_roots, field_name="output_dir"
        )
        export_folder = (
            bool(body["export_song_folder"])
            if "export_song_folder" in body and body["export_song_folder"] is not None
            else None
        )
        saved = state.save_chart(
            urllib.parse.unquote(m.group(1)),
            output_dir,
            export_song_folder=export_folder,
        )
        if saved is None:
            send_json(404, {"error": "Chart not found."})
            return True
        desktop_logs.log_event(
            state.logs,
            f"Saved chart: {saved.get('title', '')} -> "
            f"{saved.get('sm_path', output_dir)}",
        )
        send_json(200, saved)
        return True
    if m := re.fullmatch(r"/api/charts/([^/]+)/open", path):
        chart_id = urllib.parse.unquote(m.group(1))
        chart = state.get_chart(chart_id)
        if chart is None:
            send_json(404, {"error": "Chart not found."})
            return True
        if not desktop_state.RecentChartsStore.entry_exists_on_disk(chart):
            state.discard_chart(chart_id)
            send_json(
                404,
                {
                    "error": "Chart files were moved or deleted from disk.",
                    "pruned": True,
                },
            )
            return True
        send_json(200, {"ok": True, "chart": state.hydrate_chart(chart)})
        return True
    if m := re.fullmatch(r"/api/recent/([^/]+)/remove", path):
        chart_id = urllib.parse.unquote(m.group(1))
        removed = state.remove_recent(chart_id)
        send_json(200, {"ok": True, "removed": removed})
        return True
    if path == "/api/recent/clear":
        removed_count = state.clear_recent()
        send_json(200, {"ok": True, "removed": removed_count})
        return True
    if m := re.fullmatch(r"/api/charts/([^/]+)/export-zip", path):
        chart = state.get_chart(urllib.parse.unquote(m.group(1)))
        if chart is None:
            send_json(404, {"error": "Chart not found."})
            return True
        raw_dest = str(body.get("dest_path") or "").strip()
        if not raw_dest:
            raise ValueError("Missing dest_path.")
        dest_path = api_security.validate_local_path(
            raw_dest, allowed_roots=allowed_roots, field_name="dest_path"
        )
        zipped = desktop_sm.export_chart_zip(chart, dest_path)
        desktop_logs.log_event(state.logs, f"Exported chart ZIP: {zipped}")
        send_json(200, {"ok": True, "zip_path": str(zipped)})
        return True
    if path == "/api/media/preview":
        raw_path = str(body.get("path") or "").strip()
        if not raw_path:
            raise ValueError("Missing path.")
        target = api_security.validate_local_path(
            raw_path, allowed_roots=allowed_roots, field_name="path"
        )
        img_path = pathlib.Path(target)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        if img_path.suffix.lower() not in desktop_sm.SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {img_path.suffix or '(none)'}")
        send_json(
            200,
            {
                "ok": True,
                "url": state.media.media_url(img_path),
                "filename": img_path.name,
            },
        )
        return True
    if path == "/api/system/reveal":
        raw_target = str(body.get("path") or "").strip()
        if not raw_target:
            raise ValueError("Missing path.")
        target = api_security.validate_local_path(
            raw_target, allowed_roots=allowed_roots, field_name="path"
        )
        resolved_reveal = (
            reveal_fn if reveal_fn is not None else api_security.reveal_in_file_manager
        )
        ok = resolved_reveal(target)
        send_json(200, {"ok": ok})
        return True
    if path == "/api/system/open-url":
        raw_url = str(body.get("url") or "").strip()
        if not raw_url:
            raise ValueError("Missing url.")
        ok = desktop_updates.open_external_update_url(raw_url)
        send_json(200, {"ok": ok})
        return True
    if path == "/api/dialogs/pick-file":
        raw_kind = str(body.get("kind") or "audio").strip()
        kind = api_security.DIALOG_KIND_ALLOWLIST.get(raw_kind, "audio")
        raw_title = str(body.get("title") or "").strip()
        title = api_security.DIALOG_TITLE_ALLOWLIST.get(raw_title)
        picked = desktop_dialogs.pick_file(kind, title=title)
        send_json(200, {"path": picked})
        return True
    if path == "/api/dialogs/pick-files":
        raw_kind = str(body.get("kind") or "audio").strip()
        kind = api_security.DIALOG_KIND_ALLOWLIST.get(raw_kind, "audio")
        raw_title = str(body.get("title") or "").strip()
        title = api_security.DIALOG_TITLE_ALLOWLIST.get(raw_title)
        picked_list = desktop_dialogs.pick_files(kind, title=title)
        send_json(200, {"paths": picked_list})
        return True
    if path == "/api/dialogs/pick-folder":
        raw_title = str(body.get("title") or "").strip()
        title = api_security.DIALOG_TITLE_ALLOWLIST.get(
            raw_title, "Select Output Folder"
        )
        picked = desktop_dialogs.pick_folder(title=title)
        send_json(200, {"path": picked})
        return True
    if path == "/api/dialogs/save-zip":
        picked = desktop_dialogs.save_zip(default_name="chart.zip")
        send_json(200, {"path": picked})
        return True
    return False


def handle_post_queue(
    path: str,
    body: dict[str, typing.Any],
    state: desktop_state.DesktopState,
    *,
    send_json: api_security.SendJsonFn,
) -> bool:
    """Dispatch batch queue ``POST /api/queue/*`` routes.

    Args:
        path: Request URL path (without query string).
        body: Parsed JSON request body dictionary.
        state: Active :class:`DesktopState` instance.
        send_json: Response callback accepting ``(status_code, payload_dict)``.

    Returns:
        ``True`` if ``path`` matched and was handled, else ``False``.

    Raises:
        ValueError: If request parameters fail validation.
    """
    allowed_roots = api_security.allowed_local_roots(state)
    if path == "/api/queue/add":
        raw_paths = body.get("paths")
        if not isinstance(raw_paths, list):
            raise ValueError("paths must be a list of strings.")
        clean_paths = [
            api_security.validate_local_path(
                str(p), allowed_roots=allowed_roots, field_name="paths"
            )
            for p in raw_paths
            if str(p or "").strip()
        ]
        raw_out = body.get("output_dir")
        clean_out = (
            api_security.validate_local_path(
                str(raw_out),
                allowed_roots=allowed_roots,
                field_name="output_dir",
            )
            if isinstance(raw_out, str) and raw_out.strip()
            else None
        )
        snap = state.queue.add_paths(
            clean_paths,
            pack_name=body.get("pack_name"),
            output_dir=clean_out,
        )
        send_json(200, snap)
        return True
    if path == "/api/queue/start":
        raw_settings = (
            body.get("settings") if isinstance(body.get("settings"), dict) else None
        )
        if raw_settings is not None:
            raw_settings = api_security.sanitize_prefs_patch(
                {"settings": raw_settings}, allowed_roots=allowed_roots
            )["settings"]
        settings = state.merged_settings(raw_settings)
        raw_out = body.get("output_dir")
        clean_out = (
            api_security.validate_local_path(
                str(raw_out),
                allowed_roots=allowed_roots,
                field_name="output_dir",
            )
            if isinstance(raw_out, str) and raw_out.strip()
            else None
        )
        with state.admission_lock():
            if state.downloads.is_running() or state.is_model_op_active():
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active model download, import, or removal "
                            "to finish before starting the queue."
                        )
                    },
                )
                return True
            snap = state.queue.start(
                settings=settings,
                pack_name=body.get("pack_name"),
                output_dir=clean_out,
            )
        send_json(200, snap)
        return True
    if path == "/api/queue/pause":
        send_json(200, state.queue.pause())
        return True
    if path == "/api/queue/cancel":
        send_json(200, state.queue.cancel())
        return True
    if path == "/api/queue/clear":
        send_json(200, state.queue.clear())
        return True
    if m := re.fullmatch(r"/api/queue/retry/([^/]+)", path):
        send_json(200, state.queue.retry_item(m.group(1)))
        return True
    if m := re.fullmatch(r"/api/queue/remove/([^/]+)", path):
        send_json(200, state.queue.remove_item(m.group(1)))
        return True
    return False


__all__ = [
    "handle_post_core",
    "handle_post_queue",
]
