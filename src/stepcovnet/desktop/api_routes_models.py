"""Model download, acceleration, import, unload, removal, and cache POST routes."""

from __future__ import annotations

import typing

from stepcovnet.desktop import api_security
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import state as desktop_state


def handle_post_models(
    path: str,
    body: dict[str, typing.Any],
    state: desktop_state.DesktopState,
    *,
    send_json: api_security.SendJsonFn,
) -> bool:
    """Dispatch model and acceleration ``POST /api/models/*`` routes.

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
    if path == "/api/models/download":
        preset = api_security.validate_preset_name(body.get("preset"))
        with state.admission_lock():
            op_token = state.try_acquire_model_op("download")
            if op_token is None:
                send_json(
                    409,
                    {
                        "error": (
                            "Another model download, import, or removal "
                            "is already in progress."
                        )
                    },
                )
                return True
            if (
                state.jobs.is_running()
                or state.queue.is_running()
                or state.downloads.is_running()
                or not state.try_acquire_exec_lock()
            ):
                state.release_model_op(op_token)
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active generation or model download "
                            "to finish before downloading models."
                        )
                    },
                )
                return True

        def _release_download_locks(_tok: str = op_token) -> None:
            try:
                state.release_exec_lock()
            finally:
                state.release_model_op(_tok)

        try:
            snap = state.downloads.start(
                preset,
                on_finish=_release_download_locks,
            )
        except Exception:
            _release_download_locks()
            raise
        send_json(
            202,
            {"download_id": snap["download_id"], "status": snap["status"]},
        )
        return True
    if path == "/api/models/acceleration":
        raw_backend = str(body.get("backend") or "").strip().lower()
        raw_dl_preset = str(body.get("download_preset") or "").strip().lower()
        dl_preset = raw_dl_preset if raw_dl_preset in {"fast", "champion"} else ""
        with state.admission_lock():
            if (
                state.jobs.is_running()
                or state.queue.is_running()
                or state.downloads.is_running()
            ):
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for the active chart generation or download "
                            "to finish before updating the local AI engine."
                        )
                    },
                )
                return True
            op_token = state.try_acquire_model_op("accel")
            if op_token is None:
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for the active model operation to finish "
                            "before updating the local AI engine."
                        )
                    },
                )
                return True

        released = False

        def _release_accel_op() -> None:
            nonlocal released
            if not released:
                released = True
                state.release_model_op(op_token)

        def _on_accel_finish(final_snap: dict[str, typing.Any]) -> None:
            try:
                if final_snap.get("status") == "done" and raw_backend.startswith(
                    "offline_"
                ):
                    patch_settings: dict[str, typing.Any] = {"run_mode": "offline"}
                    if dl_preset:
                        patch_settings["preset"] = dl_preset
                    patch: dict[str, typing.Any] = {"settings": patch_settings}
                    if dl_preset and bool(final_snap.get("restart_required")):
                        patch["pending_offline_preset"] = dl_preset
                    state.update_prefs(patch)
            finally:
                _release_accel_op()

        try:
            snap = state.accel.start(raw_backend, on_finish=_on_accel_finish)
        except Exception:
            _release_accel_op()
            raise
        if snap.get("relaunching"):
            try:
                if raw_backend.startswith("offline_"):
                    relaunch_settings: dict[str, typing.Any] = {"run_mode": "offline"}
                    relaunch_patch: dict[str, typing.Any] = {
                        "settings": relaunch_settings
                    }
                    if dl_preset:
                        relaunch_patch["pending_offline_preset"] = dl_preset
                        relaunch_settings["preset"] = dl_preset
                    state.update_prefs(relaunch_patch)
            finally:
                _release_accel_op()
        elif snap.get("status") != "running":
            _release_accel_op()
        send_json(202, snap)
        return True
    if path == "/api/models/import":
        raw_folder = str(body.get("folder_path") or "").strip()
        if not raw_folder:
            raise ValueError("Missing folder_path.")
        folder = api_security.validate_local_path(
            raw_folder,
            allowed_roots=api_security.allowed_local_roots(state),
            field_name="folder_path",
        )
        with state.admission_lock():
            op_token = state.try_acquire_model_op("import")
            if op_token is None:
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active model download or removal "
                            "to finish before importing models."
                        )
                    },
                )
                return True
            if (
                state.jobs.is_running()
                or state.queue.is_running()
                or state.downloads.is_running()
                or not state.try_acquire_exec_lock()
            ):
                state.release_model_op(op_token)
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active generation or model download "
                            "to finish before importing models."
                        )
                    },
                )
                return True
        try:
            try:
                imported = desktop_models.import_local_models_folder(
                    folder, app_root=state.app_root
                )
            finally:
                state.release_exec_lock()
        finally:
            state.release_model_op(op_token)
        overview = desktop_models.get_models_overview(
            state.session_cache,
            app_root=state.app_root,
            force_cpu=bool(state.prefs.settings.force_cpu),
        )
        desktop_logs.log_event(
            state.logs, f"Imported {len(imported)} model file(s) from {folder}"
        )
        send_json(
            200,
            {
                "ok": True,
                "imported_files": len(imported),
                "imported_paths": imported,
                "models": overview,
            },
        )
        return True
    if path == "/api/models/unload":
        state.session_cache.unload()
        desktop_logs.log_event(state.logs, "Unloaded warm models from memory")
        overview = desktop_models.get_models_overview(
            state.session_cache,
            app_root=state.app_root,
            force_cpu=bool(state.prefs.settings.force_cpu),
        )
        send_json(
            200,
            {
                "ok": True,
                "session": state.session_cache.status(),
                "models": overview,
            },
        )
        return True
    if path == "/api/models/cache/clear":
        removed = desktop_models.clear_desktop_cache(cache_dir=state.cache_dir)
        recent_charts, pruned_ids = state.prune_missing_charts()
        desktop_logs.log_event(
            state.logs, f"Cleared desktop cache ({removed} file(s) removed)"
        )
        overview = desktop_models.get_models_overview(
            state.session_cache,
            app_root=state.app_root,
            force_cpu=bool(state.prefs.settings.force_cpu),
        )
        send_json(
            200,
            {
                "ok": True,
                "removed_files": removed,
                "models": overview,
                "recent_charts": recent_charts,
                "pruned_chart_ids": pruned_ids,
            },
        )
        return True
    if path == "/api/models/remove":
        raw_preset = str(body.get("preset") or "").strip().lower()
        if raw_preset not in {"fast", "champion", "encoders", "all"}:
            raise ValueError(
                "Invalid model removal target; expected 'fast', "
                "'champion', 'encoders', or 'all'."
            )
        with state.admission_lock():
            op_token = state.try_acquire_model_op("remove")
            if op_token is None:
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active model download, import, or removal "
                            "to finish before removing models."
                        )
                    },
                )
                return True
            if (
                state.jobs.is_running()
                or state.queue.is_running()
                or state.downloads.is_running()
                or not state.try_acquire_exec_lock()
            ):
                state.release_model_op(op_token)
                send_json(
                    409,
                    {
                        "error": (
                            "Wait for active generation or model download "
                            "to finish before removing models."
                        )
                    },
                )
                return True
        try:
            try:
                removed_files, freed_bytes = desktop_models.remove_installed_models(
                    raw_preset,
                    session_cache=state.session_cache,
                    app_root=state.app_root,
                )
            finally:
                state.release_exec_lock()
        finally:
            state.release_model_op(op_token)
        overview = desktop_models.get_models_overview(
            state.session_cache,
            app_root=state.app_root,
            force_cpu=bool(state.prefs.settings.force_cpu),
        )
        desktop_logs.log_event(
            state.logs,
            f"Removed installed models ({raw_preset}): {removed_files} file(s), "
            f"{freed_bytes / (1024 * 1024):.1f} MB freed",
        )
        send_json(
            200,
            {
                "ok": True,
                "removed_files": removed_files,
                "freed_bytes": freed_bytes,
                "models": overview,
            },
        )
        return True
    return False


__all__ = [
    "handle_post_models",
]
