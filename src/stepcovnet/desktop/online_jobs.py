"""Stdlib-only online chart generation client for StepCOVNet Desktop Studio.

Submits a single audio file (<= 25 MB, <= 6 min) plus a Cloudflare Turnstile
token obtained from ``stepcov.net/desktop-verify`` to ``/api/desktop/jobs``,
polls until completion, writes a StepMania song folder (or standalone ``.sm``)
to disk, and returns the exact same ``ChartPayload`` dictionary produced by
local offline generation — with zero ML dependencies imported.
"""

from __future__ import annotations

import base64
import binascii
import collections.abc
import datetime
import http.client
import json
import mimetypes
import os
import pathlib
import re
import tempfile
import threading
import typing
import urllib.error
import urllib.parse
import urllib.request
import uuid

from stepcovnet.core import sm_media_utils
from stepcovnet.desktop import sm as desktop_sm

DEFAULT_CLOUD_API_URL: str = "https://stepcov.net"
CLOUD_API_URL_ENV_VAR: str = "STEPCOVNET_CLOUD_API_URL"
ONLINE_MAX_AUDIO_BYTES: int = 25 * 1024 * 1024
ONLINE_MAX_DURATION_SEC: float = 360.0
ONLINE_POLL_INTERVAL_SEC: float = 2.0
ONLINE_MAX_POLL_ATTEMPTS: int = 90
ONLINE_MAX_TRANSIENT_POLL_ERRORS: int = 3
_POST_TIMEOUT_SEC: float = 45.0
_POLL_TIMEOUT_SEC: float = 20.0
ONLINE_MAX_RESPONSE_BYTES: int = 32 * 1024 * 1024
_MAX_ERROR_BYTES: int = 64 * 1024
ONLINE_MAX_ART_B64_CHARS: int = (8 * 1024 * 1024 // 3) * 4
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_SAFE_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})

_AUDIO_MIME_BY_EXT: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
}

_MODAL_STAGE_MAP: dict[int, tuple[str, float, str]] = {
    0: ("audio", 0.15, "Uploading and preparing audio"),
    1: ("beats", 0.32, "Tracking beats on cloud GPU"),
    2: ("stage1", 0.56, "Predicting step timing on cloud GPU"),
    3: ("stage2", 0.80, "Generating footwork on cloud GPU"),
    4: ("export", 0.92, "Packaging chart"),
}


class OnlineJobCancelledError(RuntimeError):
    """Raised when an online generation job is cancelled cooperatively."""


def resolve_cloud_api_url(override: str | None = None) -> str:
    """Resolve and validate the online generation API base URL.

    Allows ``https://`` origins universally, plus ``http://127.0.0.1`` and
    ``http://localhost`` strictly for local testing.

    Args:
        override: Optional explicit base URL override.

    Returns:
        Normalized base URL without a trailing slash.

    Raises:
        ValueError: If the configured URL is not a valid allowed origin.
    """
    raw = (
        override
        if override is not None and str(override).strip()
        else os.environ.get(CLOUD_API_URL_ENV_VAR, DEFAULT_CLOUD_API_URL)
    )
    cleaned = str(raw).strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return cleaned
    if scheme == "http" and host in {"127.0.0.1", "localhost"}:
        return cleaned
    raise ValueError(
        f"Invalid online API URL {raw!r}: expected https:// or loopback http://."
    )


def _guess_audio_mime(audio_path: pathlib.Path) -> str:
    ext = audio_path.suffix.lower()
    if ext in _AUDIO_MIME_BY_EXT:
        return _AUDIO_MIME_BY_EXT[ext]
    guessed, _ = mimetypes.guess_type(audio_path.name)
    return guessed or "application/octet-stream"


def _read_http_error_message(exc: urllib.error.HTTPError) -> str:
    """Extract a human-readable error message from a JSON or text HTTP error."""
    detail = ""
    try:
        raw = exc.read(_MAX_ERROR_BYTES)
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict):
            detail = str(parsed.get("error") or parsed.get("detail") or "").strip()
    except Exception:  # noqa: BLE001
        detail = ""
    if detail:
        return detail
    if exc.code == 403:
        return "Security verification failed. Please try generating again."
    if exc.code == 413:
        return (
            "Audio file exceeds the 25 MB online limit. "
            "Switch to Offline mode for unlimited file sizes."
        )
    if exc.code == 429:
        return (
            "Online generation quota reached. "
            "Install the Offline engine in Models for unlimited local charts."
        )
    if exc.code == 503:
        return "Online generation is temporarily unavailable."
    return f"Online generation failed (HTTP {exc.code})."


def _decode_optional_b64(raw: typing.Any) -> bytes | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    stripped = raw.strip()
    if len(stripped) > ONLINE_MAX_ART_B64_CHARS:
        return None
    try:
        return base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError):
        return None


def _atomic_write_bytes_no_symlink(dest: pathlib.Path, data: bytes) -> None:
    """Atomically write ``data`` to ``dest``, rejecting pre-existing symlinks."""
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked file: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP 3xx redirects to prevent scheme downgrade or host hijacking."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: typing.Any,
        code: int,
        msg: str,
        headers: typing.Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "Unexpected redirect from online generation service.",
            headers,
            fp,
        )


def _safe_jacket_filename(raw_name: typing.Any) -> str:
    if isinstance(raw_name, str) and raw_name.strip():
        ext = pathlib.Path(raw_name.strip()).suffix.lower()
        if ext in _SAFE_IMAGE_EXTS:
            return f"jacket{ext}"
    return "jacket.png"


def _rewrite_sm_header_tags(
    sm_text: str,
    *,
    music_filename: str,
    title: str,
    artist: str,
    subtitle: str,
    banner_name: str = "",
    background_name: str = "",
    jacket_name: str = "",
) -> str:
    """Ensure exported ``.sm`` header tags match staged filenames and metadata."""
    updated = desktop_sm.upsert_sm_tag(sm_text, "MUSIC", music_filename)
    updated = desktop_sm.upsert_sm_tag(updated, "TITLE", title)
    if artist:
        updated = desktop_sm.upsert_sm_tag(updated, "ARTIST", artist)
    if subtitle:
        updated = desktop_sm.upsert_sm_tag(updated, "SUBTITLE", subtitle)
    if banner_name:
        updated = desktop_sm.upsert_sm_tag(updated, "BANNER", banner_name)
    if background_name:
        updated = desktop_sm.upsert_sm_tag(updated, "BACKGROUND", background_name)
    if jacket_name:
        updated = desktop_sm.upsert_sm_tag(updated, "JACKET", jacket_name)
    return updated


def _http_json(
    req: urllib.request.Request,
    *,
    timeout: float,
) -> dict[str, typing.Any]:
    """Execute ``req`` without following redirects and decode a bounded JSON object."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:  # noqa: S310
        raw = resp.read(ONLINE_MAX_RESPONSE_BYTES + 1)
    if len(raw) > ONLINE_MAX_RESPONSE_BYTES:
        raise RuntimeError(
            "Online generation response exceeded the maximum allowed size."
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(
            "Online generation service returned an unexpected response."
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Online generation service returned an unexpected response.")
    return payload


def execute_online_generation(
    *,
    audio_path: str,
    output_dir: str,
    settings: dict[str, typing.Any],
    cancel_event: threading.Event,
    on_stage: collections.abc.Callable[[str, float, str, float | None], None],
    register_media: collections.abc.Callable[[str | pathlib.Path], str],
    turnstile_token: str,
    title: str | None = None,
    artist: str | None = None,
    subtitle: str | None = None,
    pack_name: str | None = None,
    preview_dir: pathlib.Path | None = None,
    cloud_api_url: str | None = None,
    poll_interval_sec: float = ONLINE_POLL_INTERVAL_SEC,
    max_poll_attempts: int = ONLINE_MAX_POLL_ATTEMPTS,
) -> dict[str, typing.Any]:
    """Generate a chart online via ``stepcov.net/api/desktop/jobs`` and stage locally.

    Args:
        audio_path: Local path to the input audio file.
        output_dir: Destination folder, or blank to stage in ``preview_dir``.
        settings: Merged Desktop Studio settings dictionary.
        cancel_event: Cooperative cancellation event.
        on_stage: Callback ``(stage_id, progress, message, bpm)``.
        register_media: Media registry helper returning ``/api/media/<id>``.
        turnstile_token: Cloudflare Turnstile token from ``desktop-verify``.
        title: Optional song title override.
        artist: Optional artist override.
        subtitle: Optional subtitle override.
        pack_name: Optional pack subfolder under ``output_dir``.
        preview_dir: Directory for unsaved preview staging when ``output_dir`` is blank.
        cloud_api_url: Optional API base URL override (defaults to ``https://stepcov.net``).
        poll_interval_sec: Seconds between status polls.
        max_poll_attempts: Maximum poll iterations before timing out.

    Returns:
        Completed ``ChartPayload`` dictionary matching offline generation.

    Raises:
        FileNotFoundError: If ``audio_path`` does not exist.
        ValueError: If validation fails (file > 25 MB, missing Turnstile token, bad URL).
        OnlineJobCancelledError: If ``cancel_event`` is triggered.
        RuntimeError: If the cloud service rejects or fails the job.
    """

    def _check_cancel() -> None:
        if cancel_event.is_set():
            raise OnlineJobCancelledError("Cancelled by user.")

    _check_cancel()
    src_audio = pathlib.Path(audio_path)
    if not src_audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    clean_token = str(turnstile_token or "").strip()
    if not clean_token:
        raise ValueError(
            "Online verification is required before uploading. Please retry."
        )

    base_url = resolve_cloud_api_url(cloud_api_url)
    clean_out = str(output_dir or "").strip()
    is_saved = bool(clean_out)
    if not is_saved and preview_dir is None:
        raise ValueError("Please choose an output folder.")

    resolved_title = (title or "").strip() or src_audio.stem
    resolved_artist = (artist or "").strip()
    resolved_subtitle = (subtitle or "").strip()

    with src_audio.open("rb") as fh:
        audio_bytes = fh.read(ONLINE_MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        raise ValueError("Selected audio file is empty.")
    if len(audio_bytes) > ONLINE_MAX_AUDIO_BYTES:
        raise ValueError(
            "Audio file exceeds the 25 MB online limit. "
            "Switch to Offline mode to generate larger tracks locally."
        )
    probed_duration = desktop_sm.probe_audio_info(src_audio)[0]
    if probed_duration > ONLINE_MAX_DURATION_SEC:
        raise ValueError(
            "Audio track exceeds the 6-minute online limit. "
            "Switch to Offline mode to generate longer tracks locally."
        )
    _check_cancel()
    on_stage("audio", 0.08, "Uploading audio to cloud GPU", None)

    create_req = urllib.request.Request(
        f"{base_url}/api/desktop/jobs",
        data=audio_bytes,
        method="POST",
        headers={
            "Content-Type": _guess_audio_mime(src_audio),
            "X-Audio-Filename": urllib.parse.quote(src_audio.name, safe=""),
            "X-Song-Title": urllib.parse.quote(resolved_title, safe=""),
            "X-Turnstile-Token": clean_token,
            "X-Client-Platform": "desktop",
            "User-Agent": "StepCOVNet-Desktop",
        },
    )
    try:
        created = _http_json(create_req, timeout=_POST_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_read_http_error_message(exc)) from exc
    except (
        urllib.error.URLError,
        TimeoutError,
        http.client.HTTPException,
        OSError,
    ) as exc:
        raise RuntimeError(
            "Could not reach stepcov.net. Check your internet connection or "
            "switch to Offline mode."
        ) from exc

    remote_job_id = str(created.get("job_id") or "").strip()
    if not _SAFE_JOB_ID_RE.fullmatch(remote_job_id):
        raise RuntimeError("Online generation service did not return a valid job ID.")

    on_stage("audio", 0.16, "Queued on cloud GPU", None)
    completed: dict[str, typing.Any] | None = None
    transient_errors = 0
    poll_url = (
        f"{base_url}/api/desktop/jobs/{urllib.parse.quote(remote_job_id, safe='')}"
    )

    for _ in range(max(1, int(max_poll_attempts))):
        if cancel_event.wait(timeout=max(0.0, float(poll_interval_sec))):
            raise OnlineJobCancelledError("Cancelled by user.")
        poll_req = urllib.request.Request(
            poll_url,
            method="GET",
            headers={
                "X-Client-Platform": "desktop",
                "User-Agent": "StepCOVNet-Desktop",
            },
        )
        try:
            status_payload = _http_json(poll_req, timeout=_POLL_TIMEOUT_SEC)
            transient_errors = 0
        except urllib.error.HTTPError as exc:
            if exc.code >= 500 or exc.code == 429:
                transient_errors += 1
                if transient_errors >= ONLINE_MAX_TRANSIENT_POLL_ERRORS:
                    raise RuntimeError(_read_http_error_message(exc)) from exc
                continue
            raise RuntimeError(_read_http_error_message(exc)) from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            transient_errors += 1
            if transient_errors >= ONLINE_MAX_TRANSIENT_POLL_ERRORS:
                raise RuntimeError(
                    "Lost connection to stepcov.net while generating. Please retry."
                ) from exc
            continue

        status = str(status_payload.get("status") or "").strip().lower()
        if status == "completed":
            completed = status_payload
            break
        if status == "failed":
            err_msg = str(
                status_payload.get("error") or "Online chart generation failed."
            ).strip()
            raise RuntimeError(err_msg)

        raw_stage = status_payload.get("stage")
        stage_num = (
            raw_stage
            if isinstance(raw_stage, int) and not isinstance(raw_stage, bool)
            else 0
        )
        stage_id, stage_prog, stage_msg = _MODAL_STAGE_MAP.get(
            stage_num, ("beats", 0.25, "Running on cloud GPU")
        )
        raw_bpm = status_payload.get("bpm")
        bpm_val = (
            round(float(raw_bpm), 2)
            if isinstance(raw_bpm, (int, float))
            and not isinstance(raw_bpm, bool)
            and float(raw_bpm) > 0
            else None
        )
        on_stage(stage_id, stage_prog, stage_msg, bpm_val)

    _check_cancel()
    if completed is None:
        raise RuntimeError(
            "Online chart generation timed out. Please retry or switch to Offline mode."
        )

    raw_sm_text = str(completed.get("sm_text") or "")
    if not raw_sm_text.strip():
        raise RuntimeError("Online generation returned an empty chart.")

    final_title = str(completed.get("title") or "").strip() or resolved_title
    raw_bpm = completed.get("bpm")
    if (
        isinstance(raw_bpm, (int, float))
        and not isinstance(raw_bpm, bool)
        and float(raw_bpm) > 0
    ):
        detected_bpm = float(raw_bpm)
    else:
        parsed_bpms = desktop_sm.parse_sm_bpms(
            desktop_sm.read_sm_tag(raw_sm_text, "BPMS")
        )
        detected_bpm = float(parsed_bpms[0][1]) if parsed_bpms else 120.0
    on_stage("export", 0.92, "Saving chart locally", round(detected_bpm, 2))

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

    export_folder = (
        True if not is_saved else bool(settings.get("export_song_folder", True))
    )
    safe_stem = sm_media_utils.sanitize_song_folder_name(final_title)
    cover_url = ""
    banner_url = ""
    bg_url = ""
    served_audio_path = str(src_audio.resolve())

    if export_folder:
        song_dir = base_dir / safe_stem
        song_dir.mkdir(parents=True, exist_ok=True)
        staged_audio = song_dir / src_audio.name
        if staged_audio.is_symlink() or staged_audio.resolve() != src_audio.resolve():
            _atomic_write_bytes_no_symlink(staged_audio, audio_bytes)
        served_audio_path = str(staged_audio.resolve())

        banner_name = ""
        banner_bytes = _decode_optional_b64(completed.get("banner_b64"))
        if banner_bytes:
            banner_name = "banner.png"
            banner_path = song_dir / banner_name
            _atomic_write_bytes_no_symlink(banner_path, banner_bytes)
            banner_url = register_media(banner_path)

        bg_name = ""
        bg_bytes = _decode_optional_b64(completed.get("background_b64"))
        if bg_bytes:
            bg_name = "background.png"
            bg_path = song_dir / bg_name
            _atomic_write_bytes_no_symlink(bg_path, bg_bytes)
            bg_url = register_media(bg_path)

        jacket_name = ""
        jacket_bytes = _decode_optional_b64(completed.get("jacket_b64"))
        if jacket_bytes:
            jacket_name = _safe_jacket_filename(completed.get("jacket_filename"))
            jacket_path = song_dir / jacket_name
            _atomic_write_bytes_no_symlink(jacket_path, jacket_bytes)
            cover_url = register_media(jacket_path)

        sm_text = _rewrite_sm_header_tags(
            raw_sm_text,
            music_filename=staged_audio.name,
            title=final_title,
            artist=resolved_artist,
            subtitle=resolved_subtitle,
            banner_name=banner_name,
            background_name=bg_name,
            jacket_name=jacket_name,
        )
        sm_path = song_dir / f"{safe_stem}.sm"
        desktop_sm.atomic_write_text(sm_path, sm_text)
        song_dir_str = str(song_dir.resolve())
    else:
        song_dir_str = ""
        sm_text = _rewrite_sm_header_tags(
            raw_sm_text,
            music_filename=src_audio.name,
            title=final_title,
            artist=resolved_artist,
            subtitle=resolved_subtitle,
        )
        sm_path = base_dir / f"{safe_stem}.sm"
        desktop_sm.atomic_write_text(sm_path, sm_text)

    offset_sec = desktop_sm.read_sm_float_tag(sm_text, "OFFSET", 0.0)
    sample_start_sec = desktop_sm.read_sm_float_tag(sm_text, "SAMPLESTART", 0.0)
    sample_length_sec = desktop_sm.read_sm_float_tag(sm_text, "SAMPLELENGTH", 15.0)
    resolved_genre = desktop_sm.read_sm_tag(sm_text, "GENRE")
    resolved_credit = desktop_sm.read_sm_tag(sm_text, "CREDIT") or "StepCOVNet"
    difficulties = desktop_sm.summarize_sm_difficulties(sm_text)
    chart_id = uuid.uuid4().hex[:12]
    audio_url = register_media(served_audio_path)

    return {
        "id": chart_id,
        "title": final_title,
        "artist": resolved_artist or desktop_sm.read_sm_tag(sm_text, "ARTIST"),
        "subtitle": resolved_subtitle or desktop_sm.read_sm_tag(sm_text, "SUBTITLE"),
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
        "preset": "online",
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "difficulties": difficulties,
        "playability_errors": sum(
            int(d.get("validity_errors", 0)) for d in difficulties
        ),
        "saved": is_saved,
    }
