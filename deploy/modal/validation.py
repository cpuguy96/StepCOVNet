"""Validation, auth, and ephemeral temp-upload cleanup helpers for Modal deployment."""

from __future__ import annotations

import hmac
import importlib
import math
import pathlib
import subprocess
import time

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_DURATION_SECONDS = 360.0
DEFAULT_ORPHAN_TTL_SECONDS = 1800.0


class UserValidationError(ValueError):
    """User-facing audio/input validation error safe to surface in poll responses."""


def probe_audio_duration(audio_path: pathlib.Path) -> float:
    """Measure audio duration in seconds across WAV/OGG/FLAC/MP3 and M4A/MP4 containers.

    Uses ``soundfile.info`` for fast libsndfile formats and falls back to
    ``ffprobe`` for containers libsndfile does not support (such as ``.m4a``).
    """
    try:
        sf = importlib.import_module("soundfile")
        dur = float(sf.info(str(audio_path)).duration)
        if math.isfinite(dur) and dur > 0:
            return dur
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UserValidationError(
            "Unable to decode audio duration; upload a valid audio file."
        ) from exc

    if proc.returncode == 0 and proc.stdout.strip():
        try:
            dur = float(proc.stdout.strip())
        except ValueError:
            dur = float("nan")
        if math.isfinite(dur) and dur > 0:
            return dur
    raise UserValidationError(
        "Unable to decode audio duration; upload a valid audio file."
    )


def detect_audio_extension(header_bytes: bytes) -> str | None:
    """Detect supported audio container extension from leading magic bytes.

    Args:
        header_bytes: At least the first 12 bytes of the uploaded audio payload.

    Returns:
        Normalized extension (``".mp3"``, ``".wav"``, ``".ogg"``, ``".flac"``, or
        ``".m4a"``), or ``None`` if the magic bytes do not match a supported format.
    """
    if len(header_bytes) < 4:
        return None
    if header_bytes[:4] == b"OggS":
        return ".ogg"
    if header_bytes[:4] == b"fLaC":
        return ".flac"
    if (
        len(header_bytes) >= 12
        and header_bytes[:4] == b"RIFF"
        and header_bytes[8:12] == b"WAVE"
    ):
        return ".wav"
    if header_bytes[:3] == b"ID3":
        return ".mp3"
    # Raw MPEG ADTS / MP3 frame sync (11 set bits: 0xFF followed by 0xE0 mask)
    if header_bytes[0] == 0xFF and (header_bytes[1] & 0xE0) == 0xE0:
        return ".mp3"
    if len(header_bytes) >= 12 and header_bytes[4:8] == b"ftyp":
        return ".m4a"
    return None


def verify_bearer_header(auth_header: str | None, expected_secret: str) -> bool:
    """Verify ``Authorization: Bearer <token>`` in constant time."""
    if not expected_secret or not auth_header:
        return False
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return False
    token = auth_header[len(prefix) :].strip()
    if not token:
        return False
    return hmac.compare_digest(token, expected_secret)


def validate_audio_payload(
    payload: bytes,
    *,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> str:
    """Validate uploaded byte size and audio magic bytes.

    Returns:
        Detected audio file extension (e.g. ``".mp3"``).

    Raises:
        ValueError: If payload is empty, exceeds ``max_bytes``, or fails magic-byte checks.
    """
    if not payload:
        raise ValueError("Uploaded audio payload is empty.")
    if len(payload) > max_bytes:
        raise ValueError(
            f"Uploaded audio ({len(payload)} bytes) exceeds max limit ({max_bytes} bytes)."
        )
    ext = detect_audio_extension(payload[:16])
    if ext is None:
        raise ValueError(
            "Unsupported audio format. Upload MP3, WAV, OGG, FLAC, or M4A."
        )
    return ext


def sweep_expired_temp_uploads(
    temp_dir: pathlib.Path,
    *,
    max_age_seconds: float = DEFAULT_ORPHAN_TTL_SECONDS,
    now_ts: float | None = None,
) -> int:
    """Delete ephemeral uploaded audio files older than ``max_age_seconds``.

    Returns:
        Number of expired files removed.
    """
    if not temp_dir.is_dir():
        return 0
    cutoff = (time.time() if now_ts is None else now_ts) - max_age_seconds
    removed = 0
    for entry in temp_dir.iterdir():
        if not entry.is_file():
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed
