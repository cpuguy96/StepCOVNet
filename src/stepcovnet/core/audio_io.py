"""Universal audio decoding with transparent ``ffmpeg`` fallback for ``.m4a``/AAC."""

from __future__ import annotations

import math
import os
import pathlib
import subprocess

import librosa
import numpy as np
import soundfile as sf

from stepcovnet.core import subprocess_utils

DEFAULT_FALLBACK_SR = 44100
DEFAULT_FFMPEG_TIMEOUT_S = 120.0
DEFAULT_FFPROBE_TIMEOUT_S = 15.0
_REMOVED_AUDIO_STDLIB_MODULES: frozenset[str] = frozenset(
    {"aifc", "audioop", "chunk", "sunau", "audioread"}
)


def _resolve_cli_path(audio_path: str | os.PathLike[str]) -> str:
    """Return an absolute path string safe against leading-dash CLI flag parsing."""
    return os.fspath(pathlib.Path(audio_path).resolve())


def _format_ffmpeg_seconds(value: float) -> str:
    """Format a non-negative duration/offset in seconds without rounding tiny positives to zero."""
    return f"{value:.6f}" if value >= 1e-6 else f"{value:.9f}"


def _is_native_libsndfile_readable(
    path_str: str, *, require_nonempty: bool = False
) -> bool:
    """Return True when ``libsndfile`` can open ``path_str`` natively."""
    try:
        with sf.SoundFile(path_str) as handle:
            frames = int(handle.frames)
            valid_frames = frames > 0 if require_nonempty else frames >= 0
            return valid_frames and int(handle.samplerate) > 0
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        return False


def _is_audio_decode_error(exc: Exception) -> bool:
    """Return True when ``exc`` is a ``soundfile``/``audioread``/OS decode failure."""
    if isinstance(exc, (sf.SoundFileError, OSError)):
        return True
    if isinstance(exc, ImportError):
        missing = str(getattr(exc, "name", "") or "").split(".")[0]
        if missing in _REMOVED_AUDIO_STDLIB_MODULES:
            return True
        msg_lower = str(exc).lower()
        return any(
            f"'{mod}'" in msg_lower or f'"{mod}"' in msg_lower
            for mod in _REMOVED_AUDIO_STDLIB_MODULES
        )
    mod = getattr(type(exc), "__module__", "")
    return isinstance(mod, str) and (mod == "audioread" or mod.startswith("audioread."))


def probe_audio_sample_rate(
    audio_path: str | os.PathLike[str],
    *,
    timeout_s: float = DEFAULT_FFPROBE_TIMEOUT_S,
) -> int | None:
    """Return the first audio stream's sample rate in Hz via ``ffprobe``, or None.

    Args:
        audio_path: Path to a local audio file.
        timeout_s: Subprocess timeout in seconds.
    """
    if not pathlib.Path(audio_path).is_file():
        return None
    path_str = _resolve_cli_path(audio_path)
    try:
        proc = subprocess_utils.run_hidden(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path_str,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=float(timeout_s),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in (proc.stdout or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            parsed = float(cleaned)
        except ValueError:
            continue
        if math.isfinite(parsed) and int(round(parsed)) > 0:
            return int(round(parsed))
    return None


def probe_audio_duration(
    audio_path: str | os.PathLike[str],
    *,
    timeout_s: float = DEFAULT_FFPROBE_TIMEOUT_S,
) -> float | None:
    """Return audio duration in seconds using ``soundfile`` with ``ffprobe`` fallback.

    Args:
        audio_path: Path to a local audio file.
        timeout_s: ``ffprobe`` subprocess timeout in seconds.
    """
    if not pathlib.Path(audio_path).is_file():
        return None
    path_str = _resolve_cli_path(audio_path)
    try:
        dur = float(sf.info(path_str).duration)
        if math.isfinite(dur) and dur > 0.0:
            return dur
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        pass

    try:
        proc = subprocess_utils.run_hidden(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                path_str,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=float(timeout_s),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    raw = (proc.stdout or "").strip()
    if not raw:
        return None
    try:
        dur = float(raw)
    except ValueError:
        return None
    return dur if math.isfinite(dur) and dur > 0.0 else None


def decode_audio_ffmpeg(
    audio_path: str | os.PathLike[str],
    *,
    sr: int | None = None,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
    timeout_s: float = DEFAULT_FFMPEG_TIMEOUT_S,
) -> tuple[np.ndarray, int]:
    """Decode any ``ffmpeg``-supported audio file to float32 PCM waveform.

    Used as a zero-dependency fallback on Python 3.13+ (where ``librosa`` no
    longer falls back to ``audioread``) for containers unsupported by
    ``libsndfile``, such as ``.m4a``/AAC/MP4 voice memos and WebM/Opus.

    Args:
        audio_path: Path to a local audio file.
        sr: Target sample rate in Hz, or ``None`` to preserve native rate.
        mono: When True, downmix to 1-D mono ``(N,)``; when False, decode
            stereo ``(2, N)`` (mono inputs are upmixed and >2-channel inputs
            are downmixed to 2 channels).
        offset: Non-negative start offset in seconds.
        duration: Optional non-negative duration limit in seconds.
        timeout_s: Subprocess timeout in seconds.

    Returns:
        Tuple ``(waveform, sample_rate)`` with finite ``float32`` waveform array.

    Raises:
        FileNotFoundError: If ``audio_path`` does not exist on disk.
        ValueError: If ``sr``, ``offset``, or ``duration`` is invalid.
        RuntimeError: If ``ffmpeg`` is missing, times out, or fails to decode.
    """
    path = pathlib.Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if sr is not None and int(sr) <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr!r}")
    offset_sec = float(offset)
    if not math.isfinite(offset_sec) or offset_sec < 0.0:
        raise ValueError(f"Offset must be finite and non-negative, got {offset!r}")
    dur_sec: float | None = None
    if duration is not None:
        dur_sec = float(duration)
        if not math.isfinite(dur_sec) or dur_sec < 0.0:
            raise ValueError(
                f"Duration must be finite and non-negative, got {duration!r}"
            )
    target_sr = (
        int(sr)
        if sr is not None
        else (probe_audio_sample_rate(path) or DEFAULT_FALLBACK_SR)
    )
    if dur_sec == 0.0:
        empty = (
            np.empty((0,), dtype=np.float32)
            if mono
            else np.empty((2, 0), dtype=np.float32)
        )
        return empty, target_sr
    resolved_str = _resolve_cli_path(path)
    channels = 1 if mono else 2
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
    ]
    if offset_sec > 0.0:
        cmd.extend(["-ss", _format_ffmpeg_seconds(offset_sec)])
    cmd.extend(
        [
            "-i",
            resolved_str,
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
        ]
    )
    if dur_sec is not None:
        cmd.extend(["-t", _format_ffmpeg_seconds(dur_sec)])
    cmd.extend(
        [
            "-ac",
            str(channels),
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
    )
    try:
        proc = subprocess_utils.run_hidden(
            cmd,
            capture_output=True,
            check=False,
            timeout=float(timeout_s),
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"ffmpeg is required to decode {path.suffix or 'this'} audio "
            "but was not found on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Timed out decoding audio {path.name!r} with ffmpeg after "
            f"{float(timeout_s):.0f}s."
        ) from exc

    if proc.returncode != 0:
        stderr_bytes = proc.stderr if isinstance(proc.stderr, bytes) else b""
        detail = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg failed to decode {path.name!r}: "
            f"{detail or f'exit code {proc.returncode}'}"
        )

    raw = proc.stdout if isinstance(proc.stdout, bytes) else b""
    frame_bytes = 4 * channels
    usable = (len(raw) // frame_bytes) * frame_bytes
    if usable == 0:
        empty = (
            np.empty((0,), dtype=np.float32)
            if mono
            else np.empty((2, 0), dtype=np.float32)
        )
        return empty, target_sr

    samples = np.frombuffer(raw[:usable], dtype="<f4").astype(np.float32, copy=True)
    if not bool(np.all(np.isfinite(samples))):
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
    if mono:
        return samples, target_sr
    return np.ascontiguousarray(samples.reshape(-1, channels).T), target_sr


def load_audio(
    audio_path: str | os.PathLike[str],
    *,
    sr: int | None = 22050,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load audio via ``librosa.load`` with automatic ``ffmpeg`` fallback.

    Args:
        audio_path: Path to a local audio file.
        sr: Target sample rate in Hz, or ``None`` for native rate.
        mono: When True, return 1-D mono ``(N,)``; when False, preserve native
            channels via ``librosa`` or decode stereo ``(2, N)`` when falling
            back to ``ffmpeg``.
        offset: Non-negative start offset in seconds.
        duration: Optional non-negative duration limit in seconds.

    Returns:
        Tuple ``(waveform, sample_rate)`` with ``float32`` waveform array.

    Raises:
        FileNotFoundError: If the real loader is called on a missing file.
    """
    path_str = os.fspath(audio_path)
    path = pathlib.Path(path_str)
    real_librosa = getattr(librosa.load, "__module__", "") == "librosa.core.audio"
    if real_librosa:
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not _is_native_libsndfile_readable(path_str, require_nonempty=False):
            return decode_audio_ffmpeg(
                path_str,
                sr=int(sr) if sr is not None else None,
                mono=mono,
                offset=offset,
                duration=duration,
            )
    try:
        if offset != 0.0:
            y, loaded_sr = librosa.load(
                path_str,
                sr=sr,
                mono=mono,
                offset=offset,
                duration=duration,
            )
        else:
            y, loaded_sr = librosa.load(
                path_str,
                sr=sr,
                mono=mono,
                duration=duration,
            )
        return np.asarray(y, dtype=np.float32), int(loaded_sr)
    except Exception as exc:
        if _is_audio_decode_error(exc) and path.is_file():
            return decode_audio_ffmpeg(
                path_str,
                sr=int(sr) if sr is not None else None,
                mono=mono,
                offset=offset,
                duration=duration,
            )
        raise


def transcode_to_wav_if_needed(
    audio_path: str | os.PathLike[str],
    dest_wav: str | os.PathLike[str],
    *,
    timeout_s: float = DEFAULT_FFMPEG_TIMEOUT_S,
) -> pathlib.Path:
    """Return ``audio_path`` if readable by ``libsndfile``, else transcode to WAV.

    Decodes containers such as ``.m4a``/AAC once into a fast PCM ``.wav`` file
    so multi-stage pipelines (Beat This!, SSL, HDemucs, pack art) all hit native
    ``libsndfile`` C I/O without re-invoking ``ffmpeg`` per stage.

    Args:
        audio_path: Source audio file path.
        dest_wav: Destination ``.wav`` path used only when transcoding is needed.
        timeout_s: ``ffmpeg`` subprocess timeout in seconds.

    Returns:
        ``pathlib.Path`` pointing to either ``audio_path`` or ``dest_wav``.

    Raises:
        FileNotFoundError: If ``audio_path`` does not exist on disk.
        ValueError: If ``dest_wav`` resolves to the same path as ``audio_path``.
        RuntimeError: If ``ffmpeg`` is missing, times out, or produces invalid output.
    """
    src = pathlib.Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")
    if _is_native_libsndfile_readable(os.fspath(src), require_nonempty=False):
        return src

    dest = pathlib.Path(dest_wav)
    if src.resolve() == dest.resolve():
        raise ValueError(
            f"Destination WAV path must differ from source audio path: {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        _resolve_cli_path(src),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "pcm_f32le",
        "-f",
        "wav",
        _resolve_cli_path(dest),
    ]
    try:
        proc = subprocess_utils.run_hidden(
            cmd,
            capture_output=True,
            check=False,
            timeout=float(timeout_s),
        )
    except FileNotFoundError as exc:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg is required to decode {src.suffix or 'this'} audio "
            "but was not found on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Timed out transcoding {src.name!r} with ffmpeg after "
            f"{float(timeout_s):.0f}s."
        ) from exc

    if proc.returncode != 0:
        dest.unlink(missing_ok=True)
        stderr_bytes = proc.stderr if isinstance(proc.stderr, bytes) else b""
        detail = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg failed to decode {src.name!r}: "
            f"{detail or f'exit code {proc.returncode}'}"
        )
    if not dest.is_file() or not _is_native_libsndfile_readable(
        os.fspath(dest), require_nonempty=True
    ):
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg produced an empty decoded audio file for {src.name!r}."
        )
    return dest


__all__ = [
    "DEFAULT_FALLBACK_SR",
    "DEFAULT_FFMPEG_TIMEOUT_S",
    "DEFAULT_FFPROBE_TIMEOUT_S",
    "decode_audio_ffmpeg",
    "load_audio",
    "probe_audio_duration",
    "probe_audio_sample_rate",
    "transcode_to_wav_if_needed",
]
