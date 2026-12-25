"""Audio-coupled reference-free musicality metrics and feature extraction."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import hashlib
import math
import os
import pathlib
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

from stepcovnet.core import disk_cache, subprocess_utils
from stepcovnet.stage2 import constants

__all__ = [
    "MusicalityAudioFeatures",
    "build_audio_features_from_spec",
    "compute_accent_and_hold_alignment",
    "compute_motif_k4_consistency",
    "compute_pitch_repeat_jack_lift",
    "extract_audio_features_for_musicality",
    "get_active_musicality_audio_cache",
    "get_active_musicality_audio_cache_dir",
    "musicality_audio_cache_scope",
    "rms_to_db",
]

_SOUNDFILE_EXTS: frozenset[str] = frozenset({".wav", ".ogg", ".flac"})
_FFMPEG_TIMEOUT_SEC: float = 30.0
_MAX_PHRASE_BUCKETS: int = 10_000
_MIN_HOLD_BODY_OFFSET_SEC: float = 0.05
_MUSICALITY_AUDIO_CACHE_VERSION: str = "v1"
_MUSICALITY_AUDIO_CACHE_SUBDIR: str = "musicality_audio"
_IS_ACTIVE_ROW_LUT: np.ndarray = np.asarray(
    [bool(np.any((row == 1) | (row == 2))) for row in constants.ARROW_TO_DIGITS],
    dtype=np.bool_,
)
_IS_ACTIVE_ROW_LUT.setflags(write=False)

_SINGLE_PANEL_LUT: np.ndarray = np.asarray(
    [
        int(np.flatnonzero((row == 1) | (row == 2))[0])
        if int(np.sum((row == 1) | (row == 2))) == 1
        else -1
        for row in constants.ARROW_TO_DIGITS
    ],
    dtype=np.int32,
)
_SINGLE_PANEL_LUT.setflags(write=False)


@dataclasses.dataclass(frozen=True)
class MusicalityAudioFeatures:
    """Precomputed song-level float32 audio curves shared across charts and seeds."""

    chroma: np.ndarray
    onset_z: np.ndarray
    rms_db: np.ndarray
    sr: int
    hop_length: int


_ACTIVE_MUSICALITY_AUDIO_CACHE: contextvars.ContextVar[
    dict[str, MusicalityAudioFeatures | None] | None
] = contextvars.ContextVar("_ACTIVE_MUSICALITY_AUDIO_CACHE", default=None)

_ACTIVE_MUSICALITY_AUDIO_CACHE_DIR: contextvars.ContextVar[pathlib.Path | None] = (
    contextvars.ContextVar("_ACTIVE_MUSICALITY_AUDIO_CACHE_DIR", default=None)
)


def get_active_musicality_audio_cache() -> (
    dict[str, MusicalityAudioFeatures | None] | None
):
    """Return the active scoped song-level musicality audio feature cache."""
    return _ACTIVE_MUSICALITY_AUDIO_CACHE.get()


def get_active_musicality_audio_cache_dir() -> pathlib.Path | None:
    """Return the active disk cache directory for song musicality audio features."""
    return _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.get()


@contextlib.contextmanager
def musicality_audio_cache_scope(
    *,
    cache_dir: str | pathlib.Path | None = None,
) -> collections.abc.Iterator[dict[str, MusicalityAudioFeatures | None]]:
    """Bind a per-scope song-level cache of :class:`MusicalityAudioFeatures`."""
    eff_dir = (
        pathlib.Path(cache_dir)
        if cache_dir is not None
        else _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.get()
    )
    cache: dict[str, MusicalityAudioFeatures | None] = {}
    token = _ACTIVE_MUSICALITY_AUDIO_CACHE.set(cache)
    dir_token = _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.set(eff_dir)
    try:
        yield cache
    finally:
        _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.reset(dir_token)
        _ACTIVE_MUSICALITY_AUDIO_CACHE.reset(token)


def _as_clipped_codes(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
) -> np.ndarray:
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    return np.clip(arr, 0, constants.N_ARROW_CLASSES - 1) if arr.size else arr


def _as_float_1d(values: np.ndarray | collections.abc.Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def rms_to_db(rms: np.ndarray) -> np.ndarray:
    """Convert a 1D linear RMS curve to peak-normalized relative dB."""
    arr = np.asarray(rms, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full_like(arr, np.nan)
    peak = float(np.max(finite))
    return 20.0 * np.log10(np.maximum(arr, 0.0) / (peak + 1e-10) + 1e-10)


def build_audio_features_from_spec(
    spec: np.ndarray,
    rms_db: np.ndarray | None,
    *,
    sr: int,
    hop_length: int,
    spec_pow: np.ndarray | None = None,
) -> MusicalityAudioFeatures:
    """Build float32 :class:`MusicalityAudioFeatures` from a precomputed STFT."""
    pow_mat = (
        np.asarray(spec_pow, dtype=np.float64)
        if spec_pow is not None
        else np.asarray(spec, dtype=np.float64) ** 2
    )
    rms_arr = (
        np.asarray(rms_db, dtype=np.float32).reshape(-1)
        if rms_db is not None
        else np.zeros(0, dtype=np.float32)
    )
    if (
        pow_mat.ndim != 2
        or pow_mat.shape[1] == 0
        or not bool(np.all(np.isfinite(pow_mat)))
    ):
        return MusicalityAudioFeatures(
            np.zeros((12, 0), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            rms_arr,
            int(sr),
            int(hop_length),
        )
    chroma = librosa.feature.chroma_stft(
        S=pow_mat, sr=int(sr), hop_length=int(hop_length)
    )
    onset_env = librosa.onset.onset_strength(
        S=librosa.power_to_db(pow_mat + 1e-10),
        sr=int(sr),
        hop_length=int(hop_length),
        center=False,
    )
    oe_ok = onset_env.size > 0 and bool(np.all(np.isfinite(onset_env)))
    oe_std = float(np.std(onset_env)) if oe_ok else 0.0
    onset_z = (
        (onset_env - float(np.mean(onset_env))) / oe_std
        if oe_std > 1e-8
        else np.zeros_like(onset_env)
    )
    return MusicalityAudioFeatures(
        np.asarray(chroma, dtype=np.float32),
        np.asarray(onset_z, dtype=np.float32),
        rms_arr,
        int(sr),
        int(hop_length),
    )


def _load_mono_audio(
    path: pathlib.Path, target_sr: int
) -> tuple[np.ndarray, int] | None:
    """Load mono float32 waveform via soundfile (or ffmpeg fallback for .m4a/.aac)."""
    try:
        data, sr_native = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        if path.suffix.lower() in _SOUNDFILE_EXTS:
            return None
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return None
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(int(target_sr)),
            "pipe:1",
        ]
        try:
            proc = subprocess_utils.run_hidden(
                cmd, capture_output=True, check=False, timeout=_FFMPEG_TIMEOUT_SEC
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0 or not proc.stdout or (len(proc.stdout) % 4) != 0:
            return None
        y_ff = np.frombuffer(proc.stdout, dtype="<f4").copy()
        return (
            (y_ff, int(target_sr))
            if y_ff.size and bool(np.all(np.isfinite(y_ff)))
            else None
        )

    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0 or int(sr_native) <= 0 or not bool(np.all(np.isfinite(arr))):
        return None
    mono: np.ndarray = (
        np.asarray(np.mean(arr, axis=1, dtype=np.float32), dtype=np.float32)
        if arr.ndim > 1
        else arr.reshape(-1)
    )
    sr_int = int(sr_native)
    if sr_int != int(target_sr):
        mono = librosa.resample(mono, orig_sr=sr_int, target_sr=int(target_sr))
        sr_int = int(target_sr)
    return (
        (np.asarray(mono, dtype=np.float32), sr_int)
        if bool(np.all(np.isfinite(mono)))
        else None
    )


def _musicality_audio_cache_path(
    path: pathlib.Path,
    cache_dir: str | pathlib.Path,
    *,
    sr: int,
    hop_length: int,
) -> pathlib.Path | None:
    """Return deterministic versioned cache ``.npz`` path for ``path``."""
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return None
    key_raw = (
        f"{_MUSICALITY_AUDIO_CACHE_VERSION}|{resolved}|"
        f"{st.st_size}|{st.st_mtime_ns}|{int(sr)}|{int(hop_length)}"
    )
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    return pathlib.Path(cache_dir) / _MUSICALITY_AUDIO_CACHE_SUBDIR / f"{digest}.npz"


def _load_cached_musicality_audio(
    cache_path: pathlib.Path,
    *,
    sr: int,
    hop_length: int,
) -> MusicalityAudioFeatures | None:
    """Load validated :class:`MusicalityAudioFeatures` from disk cache, or ``None``."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as npz:
            chroma = np.asarray(npz["chroma"], dtype=np.float32)
            onset_z = np.asarray(npz["onset_z"], dtype=np.float32)
            rms_db = np.asarray(npz["rms_db"], dtype=np.float32)
            meta = np.asarray(npz["meta"], dtype=np.int64).reshape(-1)
    except Exception:
        return None
    if (
        meta.size != 2
        or int(meta[0]) != int(sr)
        or int(meta[1]) != int(hop_length)
        or chroma.ndim != 2
        or chroma.shape[0] != 12
        or onset_z.ndim != 1
        or rms_db.ndim != 1
    ):
        return None
    disk_cache.touch_cache_hit(cache_path)
    return MusicalityAudioFeatures(
        chroma=chroma,
        onset_z=onset_z,
        rms_db=rms_db,
        sr=int(sr),
        hop_length=int(hop_length),
    )


def _save_cached_musicality_audio(
    cache_path: pathlib.Path,
    feats: MusicalityAudioFeatures,
) -> None:
    """Atomically write ``feats`` to ``cache_path``; ignore read-only FS errors."""
    tmp_path: pathlib.Path | None = None
    fd: int | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(cache_path.parent),
            prefix=f".{cache_path.stem}.",
            suffix=".tmp.npz",
        )
        tmp_path = pathlib.Path(tmp_name)
        with os.fdopen(fd, "wb") as handle:
            fd = None
            np.savez(
                handle,
                chroma=np.asarray(feats.chroma, dtype=np.float32),
                onset_z=np.asarray(feats.onset_z, dtype=np.float32),
                rms_db=np.asarray(feats.rms_db, dtype=np.float32),
                meta=np.asarray([int(feats.sr), int(feats.hop_length)], dtype=np.int64),
            )
        tmp_path.replace(cache_path)
        tmp_path = None
        disk_cache.enforce_disk_cache_budget(
            cache_path.parent,
            max_bytes=disk_cache.resolve_cache_max_bytes(
                disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
                disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
            ),
            suffixes=(".npz",),
            protected_filenames=(cache_path,),
        )
    except OSError:
        pass
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def extract_audio_features_for_musicality(
    audio_path: str | pathlib.Path | None,
    *,
    sr: int = 22050,
    hop_length: int = 220,
    cache_dir: str | pathlib.Path | None = None,
) -> MusicalityAudioFeatures | None:
    """Load an audio file once and extract reusable musicality feature curves."""
    if audio_path is None or sr <= 0 or hop_length <= 0:
        return None
    path = pathlib.Path(audio_path)
    if not path.is_file():
        return None
    cache_path: pathlib.Path | None = None
    if cache_dir is not None:
        cache_path = _musicality_audio_cache_path(
            path, cache_dir, sr=int(sr), hop_length=int(hop_length)
        )
        if cache_path is not None:
            cached = _load_cached_musicality_audio(
                cache_path, sr=int(sr), hop_length=int(hop_length)
            )
            if cached is not None:
                return cached
    loaded = _load_mono_audio(path, int(sr))
    if loaded is None:
        return None
    y, sr_int = loaded
    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=int(hop_length)))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=int(hop_length))[0]
    feats = build_audio_features_from_spec(
        spec, rms_to_db(rms), sr=sr_int, hop_length=int(hop_length)
    )
    if cache_path is not None:
        _save_cached_musicality_audio(cache_path, feats)
    return feats


def _chroma_prefix_sums(
    chroma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build float64 chroma prefix sums and non-finite frame counts along time."""
    ch64 = np.asarray(chroma, dtype=np.float64)
    n_bins, n_frames = int(ch64.shape[0]), int(ch64.shape[1])
    finite_cols = np.all(np.isfinite(ch64), axis=0)
    ch_clean = np.where(finite_cols[None, :], ch64, 0.0)
    csum = np.zeros((n_bins, n_frames + 1), dtype=np.float64)
    np.cumsum(ch_clean, axis=1, out=csum[:, 1:])
    bad_csum = np.zeros((n_frames + 1,), dtype=np.int64)
    np.cumsum((~finite_cols).astype(np.int64), out=bad_csum[1:])
    return csum, bad_csum


def compute_pitch_repeat_jack_lift(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    chroma: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    min_dt_sec: float = 0.14,
    max_dt_sec: float = 0.45,
    same_pitch_sim: float = 0.92,
    min_pairs: int = 5,
) -> tuple[float | None, float | None, float | None]:
    """Compute same-pitch vs. diff-pitch single-panel repeat rates and lift.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        times_sec: 1D timestamps in seconds aligned with ``arrow_codes``.
        chroma: 2D chroma feature matrix shaped ``(12, n_frames)``.
        sr: Audio sample rate in Hz.
        hop_length: STFT hop length in samples.
        min_dt_sec: Minimum inter-step interval in seconds.
        max_dt_sec: Maximum inter-step interval in seconds.
        same_pitch_sim: Cosine similarity threshold defining repeated pitch.
        min_pairs: Minimum pairs per bucket required for a non-None rate.

    Returns:
        Tuple ``(same_pitch_jack_rate, diff_pitch_jack_rate, pitch_repeat_jack_lift)``.

    Raises:
        ValueError: If ``arrow_codes`` and ``times_sec`` lengths differ.
    """
    codes = _as_clipped_codes(arrow_codes)
    times = _as_float_1d(times_sec)
    if codes.size != times.size:
        raise ValueError(
            f"arrow_codes ({codes.size}) and times_sec ({times.size}) length mismatch"
        )
    if (
        codes.size < 2
        or chroma.ndim != 2
        or chroma.shape[1] == 0
        or sr <= 0
        or hop_length <= 0
    ):
        return None, None, None

    n_frames = int(chroma.shape[1])
    fps = float(sr) / float(hop_length)
    audio_dur = float(n_frames - 1) / fps

    active_mask = _IS_ACTIVE_ROW_LUT[codes] & np.isfinite(times)
    if int(np.sum(active_mask)) < 2:
        return None, None, None
    codes, times = codes[active_mask], times[active_mask]
    if bool(np.any(times[1:] < times[:-1])):
        order = np.argsort(times, kind="stable")
        codes, times = codes[order], times[order]

    in_bounds = (times >= 0.0) & (times <= audio_dur)
    safe_times = np.where(in_bounds, times, 0.0)
    csum, bad_csum = _chroma_prefix_sums(chroma)
    f0 = np.clip(np.rint(safe_times * fps).astype(np.int64), 0, n_frames - 1)
    f1 = np.clip(np.rint((safe_times + 0.08) * fps).astype(np.int64), f0 + 1, n_frames)
    win_ok = in_bounds & ((bad_csum[f1] - bad_csum[f0]) == 0)
    vecs = (csum[:, f1] - csum[:, f0]).T / (f1 - f0).astype(np.float64)[:, None]
    norms = np.linalg.norm(vecs, axis=1)
    has_chroma = win_ok & (norms > 1e-8)
    safe_norms = np.where(has_chroma, norms, 1.0)
    step_chroma = np.where(has_chroma[:, None], vecs / safe_norms[:, None], 0.0)

    panels = _SINGLE_PANEL_LUT[codes]
    dt = np.diff(safe_times)
    valid_pair = (
        has_chroma[:-1]
        & has_chroma[1:]
        & (panels[:-1] >= 0)
        & (panels[1:] >= 0)
        & (dt >= min_dt_sec)
        & (dt <= max_dt_sec)
    )
    sims = np.sum(step_chroma[1:] * step_chroma[:-1], axis=1)
    same_panel = panels[1:] == panels[:-1]
    sp_mask = valid_pair & (sims >= same_pitch_sim)
    dp_mask = valid_pair & (sims < same_pitch_sim)
    sp_tot = int(np.sum(sp_mask))
    sp_hit = int(np.sum(sp_mask & same_panel))
    dp_tot = int(np.sum(dp_mask))
    dp_hit = int(np.sum(dp_mask & same_panel))

    sp_rate = (float(sp_hit) / float(sp_tot)) if sp_tot >= min_pairs else None
    dp_rate = (float(dp_hit) / float(dp_tot)) if dp_tot >= min_pairs else None
    lift = (
        float(sp_rate - dp_rate)
        if sp_rate is not None and dp_rate is not None
        else None
    )
    return sp_rate, dp_rate, lift


def _match_phrase_beats_k4(
    bi: np.ndarray,
    ci: np.ndarray,
    bj: np.ndarray,
    cj: np.ndarray,
    beat_tol: float,
    *,
    bi_list: list[float] | None = None,
    bj_list: list[float] | None = None,
) -> float:
    """Match sorted beat offsets between two phrases via searchsorted and score K4."""
    n_j = int(bj.size)
    if int(bi.size) < 4 or n_j < 4:
        return 0.0
    pos = np.searchsorted(bj, bi)
    b_i_seq = bi_list if bi_list is not None else bi.tolist()
    b_j_seq = bj_list if bj_list is not None else bj.tolist()
    used_j: set[int] = set()
    mi_idx: list[int] = []
    mj_idx: list[int] = []
    for ii, (b_val, p_ins) in enumerate(zip(b_i_seq, pos.tolist(), strict=True)):
        best_j = -1
        best_diff = beat_tol + 1.0
        c_left = p_ins - 1
        while c_left >= 0 and c_left in used_j:
            c_left -= 1
        if c_left >= 0:
            diff_l = abs(b_j_seq[c_left] - b_val)
            if diff_l <= beat_tol:
                # Break ties on equal beat offsets to the leftmost unused index.
                b_l = b_j_seq[c_left]
                probe = c_left - 1
                while probe >= 0 and b_j_seq[probe] == b_l:
                    if probe not in used_j:
                        c_left = probe
                    probe -= 1
                best_diff = diff_l
                best_j = c_left
        c_right = p_ins
        while c_right < n_j and c_right in used_j:
            c_right += 1
        if c_right < n_j:
            diff_r = abs(b_j_seq[c_right] - b_val)
            if diff_r <= beat_tol and diff_r < best_diff:
                best_j = c_right
        if best_j >= 0:
            used_j.add(best_j)
            mi_idx.append(ii)
            mj_idx.append(best_j)
    if len(mi_idx) < 4:
        return 0.0
    mp, mq = ci[mi_idx], cj[mj_idx]
    return float(np.max(np.mean(constants.MIRROR_TABLES[:, mp] == mq[None, :], axis=1)))


def compute_motif_k4_consistency(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    beats: np.ndarray | collections.abc.Sequence[float],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    chroma: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    phrase_beats: float = 8.0,
    min_phrase_notes: int = 6,
    high_sim: float = 0.88,
    low_sim: float = 0.72,
    beat_tol: float = 0.125,
) -> tuple[float | None, float | None]:
    """Compute Klein-4-invariant choreography match across repeated audio phrases.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        beats: 1D beat positions aligned with ``arrow_codes`` (supports negative lead-ins).
        times_sec: 1D timestamps in seconds aligned with ``arrow_codes``.
        chroma: 2D chroma feature matrix shaped ``(12, n_frames)``.
        sr: Audio sample rate in Hz.
        hop_length: STFT hop length in samples.
        phrase_beats: Structural phrase length in beats (default 8 = 2 bars).
        min_phrase_notes: Minimum active notes required per phrase.
        high_sim: Audio cosine similarity threshold for repeated phrases.
        low_sim: Audio cosine similarity ceiling for control phrases.
        beat_tol: Beat-offset tolerance for matching steps within two phrases.

    Returns:
        Tuple ``(motif_k4_similarity, motif_k4_lift)``.

    Raises:
        ValueError: If ``arrow_codes``, ``beats``, and ``times_sec`` lengths differ.
    """
    codes, b_arr, t_arr = (
        _as_clipped_codes(arrow_codes),
        _as_float_1d(beats),
        _as_float_1d(times_sec),
    )
    if not (codes.size == b_arr.size == t_arr.size):
        raise ValueError(
            f"arrow_codes ({codes.size}), beats ({b_arr.size}), and "
            f"times_sec ({t_arr.size}) length mismatch"
        )
    if (
        codes.size < min_phrase_notes * 2
        or chroma.ndim != 2
        or chroma.shape[1] == 0
        or sr <= 0
        or hop_length <= 0
        or not math.isfinite(phrase_beats)
        or phrase_beats <= 0.0
    ):
        return None, None

    valid_mask = _IS_ACTIVE_ROW_LUT[codes] & np.isfinite(b_arr) & np.isfinite(t_arr)
    if int(np.sum(valid_mask)) < min_phrase_notes * 2:
        return None, None
    codes, b_arr, t_arr = codes[valid_mask], b_arr[valid_mask], t_arr[valid_mask]
    order = np.lexsort((t_arr, b_arr))
    codes, b_arr, t_arr = codes[order], b_arr[order], t_arr[order]

    n_frames = int(chroma.shape[1])
    fps = float(sr) / float(hop_length)
    audio_dur = float(n_frames - 1) / fps

    pb = float(phrase_beats)
    b0_q = float(b_arr[0]) / pb
    if not math.isfinite(b0_q):
        return None, None
    b_base = math.floor(b0_q) * pb
    span = float(b_arr[-1]) - b_base
    n_ph_f = span / pb if (math.isfinite(span) and span >= 0.0) else float("inf")
    if not math.isfinite(n_ph_f) or n_ph_f >= float(_MAX_PHRASE_BUCKETS):
        return None, None
    n_phrases = int(math.floor(n_ph_f)) + 1
    if n_phrases < 3 or n_phrases > _MAX_PHRASE_BUCKETS:
        return None, None

    ph_indices: list[int] = []
    ph_vecs: list[np.ndarray] = []
    ph_notes: list[tuple[np.ndarray, np.ndarray, list[float]]] = []
    csum, bad_csum = _chroma_prefix_sums(chroma)
    edges_b = b_base + np.arange(n_phrases + 1, dtype=np.float64) * pb
    starts = np.searchsorted(b_arr, edges_b[:-1], side="left")
    ends = np.searchsorted(b_arr, edges_b[1:], side="left")
    for p_idx in range(n_phrases):
        s0, s1 = int(starts[p_idx]), int(ends[p_idx])
        if (s1 - s0) < min_phrase_notes:
            continue
        b0 = float(edges_b[p_idx])
        ts = t_arr[s0:s1]
        t0, t1 = float(np.min(ts)), float(np.max(ts))
        if t0 < 0.0 or t1 > audio_dur or t1 <= t0 + 0.5:
            continue
        edges = np.linspace(t0, t1, 17)
        f0 = np.clip(np.rint(edges[:-1] * fps).astype(np.int64), 0, n_frames - 1)
        f1 = np.clip(np.rint(edges[1:] * fps).astype(np.int64), f0 + 1, n_frames)
        if bool(np.any(bad_csum[f1] > bad_csum[f0])):
            continue
        slices = (csum[:, f1] - csum[:, f0]) / (f1 - f0).astype(np.float64)[None, :]
        vec = slices.T.reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            continue
        rel_b = b_arr[s0:s1] - b0
        ph_indices.append(p_idx)
        ph_vecs.append(vec / norm)
        ph_notes.append((rel_b, codes[s0:s1], rel_b.tolist()))

    if len(ph_vecs) < 2:
        return None, None

    v_mat = np.stack(ph_vecs, axis=0)
    sim_mat = v_mat @ v_mat.T
    idx_arr = np.asarray(ph_indices, dtype=np.int64)
    lag_ok = (idx_arr[None, :] - idx_arr[:, None]) >= 2
    hi_pairs = np.argwhere(lag_ok & (sim_mat >= high_sim))
    lo_pairs = np.argwhere(lag_ok & (sim_mat < low_sim))

    hi_k4 = [
        _match_phrase_beats_k4(
            ph_notes[i][0],
            ph_notes[i][1],
            ph_notes[j][0],
            ph_notes[j][1],
            beat_tol,
            bi_list=ph_notes[i][2],
            bj_list=ph_notes[j][2],
        )
        for i, j in hi_pairs.tolist()
    ]
    lo_k4 = [
        _match_phrase_beats_k4(
            ph_notes[i][0],
            ph_notes[i][1],
            ph_notes[j][0],
            ph_notes[j][1],
            beat_tol,
            bi_list=ph_notes[i][2],
            bj_list=ph_notes[j][2],
        )
        for i, j in lo_pairs.tolist()
    ]

    hi_mean = float(np.mean(hi_k4)) if hi_k4 else None
    lift = (
        float(hi_mean - float(np.mean(lo_k4)))
        if (hi_mean is not None and lo_k4)
        else None
    )
    return hi_mean, lift


def compute_accent_and_hold_alignment(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    hold_spans: collections.abc.Sequence[tuple[float, float]],
    onset_z: np.ndarray,
    rms_db: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    min_jumps: int = 3,
    min_taps: int = 10,
    min_holds: int = 3,
    min_hold_sec: float = 0.25,
) -> tuple[float | None, float | None]:
    """Compute jump spectral-flux accent lift and hold RMS dB sustain contrast.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        times_sec: 1D timestamps in seconds aligned with ``arrow_codes``.
        hold_spans: Sequence of ``(start_sec, end_sec)`` completed hold spans.
        onset_z: Standardized 1D spectral-flux onset strength curve.
        rms_db: Relative RMS loudness curve in dB aligned with ``hop_length``.
        sr: Audio sample rate in Hz.
        hop_length: STFT/RMS hop length in samples.
        min_jumps: Minimum jumps required for ``jump_accent_lift``.
        min_taps: Minimum plain taps required for ``jump_accent_lift``.
        min_holds: Minimum qualifying holds required for ``hold_sustain_db``.
        min_hold_sec: Minimum hold duration in seconds.

    Returns:
        Tuple ``(jump_accent_lift, hold_sustain_db)``.

    Raises:
        ValueError: If ``arrow_codes`` and ``times_sec`` lengths differ.
    """
    codes = _as_clipped_codes(arrow_codes)
    times = _as_float_1d(times_sec)
    if codes.size != times.size:
        raise ValueError(
            f"arrow_codes ({codes.size}) and times_sec ({times.size}) length mismatch"
        )
    if sr <= 0 or hop_length <= 0:
        return None, None
    fps = float(sr) / float(hop_length)
    oz_1d = np.asarray(onset_z, dtype=np.float64).reshape(-1)
    rms_1d = np.asarray(rms_db, dtype=np.float64).reshape(-1)

    jump_lift: float | None = None
    if codes.size > 0 and oz_1d.size > 0:
        is_jump = constants.IS_JUMP_CLASS
        is_hs = constants.IS_HOLD_START_CLASS
        n_oz = int(oz_1d.size)
        oz_dur = float(n_oz - 1) / fps
        ok_t = (
            np.isfinite(times)
            & (times >= 0.0)
            & (times <= oz_dur)
            & _IS_ACTIVE_ROW_LUT[codes]
        )
        c_ok, t_ok = codes[ok_t], times[ok_t]
        jmp_mask = is_jump[c_ok]
        tap_mask = (~jmp_mask) & (_SINGLE_PANEL_LUT[c_ok] >= 0) & (~is_hs[c_ok])
        keep = jmp_mask | tap_mask
        if bool(np.any(keep)):
            t_k, is_j_k = t_ok[keep], jmp_mask[keep]
            f0 = np.clip(np.rint((t_k - 0.03) * fps).astype(np.int64), 0, n_oz - 1)
            f1 = np.clip(np.rint((t_k + 0.03) * fps).astype(np.int64), f0 + 1, n_oz)
            bad_oz = np.zeros((n_oz + 1,), dtype=np.int64)
            np.cumsum((~np.isfinite(oz_1d)).astype(np.int64), out=bad_oz[1:])
            fin_win = (bad_oz[f1] - bad_oz[f0]) == 0
            if bool(np.any(fin_win)):
                f0, f1, is_j_k = f0[fin_win], f1[fin_win], is_j_k[fin_win]
                max_w = int(np.max(f1 - f0))
                offsets = np.arange(max_w, dtype=np.int64)[None, :]
                idx_mat = np.minimum(f0[:, None] + offsets, f1[:, None] - 1)
                oz_safe = np.where(np.isfinite(oz_1d), oz_1d, -np.inf)
                z_vals = np.max(oz_safe[idx_mat], axis=1)
                n_j = int(np.sum(is_j_k))
                n_t = int(z_vals.size) - n_j
                if n_j >= min_jumps and n_t >= min_taps:
                    jump_lift = float(
                        np.mean(z_vals[is_j_k]) - np.mean(z_vals[~is_j_k])
                    )

    hold_sustain: float | None = None
    min_h = float(min_hold_sec) if math.isfinite(min_hold_sec) else 0.0
    eff_min_hold = max(min_h, _MIN_HOLD_BODY_OFFSET_SEC + 0.01)
    if rms_1d.size > 0 and hold_spans:
        n_rms = int(rms_1d.size)
        rms_dur = float(n_rms - 1) / fps
        spans_arr = np.asarray(hold_spans, dtype=np.float64).reshape(-1, 2)
        s_vals, e_vals = spans_arr[:, 0], spans_arr[:, 1]
        in_rng = (
            np.isfinite(s_vals)
            & np.isfinite(e_vals)
            & (s_vals >= 0.0)
            & (s_vals <= e_vals)
            & (e_vals < (rms_dur - 0.05))
        )
        safe_s = np.where(in_rng, s_vals, 0.0)
        safe_e = np.where(in_rng, e_vals, 0.0)
        ok_h = in_rng & ((safe_e - safe_s) >= eff_min_hold)
        if bool(np.any(ok_h)):
            sv, ev = s_vals[ok_h], e_vals[ok_h]
            a0 = np.clip(
                np.rint((sv + _MIN_HOLD_BODY_OFFSET_SEC) * fps).astype(np.int64),
                0,
                n_rms - 1,
            )
            a1 = np.clip(np.rint(ev * fps).astype(np.int64), a0 + 1, n_rms)
            b0 = np.clip(
                np.rint((ev + _MIN_HOLD_BODY_OFFSET_SEC) * fps).astype(np.int64),
                0,
                n_rms - 1,
            )
            b1 = np.clip(
                np.rint(np.minimum(rms_dur, ev + 0.25) * fps).astype(np.int64),
                b0 + 1,
                n_rms,
            )
            fin_rms = np.isfinite(rms_1d)
            rms_csum = np.zeros((n_rms + 1,), dtype=np.float64)
            np.cumsum(np.where(fin_rms, rms_1d, 0.0), out=rms_csum[1:])
            bad_rms = np.zeros((n_rms + 1,), dtype=np.int64)
            np.cumsum((~fin_rms).astype(np.int64), out=bad_rms[1:])
            fin_h = ((bad_rms[a1] - bad_rms[a0]) == 0) & (
                (bad_rms[b1] - bad_rms[b0]) == 0
            )
            if int(np.sum(fin_h)) >= min_holds:
                a0, a1, b0, b1 = a0[fin_h], a1[fin_h], b0[fin_h], b1[fin_h]
                body_m = (rms_csum[a1] - rms_csum[a0]) / (a1 - a0).astype(np.float64)
                post_m = (rms_csum[b1] - rms_csum[b0]) / (b1 - b0).astype(np.float64)
                hold_sustain = float(np.mean(body_m - post_m))

    return jump_lift, hold_sustain
