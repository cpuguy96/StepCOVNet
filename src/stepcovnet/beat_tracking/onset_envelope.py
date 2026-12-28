"""Attack onset envelopes, RMS silence filtering, and preview BPM estimation."""

from __future__ import annotations

import pathlib
import threading

import librosa
import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.core import constants

_ATTACK_STFT_LOCK = threading.Lock()


_ATTACK_MEL_FB_CACHE: dict[tuple[int, int, int, str], torch.Tensor] = {}


_ATTACK_WINDOW_CACHE: dict[tuple[int, str], torch.Tensor] = {}

DEFAULT_SAMPLE_LENGTH_SEC: float = 15.0
SAMPLE_MIN_BAR_ALIGNED_SEC: float = 12.0
SAMPLE_MAX_BAR_ALIGNED_SEC: float = 20.0
SAMPLE_BEATS_PER_BAR: int = 4
SAMPLE_PRIMARY_BAR_COUNTS: tuple[int, ...] = (8, 16)
SAMPLE_FALLBACK_BAR_COUNTS: tuple[int, ...] = (4, 32)
SAMPLE_ANCHOR_MATCH_TOL_SEC: float = 0.05
SAMPLE_START_SNAP_MAX_SEC: float = 4.0


def centered_rms_envelope(
    y_arr: np.ndarray,
    *,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """Compute exact centered RMS envelope matching ``librosa.feature.rms``."""
    fl = int(frame_length)
    hl = int(hop_length)
    pad = fl // 2
    y_sq = np.square(y_arr, dtype=np.float64)
    y_pad = np.pad(y_sq, (pad, pad), mode="constant")
    if y_pad.size < fl:
        return np.zeros(0, dtype=np.float64)
    cs = np.empty(y_pad.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y_pad, out=cs[1:])
    starts = np.arange(0, y_pad.size - fl + 1, hl, dtype=np.int64)
    return np.sqrt(np.maximum(0.0, (cs[starts + fl] - cs[starts]) / float(fl))).astype(
        np.float64
    )


def attack_mel_tensors(
    sr: int,
    n_fft: int,
    n_mels: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(mel_basis, hann_window)`` tensors on ``device``."""
    dev_key = str(device)
    fb_key = (int(sr), int(n_fft), int(n_mels), dev_key)
    win_key = (int(n_fft), dev_key)
    with _ATTACK_STFT_LOCK:
        fb = _ATTACK_MEL_FB_CACHE.get(fb_key)
        if fb is None:
            mel_np = librosa.filters.mel(
                sr=int(sr), n_fft=int(n_fft), n_mels=int(n_mels)
            )
            fb = torch.from_numpy(np.asarray(mel_np, dtype=np.float32)).to(device)
            _ATTACK_MEL_FB_CACHE[fb_key] = fb
        win = _ATTACK_WINDOW_CACHE.get(win_key)
        if win is None:
            win = torch.hann_window(
                int(n_fft), periodic=True, dtype=torch.float32, device=device
            )
            _ATTACK_WINDOW_CACHE[win_key] = win
        return fb, win


def compute_attack_onset_envelope(
    y: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a zero-lag short-window attack-onset envelope and its timestamps.

    Combines a short-window causal log-RMS attack jump (for percussive kicks and
    snares) with short-window centered log-mel spectral flux (for tonal/melodic
    attacks without large broadband RMS jumps). Unlike default
    ``librosa.onset.onset_strength`` (``n_fft=2048`` backward diff), this peaks
    within ~1–2 ms of the physical waveform transient leading edge.

    Args:
        y: Mono 1D audio waveform.
        sr: Sample rate in Hz.

    Returns:
        Tuple ``(envelope, env_times_sec)`` on a ~1.5 ms frame grid.
    """
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size < 256:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    rms_hop = 64
    rms = centered_rms_envelope(y_arr, frame_length=256, hop_length=rms_hop)
    n_rms = int(rms.size)

    log_rms = np.log(rms + 1e-4)
    k = 4  # ~5.8 ms pre/post comparison window at 44.1 kHz
    pad = np.pad(log_rms, (k, k), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(pad)])
    pre = (cs[k : k + n_rms] - cs[:n_rms]) / float(k)
    post = (cs[2 * k : 2 * k + n_rms] - cs[k : k + n_rms]) / float(k)
    e_rms = np.maximum(0.0, post - pre)
    t_rms = librosa.frames_to_time(np.arange(n_rms), sr=sr, hop_length=rms_hop)

    env = np.zeros(n_rms, dtype=np.float64)
    rms_std = float(np.std(e_rms))
    if rms_std > 1e-12:
        env += 0.5 * (e_rms / rms_std)

    mel_hop = 128
    if y_arr.size >= 512:
        stft_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fb_t, win_t = attack_mel_tensors(int(sr), 512, 64, stft_dev)
        with torch.inference_mode():
            y_t = torch.from_numpy(np.ascontiguousarray(y_arr, dtype=np.float32)).to(
                stft_dev
            )
            spec_mag = torch.stft(
                y_t,
                n_fft=512,
                hop_length=mel_hop,
                win_length=512,
                window=win_t,
                center=True,
                pad_mode="constant",
                return_complex=True,
            ).abs()
            mel_t = torch.matmul(fb_t, spec_mag)
            log_mel = torch.log1p(10.0 * mel_t.double())
            e_mel = (
                torch.clamp(log_mel[:, 2:] - log_mel[:, :-2], min=0.0)
                .mean(dim=0)
                .cpu()
                .numpy()
            )
        t_mel = librosa.frames_to_time(
            np.arange(1, 1 + e_mel.size), sr=sr, hop_length=mel_hop
        )
        e_mel_interp = np.interp(t_rms, t_mel, e_mel)
        mel_std = float(np.std(e_mel_interp))
        if mel_std > 1e-12:
            env += 0.5 * (e_mel_interp / mel_std)

    return env, t_rms


def load_audio_rms_envelope(
    audio_path: str,
    *,
    sr: int = 22050,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute mono RMS energy envelope and 95th-percentile reference level.

    Args:
        audio_path: Audio file path (returns ``None`` when absent on disk).
        sr: Target analysis sample rate in Hz.
        frame_length: STFT/RMS window size in samples.
        hop_length: RMS hop size in samples.

    Returns:
        Tuple ``(rms, times_sec, ref_rms)`` or ``None`` if unavailable/empty.
    """
    if not audio_path or not pathlib.Path(audio_path).is_file():
        return None
    try:
        y, loaded_sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=int(sr))
    except Exception:  # noqa: BLE001
        return None
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size == 0 or not np.any(np.abs(y_arr) > 0.0):
        return None
    rms = centered_rms_envelope(
        y_arr, frame_length=int(frame_length), hop_length=int(hop_length)
    )
    t_rms = librosa.frames_to_time(
        np.arange(rms.size), sr=int(loaded_sr), hop_length=int(hop_length)
    ).astype(np.float64)
    ref_rms = float(np.percentile(rms, 95))
    return rms, t_rms, ref_rms


def audible_mask_for_times(
    times_sec: np.ndarray,
    rms_env: tuple[np.ndarray, np.ndarray, float],
    *,
    half_window_sec: float = beat_grid_mod.DEFAULT_SILENCE_WINDOW_SEC,
    min_rel_db: float = beat_grid_mod.DEFAULT_SILENCE_REL_DB,
    min_abs_db: float | None = beat_grid_mod.DEFAULT_SILENCE_ABS_DB,
) -> np.ndarray:
    """Return boolean mask marking timestamps inside audible music regions.

    When ``min_abs_db`` is provided, a timestamp is marked silent only when its
    local peak RMS (within ``±half_window_sec``) falls below **both**
    ``min_rel_db`` relative to the song's 95th-percentile RMS and
    ``min_abs_db`` dBFS. When ``min_abs_db`` is ``None``, enforces pure relative
    loudness ``rel_db >= min_rel_db`` without an absolute dBFS bypass.

    Args:
        times_sec: 1D array of query timestamps in seconds.
        rms_env: Output tuple ``(rms, t_rms, ref_rms)`` from
            :func:`load_audio_rms_envelope`.
        half_window_sec: Half-width of local energy window around each timestamp.
        min_rel_db: Relative loudness floor in dB below 95th-percentile RMS.
        min_abs_db: Optional absolute loudness floor in dBFS (``None`` disables
            the absolute bypass so relative gating applies on loud tracks).

    Returns:
        Boolean array matching ``times_sec.shape`` (``True`` = audible).
    """
    t_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if t_arr.size == 0:
        return np.zeros(0, dtype=bool)
    rms, t_rms, ref_rms = rms_env
    if rms.size == 0 or t_rms.size == 0:
        return np.ones(t_arr.shape, dtype=bool)
    half_w = max(0.0, float(half_window_sec))
    lo_idx = np.searchsorted(t_rms, t_arr - half_w, side="left")
    hi_idx = np.searchsorted(t_rms, t_arr + half_w, side="right")
    local_max = np.zeros(t_arr.shape, dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(lo_idx, hi_idx, strict=True)):
        if hi > lo:
            local_max[i] = float(np.max(rms[int(lo) : int(hi)]))
    rel_db = 20.0 * np.log10((local_max + 1e-12) / (float(ref_rms) + 1e-12))
    if min_abs_db is None:
        return rel_db >= float(min_rel_db)
    abs_db = 20.0 * np.log10(local_max + 1e-12)
    return (rel_db >= float(min_rel_db)) | (abs_db >= float(min_abs_db))


def filter_silent_onsets(
    onset_times: np.ndarray,
    audio_path: str,
    *,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None,
    half_window_sec: float = beat_grid_mod.DEFAULT_SILENCE_WINDOW_SEC,
    min_rel_db: float = beat_grid_mod.DEFAULT_SILENCE_REL_DB,
    min_abs_db: float | None = beat_grid_mod.DEFAULT_SILENCE_ABS_DB,
) -> np.ndarray:
    """Drop decoded onsets falling inside extended digital silence or quiet gaps.

    Args:
        onset_times: Sorted 1D float64 array of predicted onset timestamps.
        audio_path: Path to source audio file (no-op if file is absent).
        rms_env: Optional precomputed RMS envelope tuple.
        half_window_sec: Local energy window half-width in seconds.
        min_rel_db: Relative loudness threshold below track 95th percentile.
        min_abs_db: Optional absolute loudness threshold in dBFS (``None`` enforces
            pure relative gating via ``min_rel_db``).

    Returns:
        Filtered float64 onset timestamps (or ``onset_times`` unchanged if
        filtering would remove every onset or audio cannot be inspected).
    """
    times = np.asarray(onset_times, dtype=np.float64).reshape(-1)
    if times.size == 0:
        return times
    env = rms_env if rms_env is not None else load_audio_rms_envelope(audio_path)
    if env is None:
        return times
    audible = audible_mask_for_times(
        times,
        env,
        half_window_sec=half_window_sec,
        min_rel_db=min_rel_db,
        min_abs_db=min_abs_db,
    )
    if np.all(audible):
        return times
    kept = times[audible]
    return kept if kept.size > 0 else times


def compute_highband_onset_envelope(
    y: np.ndarray,
    sr: int,
    *,
    min_hz: float = 2000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered log-STFT attack flux above ``min_hz`` for backbeat checks."""
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size < 512 or int(sr) <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    stft_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _fb_t, win_t = attack_mel_tensors(int(sr), 512, 64, stft_dev)
    freqs = np.fft.rfftfreq(512, d=1.0 / float(sr))
    hi_mask = torch.from_numpy(freqs > float(min_hz)).to(stft_dev)
    if not bool(hi_mask.any()):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    with torch.inference_mode():
        y_t = torch.from_numpy(np.ascontiguousarray(y_arr, dtype=np.float32)).to(
            stft_dev
        )
        spec_mag = torch.stft(
            y_t,
            n_fft=512,
            hop_length=128,
            win_length=512,
            window=win_t,
            center=True,
            pad_mode="constant",
            return_complex=True,
        ).abs()
        spec_hi = spec_mag[hi_mask]
        log_hi = torch.log1p(10.0 * spec_hi.double())
        e_hi = (
            torch.clamp(log_hi[:, 2:] - log_hi[:, :-2], min=0.0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )
    t_hi = librosa.frames_to_time(
        np.arange(1, 1 + e_hi.size), sr=int(sr), hop_length=128
    )
    return np.asarray(e_hi, dtype=np.float64), np.asarray(t_hi, dtype=np.float64)


def compute_lowband_onset_envelope(
    y: np.ndarray,
    sr: int,
    *,
    max_hz: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered log-STFT attack flux at or below ``max_hz`` for kick/bass checks.

    Args:
        y: Mono 1D audio waveform.
        sr: Sample rate in Hz.
        max_hz: Upper cutoff frequency in Hz (default ``200.0``).

    Returns:
        Tuple ``(envelope, env_times_sec)`` on a ~5.8 ms frame grid at 44.1 kHz.
    """
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if y_arr.size < 1024 or int(sr) <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    stft_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _fb_t, win_t = attack_mel_tensors(int(sr), 1024, 64, stft_dev)
    freqs = np.fft.rfftfreq(1024, d=1.0 / float(sr))
    lo_mask = torch.from_numpy(freqs <= float(max_hz)).to(stft_dev)
    if not bool(lo_mask.any()):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    with torch.inference_mode():
        y_t = torch.from_numpy(np.ascontiguousarray(y_arr, dtype=np.float32)).to(
            stft_dev
        )
        spec_mag = torch.stft(
            y_t,
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            window=win_t,
            center=True,
            pad_mode="constant",
            return_complex=True,
        ).abs()
        spec_lo = spec_mag[lo_mask]
        log_lo = torch.log1p(10.0 * spec_lo.double())
        e_lo = (
            torch.clamp(log_lo[:, 2:] - log_lo[:, :-2], min=0.0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )
    t_lo = librosa.frames_to_time(
        np.arange(1, 1 + e_lo.size), sr=int(sr), hop_length=256
    )
    return np.asarray(e_lo, dtype=np.float64), np.asarray(t_lo, dtype=np.float64)


def _bar_aligned_sample_length_sec(
    start_sec: float,
    beat_grid: beat_grid_mod.BeatGrid,
    *,
    target_len_sec: float,
    remaining_sec: float,
) -> float | None:
    """Return a bar-aligned preview length in seconds closest to ``target_len_sec``.

    Prefers exact 8- or 16-bar durations within
    ``[SAMPLE_MIN_BAR_ALIGNED_SEC, SAMPLE_MAX_BAR_ALIGNED_SEC]``, then falls
    back to 4- or 32-bar durations in that window (extreme BPMs), and finally
    to the closest fitting bar count in ``(8, 16, 4, 32)`` (e.g. 160-192 BPM
    where 8 bars is ~11 s and 16 bars is ~22 s).

    Args:
        start_sec: Rounded preview start timestamp in seconds.
        beat_grid: :class:`BeatGrid` supplying measure or beat boundaries.
        target_len_sec: Desired preview duration in seconds.
        remaining_sec: Remaining audio duration from ``start_sec`` to track end.

    Returns:
        Bar-aligned preview duration rounded to milliseconds, or ``None`` if no
        exact measure boundary can be formed from ``beat_grid``.
    """
    if beat_grid.downbeat_times.size >= 2:
        markers = beat_grid.downbeat_times
        step = 1
    else:
        markers = beat_grid.beat_times
        step = SAMPLE_BEATS_PER_BAR
    start_idx = int(np.argmin(np.abs(markers - start_sec)))
    if abs(float(markers[start_idx]) - start_sec) > SAMPLE_ANCHOR_MATCH_TOL_SEC:
        return None

    def _candidates(bar_counts: tuple[int, ...]) -> list[float]:
        out: list[float] = []
        for n_bars in bar_counts:
            end_idx = start_idx + n_bars * step
            if end_idx >= markers.size:
                continue
            cand_len = float(markers[end_idx]) - start_sec
            if 1.0 <= cand_len <= remaining_sec + 1e-6:
                out.append(cand_len)
        return out

    primary = _candidates(SAMPLE_PRIMARY_BAR_COUNTS)
    fallback = _candidates(SAMPLE_FALLBACK_BAR_COUNTS)
    for pool in (primary, fallback):
        in_window = [
            d
            for d in pool
            if SAMPLE_MIN_BAR_ALIGNED_SEC <= d <= SAMPLE_MAX_BAR_ALIGNED_SEC
        ]
        if in_window:
            best = min(in_window, key=lambda d: abs(d - target_len_sec))
            return round(min(best, remaining_sec), 3)
    all_fitting = primary + fallback
    if all_fitting:
        best = min(all_fitting, key=lambda d: abs(d - target_len_sec))
        return round(min(best, remaining_sec), 3)
    return None


def estimate_sample_preview(
    audio_path: str,
    *,
    beat_grid: beat_grid_mod.BeatGrid | None = None,
    sample_length_sec: float = DEFAULT_SAMPLE_LENGTH_SEC,
) -> tuple[float, float]:
    """Estimate an energetic chorus-like preview window for StepMania ``#SAMPLESTART``.

    Scores sliding ``sample_length_sec`` windows using a blend of RMS loudness
    and onset strength, gently favoring the first major chorus zone (22%–55% of
    the track) when multiple choruses have similar energy, snaps the start
    time to the nearest downbeat (or beat) when ``beat_grid`` is provided, and
    when ``sample_length_sec`` falls inside
    ``[SAMPLE_MIN_BAR_ALIGNED_SEC, SAMPLE_MAX_BAR_ALIGNED_SEC]`` snaps
    ``#SAMPLELENGTH`` to an exact 8/16-bar (fallback 4/32-bar) boundary derived
    from ``beat_grid`` clamped safely to the remaining track duration.

    Args:
        audio_path: Path to the source audio file.
        beat_grid: Optional :class:`BeatGrid` for downbeat and length snapping.
        sample_length_sec: Desired preview duration in seconds (default ``15.0``).

    Returns:
        Tuple ``(sample_start_sec, sample_length_sec)`` rounded to milliseconds.
    """
    req_len = max(1.0, float(sample_length_sec))
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    sr_f = float(sr)
    duration = float(y.size) / sr_f if sr_f > 0.0 else 0.0
    if y.size == 0 or duration <= 0.0:
        return 0.0, round(req_len, 3)

    eff_len = min(req_len, duration)
    if duration <= eff_len + 1.0:
        return 0.0, round(max(1.0, eff_len), 3)

    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0].astype(
        np.float64
    )
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length).astype(
        np.float64
    )
    n_frames = min(rms.size, onset_env.size)
    if n_frames < 4:
        return 0.0, round(max(1.0, eff_len), 3)

    rms = rms[:n_frames]
    onset_env = onset_env[:n_frames]
    rms_z = (rms - float(np.mean(rms))) / max(float(np.std(rms)), 1e-8)
    onset_z = (onset_env - float(np.mean(onset_env))) / max(
        float(np.std(onset_env)), 1e-8
    )
    energy = 0.7 * rms_z + 0.3 * onset_z

    frame_sec = float(hop_length) / sr_f
    win_frames = max(1, min(n_frames, int(round(eff_len / frame_sec))))
    cumsum = np.concatenate(([0.0], np.cumsum(energy)))
    n_starts = n_frames - win_frames + 1
    if n_starts <= 1:
        return 0.0, round(max(1.0, eff_len), 3)

    win_means = (cumsum[win_frames:] - cumsum[:-win_frames]) / float(win_frames)
    start_times = np.arange(n_starts, dtype=np.float64) * frame_sec

    # Skip intro and final fadeout on full-length tracks so previews jump right
    # into the main section.
    if duration >= eff_len + 10.0:
        min_start = 0.15 * duration
        max_start = max(min_start, duration - eff_len - 0.05 * duration)
    else:
        min_start = 0.0
        max_start = max(0.0, duration - eff_len)

    valid_mask = (start_times >= min_start) & (start_times <= max_start + 1e-6)
    if not bool(np.any(valid_mask)):
        valid_mask = np.ones(n_starts, dtype=bool)

    # Mild bonus for the first major chorus zone (22%–55%) to break ties cleanly
    # against repeated outro choruses without overriding a louder late drop.
    chorus_bonus = np.where(
        (start_times >= 0.22 * duration) & (start_times <= 0.55 * duration),
        0.10,
        0.0,
    )
    scores = np.where(valid_mask, win_means + chorus_bonus, -np.inf)
    best_start = float(start_times[int(np.argmax(scores))])

    if beat_grid is not None:
        anchors = (
            beat_grid.downbeat_times
            if beat_grid.downbeat_times.size > 0
            else beat_grid.beat_times
        )
        feasible = anchors[
            (anchors >= 0.0) & (anchors <= max(0.0, duration - eff_len + 0.5))
        ]
        if feasible.size > 0:
            nearest_idx = int(np.argmin(np.abs(feasible - best_start)))
            nearest_t = float(feasible[nearest_idx])
            if abs(nearest_t - best_start) <= SAMPLE_START_SNAP_MAX_SEC:
                best_start = nearest_t

    best_start = float(np.clip(best_start, 0.0, max(0.0, duration - 1.0)))
    rounded_start = round(best_start, 3)
    remaining_sec = max(0.0, duration - rounded_start)
    if (
        beat_grid is not None
        and SAMPLE_MIN_BAR_ALIGNED_SEC <= req_len <= SAMPLE_MAX_BAR_ALIGNED_SEC
    ):
        aligned_len = _bar_aligned_sample_length_sec(
            rounded_start,
            beat_grid,
            target_len_sec=req_len,
            remaining_sec=remaining_sec,
        )
        if aligned_len is not None:
            return rounded_start, aligned_len
    return rounded_start, round(max(1.0, min(eff_len, remaining_sec)), 3)


__all__ = [
    "centered_rms_envelope",
    "attack_mel_tensors",
    "compute_attack_onset_envelope",
    "load_audio_rms_envelope",
    "audible_mask_for_times",
    "filter_silent_onsets",
    "compute_highband_onset_envelope",
    "compute_lowband_onset_envelope",
    "estimate_sample_preview",
]
