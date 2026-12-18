"""Eval-time adversarial audio invariance gate for ID canary subsets."""

from __future__ import annotations

import collections
import collections.abc as cabc
import dataclasses
import datetime
import math
import pathlib
import re
import tempfile
import time
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import runner, types

SCHEMA_VERSION = 1
DEFAULT_CANARY_SONGS = 16
DEFAULT_SAMPLE_RATE = 22050
VERDICT_PASS = "PASS"
VERDICT_WARN = "WARN"

BLIND_OOD_SUITE_TOKENS = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "ood",
    "ood_multigenre",
    "eval_e2e_multigenre",
)
BLIND_OOD_BUNDLE_NAMES = (
    "fraxtil_s_cute_charts",
    "sweet_arrows_and_hella_steps_vol_1",
    "sweet_arrows_and_hella_steps_vol_2",
    "sweet_arrows_and_hella_steps_vol_3",
    "tsunamix_iii",
    "ood_multigenre",
)
_OOD_SUBSTRINGS = (
    *BLIND_OOD_SUITE_TOKENS[1:4],
    *BLIND_OOD_SUITE_TOKENS[5:],
    *BLIND_OOD_BUNDLE_NAMES,
)
_OOD_TOKEN_RE = re.compile(
    r"(?:^|[^a-z])(?:"
    r"cute|sweet_?arrows|sweet_?3|mg_?ood|blind_?(?:mg|ood|suite)|ood"
    r")(?:$|[^a-z])"
)
_CORE_KEYS = ("ev_f1_20ms", "matched_hold_f1", "matched_jump_f1", "density_ratio")
type AudioMap = cabc.Mapping[str, tuple[np.ndarray, int]]
type EvalCallback = cabc.Callable[
    [cabc.Sequence[types.E2eSongGroup], AudioTransformSpec | None, AudioMap],
    cabc.Mapping[str, Any],
]


@dataclasses.dataclass(frozen=True)
class AudioTransformSpec:
    """Deterministic eval-time audio stress transform spec.

    Attributes:
        name: Unique variant identifier.
        family: Transform family name.
        params: Transform keyword arguments.
        gt_time_mode: GT remap mode (``scale_inv_rate``/``shift_sec``/``unchanged``).
    """

    name: str
    family: str
    params: dict[str, Any]
    gt_time_mode: str = "unchanged"


@dataclasses.dataclass(frozen=True)
class InvarianceThresholds:
    """Delta tolerances and weights for invariance gating.

    Attributes:
        max_ev20_drop: Max allowed drop in ``ev_f1_20ms``.
        max_hold_f1_drop: Max allowed drop in ``matched_hold_f1``.
        max_jump_f1_drop: Max allowed drop in ``matched_jump_f1``.
        max_abs_density_delta: Max allowed ``|delta_density|``.
        min_invariance_score: Minimum aggregate score for ``PASS``.
        weight_ev20: Penalty weight for ``ev_f1_20ms`` drops.
        weight_hold_f1: Penalty weight for ``matched_hold_f1`` drops.
        weight_jump_f1: Penalty weight for ``matched_jump_f1`` drops.
        weight_density: Penalty weight for ``|delta_density|``.
    """

    max_ev20_drop: float = 0.05
    max_hold_f1_drop: float = 0.08
    max_jump_f1_drop: float = 0.08
    max_abs_density_delta: float = 0.08
    min_invariance_score: float = 0.85
    weight_ev20: float = 0.45
    weight_hold_f1: float = 0.20
    weight_jump_f1: float = 0.20
    weight_density: float = 0.15


DEFAULT_TRANSFORM_SPECS = (
    AudioTransformSpec(
        "tempo_plus_3pct", "tempo_stretch", {"rate": 1.03}, "scale_inv_rate"
    ),
    AudioTransformSpec(
        "tempo_minus_3pct", "tempo_stretch", {"rate": 0.97}, "scale_inv_rate"
    ),
    AudioTransformSpec("pitch_plus_2st", "pitch_shift", {"n_steps": 2.0}),
    AudioTransformSpec("pitch_minus_2st", "pitch_shift", {"n_steps": -2.0}),
    AudioTransformSpec("sync_plus_9ms", "sync_jitter", {"shift_ms": 9.0}, "shift_sec"),
    AudioTransformSpec(
        "sync_minus_9ms", "sync_jitter", {"shift_ms": -9.0}, "shift_sec"
    ),
    AudioTransformSpec(
        "bitrate_bandlimit_10k",
        "bitrate_bandlimit",
        {"cutoff_hz": 10000.0, "quant_bits": 10, "noise_db": -54.0},
    ),
    AudioTransformSpec(
        "stem_percussive_plus_6db",
        "stem_balance",
        {"harmonic_gain_db": -6.0, "percussive_gain_db": 6.0},
    ),
    AudioTransformSpec(
        "stem_harmonic_plus_6db",
        "stem_balance",
        {"harmonic_gain_db": 6.0, "percussive_gain_db": -6.0},
    ),
)


def validate_id_only_suite(
    suite_name: str,
    *,
    song_groups: cabc.Sequence[types.E2eSongGroup] = (),
    training_index_paths: cabc.Sequence[str | pathlib.Path] = (),
) -> None:
    """Hard-reject Blind OOD suites, manifests, and songs.

    Args:
        suite_name: Suite or run label to check.
        song_groups: Loaded songs validated on ``song_key`` and ``audio_path``.
        training_index_paths: Manifest paths validated against Blind OOD tokens.

    Raises:
        ValueError: If any Blind OOD token or bundle is detected.
    """
    checks = [
        ("suite", suite_name),
        *(("manifest", str(p)) for p in training_index_paths),
    ]
    for song in song_groups:
        checks.extend((("song_key", song.song_key), ("audio_path", song.audio_path)))
    for label, raw in checks:
        low = raw.strip().lower().replace("\\", "/")
        if not low:
            continue
        reason = next((p for p in _OOD_SUBSTRINGS if p in low), None)
        if reason is None:
            m = _OOD_TOKEN_RE.search(low)
            reason = m.group(0).strip("_-./ ") if m else None
        if reason is not None:
            raise ValueError(
                f"Blind OOD firewall rejected {label} {raw!r} (matched {reason!r}); "
                "adversarial invariance runs strictly on ID canary subsets."
            )


def select_stratified_canary_songs(
    song_groups: cabc.Sequence[types.E2eSongGroup],
    *,
    max_songs: int = DEFAULT_CANARY_SONGS,
    seed: int = 42,
) -> list[types.E2eSongGroup]:
    """Select a deterministic ID canary subset stratified by source, BPM, and density.

    Args:
        song_groups: Candidate ID songs.
        max_songs: Maximum songs to keep (default ``16``).
        seed: Fixed RNG seed for intra-bin ordering.

    Returns:
        Sorted list of selected ID canary songs.

    Raises:
        ValueError: If ``max_songs <= 0`` or any song triggers Blind OOD firewall.
    """
    if max_songs <= 0:
        raise ValueError(f"max_songs must be positive, got {max_songs}")
    validate_id_only_suite("id_canary_selection", song_groups=song_groups)
    ordered = sorted(song_groups, key=lambda s: s.song_key)
    if len(ordered) <= max_songs:
        return ordered
    buckets: dict[tuple[str, str, str], list[types.E2eSongGroup]] = (
        collections.defaultdict(list)
    )
    for s in ordered:
        probe = f"{s.song_key} {s.audio_path}".lower().replace("\\", "/")
        src = (
            "mg"
            if "multigenre" in probe
            else (
                "allpad"
                if any(t in probe for t in ("final_data", "fraxtil", "allpad"))
                else "other"
            )
        )
        bpm = "low" if s.gt_bpm < 120.0 else ("mid" if s.gt_bpm < 150.0 else "high")
        md = float(np.mean([c.target_density for c in s.charts])) if s.charts else 0.0
        dens = "low" if md < 3.0 else ("mid" if md < 5.0 else "high")
        buckets[(src, bpm, dens)].append(s)
    rng, keys = np.random.default_rng(int(seed)), sorted(buckets)
    for k in keys:
        items = buckets[k]
        buckets[k] = [items[int(i)] for i in rng.permutation(len(items))]
    selected: list[types.E2eSongGroup] = []
    r = 0
    while len(selected) < max_songs and any(r < len(buckets[k]) for k in keys):
        for k in keys:
            if r < len(buckets[k]) and len(selected) < max_songs:
                selected.append(buckets[k][r])
        r += 1
    return sorted(selected, key=lambda s: s.song_key)


def _prep(waveform: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return ``(channels, samples)`` float32 view and whether input was 1D."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")


def _fin(ch: np.ndarray, was_1d: bool, target_len: int | None = None) -> np.ndarray:
    """Restore dimensionality, exact length, finiteness, and peak headroom."""
    out = np.nan_to_num(
        np.asarray(ch, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if target_len is not None and out.shape[1] != target_len:
        out = (
            out[:, :target_len]
            if out.shape[1] > target_len
            else np.pad(out, ((0, 0), (0, target_len - out.shape[1])))
        )
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak
    return out[0] if was_1d else out


def _n_fft(n: int) -> int:
    """Return a librosa-safe power-of-two ``n_fft`` for short clips."""
    return 2048 if n >= 2048 else max(16, 1 << (n.bit_length() - 1))


def apply_tempo_stretch(
    waveform: np.ndarray, sample_rate: int, *, rate: float
) -> tuple[np.ndarray, float]:
    """Time-stretch audio by ``rate`` preserving pitch; returns ``(audio, 1/rate)``.

    Raises:
        ValueError: If ``sample_rate <= 0`` or ``rate`` is non-positive/non-finite.
    """
    if sample_rate <= 0 or not (rate > 0.0 and math.isfinite(rate)):
        raise ValueError(f"Invalid sample_rate={sample_rate} or rate={rate}")
    ch, was_1d = _prep(waveform)
    if ch.shape[1] < 2 or abs(rate - 1.0) < 1e-9:
        return _fin(ch.copy(), was_1d), 1.0
    nf, tlen = _n_fft(ch.shape[1]), max(1, int(round(ch.shape[1] / float(rate))))
    out = np.stack(
        [librosa.effects.time_stretch(c, rate=float(rate), n_fft=nf) for c in ch]
    )
    return _fin(out, was_1d, tlen), 1.0 / float(rate)


def apply_pitch_shift(
    waveform: np.ndarray, sample_rate: int, *, n_steps: float
) -> np.ndarray:
    """Return pitch-shifted audio preserving exact duration and GT timestamps.

    Raises:
        ValueError: If ``sample_rate <= 0``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    ch, was_1d = _prep(waveform)
    if ch.shape[1] < 2 or abs(n_steps) < 1e-9:
        return _fin(ch.copy(), was_1d)
    nf = _n_fft(ch.shape[1])
    out = np.stack(
        [
            librosa.effects.pitch_shift(
                c, sr=int(sample_rate), n_steps=float(n_steps), n_fft=nf
            )
            for c in ch
        ]
    )
    return _fin(out, was_1d, ch.shape[1])


def apply_sync_jitter(
    waveform: np.ndarray, sample_rate: int, *, shift_ms: float
) -> tuple[np.ndarray, float]:
    """Shift audio by ``shift_ms`` ms (ITG2/Null sync convention).

    Returns:
        Tuple ``(shifted_waveform, actual_shift_sec)``.

    Raises:
        ValueError: If ``sample_rate <= 0``.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    ch, was_1d = _prep(waveform)
    n, shift = ch.shape[1], int(round((float(shift_ms) / 1000.0) * float(sample_rate)))
    if shift == 0 or n == 0:
        return _fin(ch.copy(), was_1d), 0.0
    out = np.zeros_like(ch)
    if 0 < shift < n:
        out[:, shift:] = ch[:, : n - shift]
    elif -n < shift < 0:
        out[:, : n + shift] = ch[:, -shift:]
    return _fin(out, was_1d, n), float(shift) / float(sample_rate)


def apply_bitrate_bandlimit(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    cutoff_hz: float = 10000.0,
    quant_bits: int = 10,
    noise_db: float = -54.0,
    seed: int = 42,
) -> np.ndarray:
    """Return lossy MP3 proxy via zero-phase low-pass filter and mild noise.

    Raises:
        ValueError: If ``sample_rate <= 0``, ``cutoff_hz <= 0``, or ``quant_bits < 4``.
    """
    if sample_rate <= 0 or cutoff_hz <= 0.0 or quant_bits < 4:
        raise ValueError(
            f"Invalid params: sr={sample_rate}, cutoff={cutoff_hz}, bits={quant_bits}"
        )
    ch, was_1d = _prep(waveform)
    n, nyq = ch.shape[1], 0.5 * float(sample_rate)
    sos = signal.butter(4, min(float(cutoff_hz), 0.85 * nyq) / nyq, "low", output="sos")
    filt = (
        signal.sosfiltfilt(sos, ch, axis=1)
        if n > 16
        else (signal.sosfilt(sos, ch, axis=1) if n > 0 else ch.copy())
    )
    levels = float((1 << (int(quant_bits) - 1)) - 1)
    quant = np.round(np.clip(filt, -1.0, 1.0) * levels) / levels
    noise = np.random.default_rng(int(seed)).normal(
        0.0, 10.0 ** (float(noise_db) / 20.0), quant.shape
    )
    return _fin(quant + noise, was_1d, n)


def apply_stem_balance(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    harmonic_gain_db: float = 0.0,
    percussive_gain_db: float = 0.0,
    kernel_size: int = 11,
) -> np.ndarray:
    """Return STFT median-filter HPSS harmonic-vs-percussive gain-tilted audio.

    Raises:
        ValueError: If ``sample_rate <= 0`` or ``kernel_size < 3``.
    """
    if sample_rate <= 0 or kernel_size < 3:
        raise ValueError(f"Invalid sr={sample_rate} or kernel_size={kernel_size}")
    ch, was_1d = _prep(waveform)
    n = ch.shape[1]
    if n < 64:
        return _fin(ch.copy(), was_1d, n)
    np_, k = min(1024, n), int(kernel_size)
    gh, gp = (
        10.0 ** (float(harmonic_gain_db) / 20.0),
        10.0 ** (float(percussive_gain_db) / 20.0),
    )
    outs = []
    for c in ch:
        _, _, z = signal.stft(c, fs=float(sample_rate), nperseg=np_, noverlap=np_ // 2)
        mag = np.abs(z)
        mh = np.asarray(ndimage.median_filter(mag, size=(1, k)), dtype=np.float32)
        mp = np.asarray(ndimage.median_filter(mag, size=(k, 1)), dtype=np.float32)
        mh2 = mh * mh
        mp2 = mp * mp
        _, yr = signal.istft(
            z * ((mh2 * gh + mp2 * gp) / (mh2 + mp2 + 1e-12)),
            fs=float(sample_rate),
            nperseg=np_,
            noverlap=np_ // 2,
        )
        outs.append(yr)
    return _fin(np.stack(outs), was_1d, n)


def apply_audio_transform(
    waveform: np.ndarray,
    sample_rate: int,
    spec: AudioTransformSpec,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dispatch ``spec`` on an in-memory waveform with GT timing metadata.

    Returns:
        Tuple ``(audio, {"time_scale": float, "time_shift_sec": float})``.

    Raises:
        ValueError: If ``spec.family`` is unsupported.
    """
    fam, p = spec.family, spec.params
    if fam == "tempo_stretch":
        out, sc = apply_tempo_stretch(waveform, sample_rate, rate=float(p["rate"]))
        return out, {"time_scale": float(sc), "time_shift_sec": 0.0}
    if fam == "pitch_shift":
        return apply_pitch_shift(waveform, sample_rate, n_steps=float(p["n_steps"])), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    if fam == "sync_jitter":
        out, sh = apply_sync_jitter(
            waveform, sample_rate, shift_ms=float(p["shift_ms"])
        )
        return out, {"time_scale": 1.0, "time_shift_sec": float(sh)}
    if fam == "bitrate_bandlimit":
        return apply_bitrate_bandlimit(waveform, sample_rate, seed=int(seed), **p), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    if fam == "stem_balance":
        return apply_stem_balance(waveform, sample_rate, **p), {
            "time_scale": 1.0,
            "time_shift_sec": 0.0,
        }
    raise ValueError(f"Unsupported transform family {fam!r}")


def transform_song_group(
    song: types.E2eSongGroup,
    *,
    time_scale: float = 1.0,
    time_shift_sec: float = 0.0,
    audio_path: str | None = None,
) -> types.E2eSongGroup:
    """Return a copy of ``song`` with GT timestamps and BPM aligned to audio.

    Raises:
        ValueError: If ``time_scale`` is not positive finite.
    """
    if not (time_scale > 0.0 and math.isfinite(time_scale)):
        raise ValueError(f"time_scale must be positive finite, got {time_scale}")
    sc, sh, g = float(time_scale), float(time_shift_sec), song.oracle_grid
    new_grid = beat_tracking.BeatGrid(
        np.asarray(g.beat_times, np.float64) * sc + sh,
        np.asarray(g.downbeat_times, np.float64) * sc + sh,
        float(g.bpm) / sc,
        g.tracker,
    )
    new_charts = tuple(
        dataclasses.replace(
            c, gt_times_sec=np.asarray(c.gt_times_sec, np.float64) * sc + sh
        )
        for c in song.charts
    )
    return types.E2eSongGroup(
        song.song_key,
        song.normalized_id,
        song.audio_path if audio_path is None else audio_path,
        new_grid,
        float(song.gt_bpm) / sc,
        new_charts,
    )


def extract_core_metrics(
    report_or_metrics: cabc.Mapping[str, Any], *, mode: str = types.MODE_E2E
) -> dict[str, float]:
    """Return normalized core metrics from an ``e2e_eval`` report or flat dict."""
    modes = report_or_metrics.get("modes")
    src = modes[mode] if isinstance(modes, cabc.Mapping) else report_or_metrics
    return {k: float(src.get(k, 0.0)) for k in _CORE_KEYS}


def score_transform_invariance(
    baseline_metrics: cabc.Mapping[str, float],
    perturbed_metrics: cabc.Mapping[str, float],
    thresholds: InvarianceThresholds = InvarianceThresholds(),
) -> dict[str, Any]:
    """Score baseline-vs-perturbed deltas against tolerance ``thresholds``.

    Returns:
        Dict with ``delta_ev20``, ``delta_hold_f1``, ``delta_jump_f1``,
        ``delta_density``, ``invariance_score``, ``verdict``, and ``breaches``.
    """
    d_ev = float(perturbed_metrics["ev_f1_20ms"]) - float(
        baseline_metrics["ev_f1_20ms"]
    )
    d_h = float(perturbed_metrics["matched_hold_f1"]) - float(
        baseline_metrics["matched_hold_f1"]
    )
    d_j = float(perturbed_metrics["matched_jump_f1"]) - float(
        baseline_metrics["matched_jump_f1"]
    )
    d_d = float(perturbed_metrics["density_ratio"]) - float(
        baseline_metrics["density_ratio"]
    )
    rules = (
        (
            -d_ev > thresholds.max_ev20_drop,
            f"delta_ev20={d_ev:+.4f} < -{thresholds.max_ev20_drop:.4f}",
        ),
        (
            -d_h > thresholds.max_hold_f1_drop,
            f"delta_hold_f1={d_h:+.4f} < -{thresholds.max_hold_f1_drop:.4f}",
        ),
        (
            -d_j > thresholds.max_jump_f1_drop,
            f"delta_jump_f1={d_j:+.4f} < -{thresholds.max_jump_f1_drop:.4f}",
        ),
        (
            abs(d_d) > thresholds.max_abs_density_delta,
            f"|delta_density|={abs(d_d):.4f} > {thresholds.max_abs_density_delta:.4f}",
        ),
    )
    breaches = [msg for hit, msg in rules if hit]
    w = (
        thresholds.weight_ev20,
        thresholds.weight_hold_f1,
        thresholds.weight_jump_f1,
        thresholds.weight_density,
    )
    drop = (
        w[0] * max(0.0, -d_ev)
        + w[1] * max(0.0, -d_h)
        + w[2] * max(0.0, -d_j)
        + w[3] * abs(d_d)
    ) / max(sum(w), 1e-9)
    return {
        "delta_ev20": d_ev,
        "delta_hold_f1": d_h,
        "delta_jump_f1": d_j,
        "delta_density": d_d,
        "invariance_score": max(0.0, min(1.0, 1.0 - drop)),
        "verdict": VERDICT_PASS if not breaches else VERDICT_WARN,
        "breaches": breaches,
    }


def build_synthetic_canary_songs(
    n_songs: int, *, clip_sec: float = 8.0, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[list[types.E2eSongGroup], dict[str, tuple[np.ndarray, int]]]:
    """Return deterministic in-memory ID canary songs and waveforms for dry runs."""
    n_samples = max(256, int(round(clip_sec * sample_rate)))
    t = np.linspace(0.0, n_samples / float(sample_rate), n_samples, False)
    bpms = (108.0, 128.0, 140.0, 162.0)
    songs: list[types.E2eSongGroup] = []
    audio: dict[str, tuple[np.ndarray, int]] = {}
    for i in range(int(n_songs)):
        corpus, bpm = (
            ("final_data" if i % 2 == 0 else "multigenre"),
            bpms[i % len(bpms)],
        )
        step = 60.0 / bpm
        nb = max(4, int(math.floor(clip_sec / step)))
        bt = np.arange(nb, dtype=np.float64) * step
        key, gt_t = (
            f"{corpus}/canary_{i:02d}",
            np.linspace(step, max(step * 1.5, bt[-1]), nb),
        )
        chart = types.E2eChartGroundTruth(
            key,
            f"canary_{i:02d}",
            "challenge",
            8 + (i % 6),
            gt_t,
            np.ones(gt_t.size, np.int64),
            nb,
            2.0 + float(i % 5),
            np.linspace(1.0, float(nb - 1), gt_t.size),
        )
        songs.append(
            types.E2eSongGroup(
                key,
                f"canary_{i:02d}",
                f"in_memory://{key}.wav",
                beat_tracking.BeatGrid(bt, bt[::4], bpm, "oracle"),
                bpm,
                (chart,),
            )
        )
        pulse = np.zeros_like(t)
        for bi in np.clip((bt * sample_rate).astype(np.int64), 0, n_samples - 1):
            end = min(n_samples, int(bi) + 64)
            pulse[int(bi) : end] = 0.45 * np.hanning(max(1, end - int(bi)))
        harm = 0.35 * np.sin(2.0 * np.pi * (220.0 * 2.0 ** ((i % 7) / 12.0)) * t)
        audio[key] = ((harm + pulse).astype(np.float32), int(sample_rate))
    return songs, audio


def _dry_run_eval(
    songs: cabc.Sequence[types.E2eSongGroup],
    spec: AudioTransformSpec | None,
    audio_by_song: AudioMap,
) -> dict[str, float]:
    """Return deterministic baseline-calibrated metrics for ``--dry-run``."""
    del songs, spec
    ok = bool(audio_by_song) and all(
        math.isfinite(float(np.mean(w * w))) for w, _ in audio_by_song.values()
    )
    return {
        "ev_f1_20ms": 0.90 if ok else 0.0,
        "matched_hold_f1": 0.80 if ok else 0.0,
        "matched_jump_f1": 0.82 if ok else 0.0,
        "density_ratio": 1.0 if ok else 0.0,
    }


def _real_e2e_eval(
    songs: cabc.Sequence[types.E2eSongGroup],
    spec: AudioTransformSpec | None,
    audio_by_song: AudioMap,
    *,
    onset_model: Any,
    arrow_model: Any,
    mode: str,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """Evaluate via ``runner.evaluate_e2e_pipeline`` using ephemeral temp WAVs only."""
    cfg = types.E2eDecodingConfig(seed=int(seed), use_mert_cache=False)
    if spec is None:
        return runner.evaluate_e2e_pipeline(
            songs, onset_model, arrow_model, modes=(mode,), decoding=cfg, device=device
        )
    with tempfile.TemporaryDirectory(prefix="stepcovnet_adv_") as tmp:
        tmp_songs = []
        for idx, s in enumerate(songs):
            w, sr = audio_by_song[s.song_key]
            p = pathlib.Path(tmp) / f"adv_{idx:03d}.wav"
            sf.write(str(p), w.T if w.ndim == 2 else w, int(sr))
            tmp_songs.append(dataclasses.replace(s, audio_path=str(p)))
        return runner.evaluate_e2e_pipeline(
            tmp_songs,
            onset_model,
            arrow_model,
            modes=(mode,),
            decoding=cfg,
            device=device,
        )


def run_adversarial_invariance_gate(
    song_groups: cabc.Sequence[types.E2eSongGroup],
    *,
    suite_name: str = "allpad_mg_id_canary",
    training_index_paths: cabc.Sequence[str | pathlib.Path] = (),
    audio_by_song: AudioMap | None = None,
    transform_specs: cabc.Sequence[AudioTransformSpec] | None = None,
    transform_filter: cabc.Collection[str] | None = None,
    thresholds: InvarianceThresholds = InvarianceThresholds(),
    max_songs: int = DEFAULT_CANARY_SONGS,
    seed: int = 42,
    mode: str = types.MODE_E2E,
    evaluator_fn: EvalCallback | None = None,
    onset_model: Any = None,
    arrow_model: Any = None,
    device: Any = "cpu",
    dry_run: bool = False,
    clip_sec: float = 0.0,
) -> dict[str, Any]:
    """Run eval-time adversarial audio invariance gate on an ID canary subset.

    Returns:
        JSON-serializable ``schema_version: 1`` gate report dict.

    Raises:
        ValueError: On Blind OOD violation, empty transforms, or missing evaluator.
    """
    t0 = time.perf_counter()
    validate_id_only_suite(
        suite_name, song_groups=song_groups, training_index_paths=training_index_paths
    )
    specs = (
        DEFAULT_TRANSFORM_SPECS if transform_specs is None else tuple(transform_specs)
    )
    if transform_filter:
        want = {x.strip().lower() for x in transform_filter if x.strip()}
        specs = tuple(
            s for s in specs if s.name.lower() in want or s.family.lower() in want
        )
    if not specs:
        raise ValueError("No adversarial audio transforms selected")
    canary = select_stratified_canary_songs(song_groups, max_songs=max_songs, seed=seed)
    if audio_by_song is None:
        base_audio: dict[str, tuple[np.ndarray, int]] = {}
        for s in canary:
            w, sr = sf.read(s.audio_path, dtype="float32", always_2d=False)
            if clip_sec > 0.0:
                cap = max(1, int(round(clip_sec * float(sr))))
                w = w[:cap] if w.ndim == 1 else w[:cap, :]
            base_audio[s.song_key] = (
                np.asarray(w.T if w.ndim == 2 else w, np.float32),
                int(sr),
            )
    else:
        base_audio = {s.song_key: audio_by_song[s.song_key] for s in canary}
    if evaluator_fn is not None:
        cb: EvalCallback = evaluator_fn
    elif dry_run:
        cb = _dry_run_eval
    elif onset_model is not None and arrow_model is not None:
        cb = lambda sgs, sp, amap: _real_e2e_eval(  # noqa: E731
            sgs,
            sp,
            amap,
            onset_model=onset_model,
            arrow_model=arrow_model,
            mode=mode,
            device=device,
            seed=seed,
        )
    else:
        raise ValueError(
            "Provide evaluator_fn, onset_model+arrow_model, or dry_run=True."
        )
    tb = time.perf_counter()
    base_metrics = extract_core_metrics(cb(canary, None, base_audio), mode=mode)
    base_ms = (time.perf_counter() - tb) * 1000.0
    variants, fam_ms = [], collections.defaultdict(float)
    for spec in specs:
        ttx, pert_audio, pert_songs, last = (
            time.perf_counter(),
            {},
            [],
            {"time_scale": 1.0, "time_shift_sec": 0.0},
        )
        for idx, s in enumerate(canary):
            w, sr = base_audio[s.song_key]
            tw, last = apply_audio_transform(w, sr, spec, seed=int(seed) + idx)
            pert_audio[s.song_key] = (tw, sr)
            pert_songs.append(
                transform_song_group(
                    s,
                    time_scale=last["time_scale"],
                    time_shift_sec=last["time_shift_sec"],
                )
            )
        tx_ms = (time.perf_counter() - ttx) * 1000.0
        fam_ms[spec.family] += tx_ms
        tev = time.perf_counter()
        pm = extract_core_metrics(cb(pert_songs, spec, pert_audio), mode=mode)
        ev_ms = (time.perf_counter() - tev) * 1000.0
        variants.append(
            {
                "name": spec.name,
                "family": spec.family,
                "params": dict(spec.params),
                "gt_time_mode": spec.gt_time_mode,
                "time_scale": float(last["time_scale"]),
                "time_shift_sec": float(last["time_shift_sec"]),
                "transform_ms": round(tx_ms, 2),
                "eval_ms": round(ev_ms, 2),
                "elapsed_ms": round(tx_ms + ev_ms, 2),
                "metrics": pm,
                **score_transform_invariance(base_metrics, pm, thresholds),
            }
        )
    agg = float(np.mean([v["invariance_score"] for v in variants]))
    worst = min(variants, key=lambda v: float(v["invariance_score"]))
    breaches = [f"{v['name']}: {b}" for v in variants for b in v["breaches"]]
    if agg < thresholds.min_invariance_score:
        breaches.append(
            f"aggregate invariance_score={agg:.4f} < {thresholds.min_invariance_score:.4f}"
        )
    total_s = time.perf_counter() - t0
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "suite_name": suite_name,
        "mode": mode,
        "dry_run": bool(dry_run),
        "firewall_checked": True,
        "synthetic_data_saved": False,
        "seed": int(seed),
        "n_songs": len(canary),
        "song_keys": [s.song_key for s in canary],
        "baseline_metrics": base_metrics,
        "thresholds": dataclasses.asdict(thresholds),
        "transforms": variants,
        "invariance_score": agg,
        "min_variant_score": float(worst["invariance_score"]),
        "worst_variant": str(worst["name"]),
        "verdict": VERDICT_PASS if not breaches else VERDICT_WARN,
        "breaches": breaches,
        "total_elapsed_s": round(total_s, 4),
        "timings": {
            "baseline_eval_ms": round(base_ms, 2),
            "transform_ms_by_family": {
                k: round(v, 2) for k, v in sorted(fam_ms.items())
            },
            "total_elapsed_s": round(total_s, 4),
        },
    }


def render_invariance_markdown(report: cabc.Mapping[str, Any]) -> str:
    """Return a concise Markdown summary table for an invariance gate report."""
    lines = [
        f"# Adversarial Audio Invariance Gate — `{report['suite_name']}`",
        "",
        f"- **Schema:** `v{report['schema_version']}` · **Verdict:** `{report['verdict']}` · **Score:** `{report['invariance_score']:.4f}` · **Min:** `{report['min_variant_score']:.4f}` (`{report['worst_variant']}`)",
        f"- **Songs:** `{report['n_songs']}` ID canary · **Dry run:** `{report['dry_run']}` · **Time:** `{report['total_elapsed_s']:.2f}s` · **Synthetic data saved:** `False`",
        "",
        "| Transform | Family | ΔEV20 | ΔHold F1 | ΔJump F1 | ΔDensity | Score | ms | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *(
            f"| `{i['name']}` | `{i['family']}` | {i['delta_ev20']:+.4f} | {i['delta_hold_f1']:+.4f} | "
            f"{i['delta_jump_f1']:+.4f} | {i['delta_density']:+.4f} | {i['invariance_score']:.4f} | "
            f"{i['elapsed_ms']:.1f} | `{i['verdict']}` |"
            for i in report["transforms"]
        ),
    ]
    if report["breaches"]:
        lines.extend(["", "## Breaches", *(f"- {b}" for b in report["breaches"])])
    return "\n".join(lines) + "\n"


__all__ = [
    "AudioMap",
    "AudioTransformSpec",
    "BLIND_OOD_BUNDLE_NAMES",
    "BLIND_OOD_SUITE_TOKENS",
    "DEFAULT_CANARY_SONGS",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_TRANSFORM_SPECS",
    "EvalCallback",
    "InvarianceThresholds",
    "SCHEMA_VERSION",
    "VERDICT_PASS",
    "VERDICT_WARN",
    "apply_audio_transform",
    "apply_bitrate_bandlimit",
    "apply_pitch_shift",
    "apply_stem_balance",
    "apply_sync_jitter",
    "apply_tempo_stretch",
    "build_synthetic_canary_songs",
    "extract_core_metrics",
    "render_invariance_markdown",
    "run_adversarial_invariance_gate",
    "score_transform_invariance",
    "select_stratified_canary_songs",
    "transform_song_group",
    "validate_id_only_suite",
]
