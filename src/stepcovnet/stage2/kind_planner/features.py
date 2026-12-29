"""Leak-free full-song feature extraction and deduplicated mmap pool for Stage-2A."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants

DIFFICULTY_NAMES: tuple[str, ...] = ("beginner", "easy", "medium", "hard", "challenge")
DIFFICULTY_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(DIFFICULTY_NAMES)}

RHYTHM_BASE_DIM = 36
COL_METER = 26
MUQ_SUSTAIN_SCALAR_DIM = 8  # [cos_mid, cos_tail, cos_pre, ratio_mid] + prev step
RHYTHM_FEATURE_DIM = RHYTHM_BASE_DIM + MUQ_SUSTAIN_SCALAR_DIM  # 44
PACK_INVARIANT_RHYTHM_DIM = (
    8  # [log_bpm, q10, q25, q50, q75, q90, fast_subdiv, eighth_subdiv]
)
RHYTHM_PACK_INVARIANT_FEATURE_DIM = RHYTHM_FEATURE_DIM + PACK_INVARIANT_RHYTHM_DIM  # 52
MUQ_DIM = 1024
MUQ_POOLED_DIM = MUQ_DIM * 2  # [onset (idx-1..idx+1), post_minus_pre]
STEMS48_44K_DIM = 36
STEMS_POOLED_DIM = (
    STEMS48_44K_DIM * 5
)  # onset, pre, span_mean, span_tail, prev_span_mean
ACCOMP_HPSS48_DIM = 4
ACCOMP_HPSS_POOLED_DIM = (
    ACCOMP_HPSS48_DIM * 5
)  # onset, pre, span_mean, span_tail, prev_span_mean
SPECTRAL48_44K_DIM = 48
SPECTRAL48_44K_POOLED_DIM = (
    SPECTRAL48_44K_DIM * 5
)  # onset, pre, span_mean, span_tail, prev_span_mean
_LOG1P_MAX_BPM = math.log1p(400.0)
_SUBDIV_FAST_MAX_BEAT = 0.25 + 1e-3
_SUBDIV_EIGHTH_MAX_BEAT = 0.50 + 1e-3
_MAX_MISSING_S2A_SIDECAR_RATIO = 0.05
_ALLOW_MISSING_S2A_SIDECARS_ENV = "STEPCOVNET_ALLOW_MISSING_S2A_SIDECARS"


def rhythm_feature_dim(use_pack_invariant_rhythm: bool = False) -> int:
    """Return rhythm feature width for the requested conditioning mode."""
    return (
        RHYTHM_PACK_INVARIANT_FEATURE_DIM
        if use_pack_invariant_rhythm
        else RHYTHM_FEATURE_DIM
    )


def _resolve_sibling_suffix(
    audio_path: str | pathlib.Path,
    suffix: str,
) -> pathlib.Path | None:
    """Resolve direct sibling ``<stem><suffix>`` or first parent glob match."""
    ap = pathlib.Path(audio_path)
    direct = ap.with_suffix(suffix)
    if direct.exists():
        return direct
    if ap.parent.exists():
        matches = sorted(ap.parent.glob(f"*{suffix}"))
        if matches:
            return matches[0]
    return None


def resolve_stems48_44k_path(audio_path: str | pathlib.Path) -> pathlib.Path | None:
    """Resolve the sibling ``*.stems48_44k.npy`` path for a song audio file."""
    return _resolve_sibling_suffix(audio_path, ".stems48_44k.npy")


def resolve_accomp_hpss48_path(audio_path: str | pathlib.Path) -> pathlib.Path | None:
    """Resolve the sibling ``*.accomp_hpss48.npy`` path for a song audio file."""
    return _resolve_sibling_suffix(audio_path, ".accomp_hpss48.npy")


def resolve_spectral48_44k_path(audio_path: str | pathlib.Path) -> pathlib.Path | None:
    """Resolve the sibling ``*.spectral48_44k.npy`` path for a song audio file."""
    return _resolve_sibling_suffix(audio_path, ".spectral48_44k.npy")


def resolve_muq_path(
    audio_path: str | pathlib.Path, suffix: str = ".muq.npy"
) -> pathlib.Path | None:
    """Resolve the sibling ``*.muq.npy`` path for a song audio file."""
    return _resolve_sibling_suffix(audio_path, suffix)


def extract_rhythm_features(
    beats: np.ndarray,
    times_sec: np.ndarray,
    *,
    difficulty: str,
    meter: float,
    bpm: float,
    density: float,
    include_raw_meter: bool = True,
) -> np.ndarray:
    """Build strictly leak-free per-step rhythm, phase, density, and chart features.

    Zero dependence on ground-truth arrow codes or hold states.

    Returns:
        Float32 array of shape ``(N, RHYTHM_BASE_DIM)``.
    """
    b = np.asarray(beats, dtype=np.float64)
    t = np.asarray(times_sec, dtype=np.float64)
    n = int(b.shape[0])
    if n == 0:
        return np.zeros((0, RHYTHM_BASE_DIM), dtype=np.float32)

    dt_prev_b = np.zeros(n, dtype=np.float64)
    dt_next_b = np.zeros(n, dtype=np.float64)
    dt_prev_s = np.zeros(n, dtype=np.float64)
    dt_next_s = np.zeros(n, dtype=np.float64)
    if n > 1:
        db = np.maximum(b[1:] - b[:-1], 0.0)
        ds = np.maximum(t[1:] - t[:-1], 0.0)
        dt_prev_b[1:] = db
        dt_prev_b[0] = db[0]
        dt_next_b[:-1] = db
        dt_next_b[-1] = db[-1]
        dt_prev_s[1:] = ds
        dt_prev_s[0] = ds[0]
        dt_next_s[:-1] = ds
        dt_next_s[-1] = ds[-1]

    cols: list[np.ndarray] = [
        np.clip(dt_prev_b, 0.0, 8.0) / 8.0,
        np.clip(dt_next_b, 0.0, 8.0) / 8.0,
        np.log1p(dt_prev_b * 4.0) / 4.0,
        np.log1p(dt_next_b * 4.0) / 4.0,
        np.log1p(dt_prev_s * 10.0) / 4.0,
        np.log1p(dt_next_s * 10.0) / 4.0,
    ]

    beat_phase = np.mod(b, 1.0)
    bar_phase = np.mod(b, 4.0) / 4.0
    phrase_phase = np.mod(b, 16.0) / 16.0
    two_pi = 2.0 * math.pi
    cols.extend(
        [
            beat_phase,
            np.sin(two_pi * beat_phase),
            np.cos(two_pi * beat_phase),
            np.sin(two_pi * bar_phase),
            np.cos(two_pi * bar_phase),
            np.sin(two_pi * phrase_phase),
            np.cos(two_pi * phrase_phase),
        ]
    )

    for k in (1, 2, 3, 4):
        past = np.zeros(n, dtype=np.float64)
        fut = np.zeros(n, dtype=np.float64)
        if n > k:
            past[k:] = np.maximum(b[k:] - b[:-k], 0.0)
            fut[:-k] = np.maximum(b[k:] - b[:-k], 0.0)
        cols.append(np.log1p(past * 2.0) / 4.0)
        cols.append(np.log1p(fut * 2.0) / 4.0)

    for w in (1.0, 2.0, 4.0):
        left = np.searchsorted(b, b - w, side="left")
        right = np.searchsorted(b, b + w, side="right")
        cols.append(
            np.clip((right - left).astype(np.float64) / (2.0 * w * 4.0), 0.0, 2.0)
        )
    past2 = (np.arange(n) - np.searchsorted(b, b - 2.0, side="left")).astype(np.float64)
    fut2 = (np.searchsorted(b, b + 2.0, side="right") - np.arange(n)).astype(np.float64)
    cols.append(np.clip(past2 / 8.0, 0.0, 2.0))
    cols.append(np.clip(fut2 / 8.0, 0.0, 2.0))

    diff_idx = DIFFICULTY_TO_IDX.get(str(difficulty).strip().lower(), 4)
    diff_oh = np.zeros((n, len(DIFFICULTY_NAMES)), dtype=np.float64)
    diff_oh[:, diff_idx] = 1.0
    pos = np.linspace(0.0, 1.0, n, dtype=np.float64) if n > 1 else np.zeros(n)
    b_span = max(float(b[-1] - b[0]), 1.0)
    b_pos = (b - b[0]) / b_span
    meter_val = min(float(meter), 30.0) / 30.0 if include_raw_meter else 0.0
    cols.extend(
        [
            np.full(n, meter_val, dtype=np.float64),
            np.full(n, min(float(bpm), 400.0) / 400.0, dtype=np.float64),
            np.full(n, min(float(density), 8.0) / 8.0, dtype=np.float64),
            pos,
            b_pos,
        ]
    )

    mat = np.concatenate(
        [c[:, np.newaxis] if c.ndim == 1 else c for c in cols] + [diff_oh],
        axis=1,
    )
    assert mat.shape == (n, RHYTHM_BASE_DIM), f"got {mat.shape}"
    return mat.astype(np.float32, copy=False)


def extract_pack_invariant_from_dt_beats(
    dt_beats: np.ndarray,
    *,
    n_steps: int,
    log_bpm_norm: float,
) -> np.ndarray:
    """Build broadcast 8-dim chart-level pack-invariant rhythm descriptors.

    Features are ``[log_bpm_norm, gap_q10, gap_q25, gap_q50, gap_q75, gap_q90,
    subdiv_fast_ratio, subdiv_eighth_ratio]``.
    """
    n = int(n_steps)
    if n == 0:
        return np.zeros((0, PACK_INVARIANT_RHYTHM_DIM), dtype=np.float32)
    db = np.asarray(dt_beats, dtype=np.float64).reshape(-1)
    db = db[np.isfinite(db)]
    if db.size > 0:
        db = np.maximum(db, 0.0)
        qs = np.log1p(np.quantile(db, (0.10, 0.25, 0.50, 0.75, 0.90)) * 4.0) / 4.0
        fast_ratio = float(np.mean(db <= _SUBDIV_FAST_MAX_BEAT))
        eighth_ratio = float(
            np.mean((db > _SUBDIV_FAST_MAX_BEAT) & (db <= _SUBDIV_EIGHTH_MAX_BEAT))
        )
    else:
        qs = np.zeros(5, dtype=np.float64)
        fast_ratio = 0.0
        eighth_ratio = 0.0
    vec = np.array(
        [
            float(log_bpm_norm),
            float(qs[0]),
            float(qs[1]),
            float(qs[2]),
            float(qs[3]),
            float(qs[4]),
            fast_ratio,
            eighth_ratio,
        ],
        dtype=np.float32,
    )
    return np.broadcast_to(vec[np.newaxis, :], (n, PACK_INVARIANT_RHYTHM_DIM)).copy()


def extract_pack_invariant_rhythm_features(
    beats: np.ndarray,
    *,
    bpm: float,
) -> np.ndarray:
    """Compute leak-free 8-dim pack-invariant difficulty descriptors from ``beats``."""
    b = np.asarray(beats, dtype=np.float64).reshape(-1)
    n = int(b.shape[0])
    if n == 0:
        return np.zeros((0, PACK_INVARIANT_RHYTHM_DIM), dtype=np.float32)
    bpm_clamped = min(max(float(bpm), 0.0), 400.0)
    log_bpm_norm = math.log1p(bpm_clamped) / _LOG1P_MAX_BPM
    dt_beats = np.maximum(np.diff(b), 0.0) if n > 1 else np.zeros(0, dtype=np.float64)
    return extract_pack_invariant_from_dt_beats(
        dt_beats, n_steps=n, log_bpm_norm=log_bpm_norm
    )


def build_step_rhythm_matrix(
    beats: np.ndarray,
    times_sec: np.ndarray,
    song_muq: np.ndarray,
    *,
    difficulty: str,
    meter: float,
    bpm: float,
    density: float,
    drop_raw_meter: bool = False,
    use_pack_invariant_rhythm: bool = False,
) -> np.ndarray:
    """Assemble full per-step rhythm matrix shared by pool build and live inference."""
    base_r = extract_rhythm_features(
        beats,
        times_sec,
        difficulty=difficulty,
        meter=float(meter),
        bpm=float(bpm),
        density=float(density),
        include_raw_meter=not bool(drop_raw_meter),
    )
    sus_r = extract_muq_sustain_scalars(song_muq, times_sec)
    parts = [base_r, sus_r]
    if use_pack_invariant_rhythm:
        parts.append(extract_pack_invariant_rhythm_features(beats, bpm=float(bpm)))
    return np.concatenate(parts, axis=1)


def extract_muq_sustain_scalars(
    song_muq: np.ndarray,
    times_sec: np.ndarray,
    *,
    hop_sec: float = constants.MEL_HOP_SEC,
    max_span_frames: int = 200,
) -> np.ndarray:
    """Compute exact 8-dim inter-onset MuQ sustain & contrast scalars per step."""
    n_frames = int(song_muq.shape[0])
    t = np.asarray(times_sec, dtype=np.float64)
    n = int(t.shape[0])
    if n == 0 or n_frames == 0:
        return np.zeros((n, MUQ_SUSTAIN_SCALAR_DIM), dtype=np.float32)

    idx = np.clip(np.rint(t / float(hop_sec)).astype(np.int64), 0, n_frames - 1)
    next_idx = np.empty_like(idx)
    if n > 1:
        next_idx[:-1] = idx[1:]
        next_idx[-1] = np.minimum(idx[-1] + 50, n_frames - 1)
    else:
        next_idx[0] = np.minimum(idx[0] + 50, n_frames - 1)

    pre_idx = np.clip(idx - 4, 0, n_frames - 1)
    span_end = np.clip(
        np.minimum(next_idx, idx + int(max_span_frames)), idx, n_frames - 1
    )
    mid_idx = (idx + span_end) // 2
    tail_idx = np.maximum(idx, span_end - 2)

    v_on = np.asarray(song_muq[idx], dtype=np.float32)
    v_pre = np.asarray(song_muq[pre_idx], dtype=np.float32)
    v_mid = np.asarray(song_muq[mid_idx], dtype=np.float32)
    v_tail = np.asarray(song_muq[tail_idx], dtype=np.float32)

    n_on = np.linalg.norm(v_on, axis=-1) + 1e-6
    n_pre = np.linalg.norm(v_pre, axis=-1) + 1e-6
    n_mid = np.linalg.norm(v_mid, axis=-1) + 1e-6
    n_tail = np.linalg.norm(v_tail, axis=-1) + 1e-6

    cos_mid = np.sum(v_on * v_mid, axis=-1) / (n_on * n_mid)
    cos_tail = np.sum(v_on * v_tail, axis=-1) / (n_on * n_tail)
    cos_pre = np.sum(v_on * v_pre, axis=-1) / (n_on * n_pre)
    ratio_mid = np.clip(n_mid / n_on, 0.0, 3.0)

    cur = np.stack([cos_mid, cos_tail, cos_pre, ratio_mid], axis=1).astype(np.float32)
    prev = np.zeros_like(cur)
    if n > 1:
        prev[1:] = cur[:-1]
    return np.concatenate([cur, prev], axis=1)


def extract_muq_unique_frames(
    song_muq: np.ndarray,
    unique_indices: np.ndarray,
) -> np.ndarray:
    """Pool ``(onset, post_minus_pre)`` MuQ embeddings via sparse frame gathers (no full-song copy)."""
    n_frames, dim = int(song_muq.shape[0]), int(song_muq.shape[1])
    u = np.asarray(unique_indices, dtype=np.int64)
    m = int(u.shape[0])
    if m == 0 or n_frames == 0:
        return np.zeros((m, 2 * dim), dtype=np.float16)

    def _mean_offsets(offsets: tuple[int, ...]) -> np.ndarray:
        acc = np.zeros((m, dim), dtype=np.float32)
        for off in offsets:
            idx = np.clip(u + off, 0, n_frames - 1)
            acc += song_muq[idx]
        acc *= 1.0 / float(len(offsets))
        return acc

    onset = _mean_offsets((-1, 0, 1))
    pre = _mean_offsets((-5, -3))
    post = _mean_offsets((3, 7, 11))
    delta = post - pre
    return np.concatenate([onset, delta], axis=1).astype(np.float16, copy=False)


def extract_slot48_step_features(
    arr: np.ndarray,
    beats: np.ndarray,
    *,
    name: str = "slot48",
    expected_channels: int | None = None,
    slots_per_beat: int = 48,
    max_span_slots: int = 192,
) -> np.ndarray:
    """Pool 48-slot/beat tensor ``(onset, pre, span_mean, span_tail, prev_span_mean)``."""
    b = np.asarray(beats, dtype=np.float64)
    n = int(b.shape[0])
    if arr.ndim != 3 or int(arr.shape[1]) != int(slots_per_beat):
        raise ValueError(
            f"Expected {name} shape (n_beats, {slots_per_beat}, C), got {arr.shape!r}"
        )
    c = int(arr.shape[2])
    if expected_channels is not None and c != int(expected_channels):
        raise ValueError(
            f"Expected {name} shape (n_beats, {slots_per_beat}, {expected_channels}), "
            f"got {arr.shape!r}"
        )
    flat = arr.reshape(-1, c)
    total_slots = int(flat.shape[0])
    if n == 0 or total_slots == 0:
        return np.zeros((n, 5 * c), dtype=np.float16)

    flat_f32 = np.asarray(flat, dtype=np.float32)
    csum = np.empty((total_slots + 1, c), dtype=np.float32)
    csum[0] = 0.0
    np.cumsum(flat_f32, axis=0, out=csum[1:])

    def _range_mean(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        s = np.clip(starts, 0, total_slots - 1)
        e = np.clip(ends, s + 1, total_slots)
        denom = (e - s).astype(np.float32)[:, np.newaxis]
        return (csum[e] - csum[s]) / denom

    s_idx = np.clip(
        np.rint(b * float(slots_per_beat)).astype(np.int64), 0, total_slots - 1
    )
    next_s = np.empty_like(s_idx)
    if n > 1:
        next_s[:-1] = s_idx[1:]
        next_s[-1] = np.minimum(s_idx[-1] + slots_per_beat, total_slots)
    else:
        next_s[0] = np.minimum(s_idx[0] + slots_per_beat, total_slots)

    onset = flat_f32[s_idx]
    pre = _range_mean(s_idx - 4, s_idx)
    span_end_idx = np.minimum(
        np.maximum(next_s, s_idx + 1), s_idx + int(max_span_slots)
    )
    span_mean = _range_mean(s_idx, span_end_idx)
    span_tail = _range_mean(np.maximum(s_idx, span_end_idx - 4), span_end_idx)
    prev_span_mean = np.zeros_like(span_mean)
    if n > 1:
        prev_span_mean[1:] = span_mean[:-1]

    return np.concatenate(
        [onset, pre, span_mean, span_tail, prev_span_mean], axis=1
    ).astype(np.float16, copy=False)


def extract_stems48_step_features(
    stems48: np.ndarray,
    beats: np.ndarray,
    *,
    slots_per_beat: int = 48,
    max_span_slots: int = 192,
) -> np.ndarray:
    """Pool 44.1 kHz Demucs stems48 ``(onset, pre, span_mean, span_tail, prev_span_mean)``."""
    return extract_slot48_step_features(
        stems48,
        beats,
        name="stems48",
        expected_channels=STEMS48_44K_DIM,
        slots_per_beat=slots_per_beat,
        max_span_slots=max_span_slots,
    )


def extract_accomp_hpss48_step_features(
    accomp_hpss48: np.ndarray,
    beats: np.ndarray,
    *,
    slots_per_beat: int = 48,
    max_span_slots: int = 192,
) -> np.ndarray:
    """Pool 4-ch vocal-free ``accomp_hpss48`` across ``(onset, pre, span, tail, prev)``."""
    return extract_slot48_step_features(
        accomp_hpss48,
        beats,
        name="accomp_hpss48",
        expected_channels=ACCOMP_HPSS48_DIM,
        slots_per_beat=slots_per_beat,
        max_span_slots=max_span_slots,
    )


def extract_spectral48_44k_step_features(
    spectral48_44k: np.ndarray,
    beats: np.ndarray,
    *,
    slots_per_beat: int = 48,
    max_span_slots: int = 192,
) -> np.ndarray:
    """Pool 48-ch 44.1 kHz ``spectral48_44k`` transients across 5 span windows."""
    return extract_slot48_step_features(
        spectral48_44k,
        beats,
        name="spectral48_44k",
        expected_channels=SPECTRAL48_44K_DIM,
        slots_per_beat=slots_per_beat,
        max_span_slots=max_span_slots,
    )


def extract_note_kind_targets(
    arrow_codes: np.ndarray,
    hold_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(kind_4, hold_active_after, is_jump)`` targets for a chart."""
    codes = np.asarray(arrow_codes, dtype=np.int64)
    n = int(codes.shape[0])
    kind = constants.ARROW_TO_NOTE_KIND[codes]
    kind_4 = np.where((kind >= 0) & (kind < 4), kind, -100).astype(np.int8, copy=False)

    hs = np.asarray(hold_states)
    hold_active_after = np.zeros(n, dtype=np.uint8)
    if n > 1:
        hold_active_after[:-1] = (np.any(hs[1:] > 0.5, axis=-1)).astype(np.uint8)
    is_jump = constants.IS_JUMP_CLASS[codes].astype(np.uint8, copy=False)
    return kind_4, hold_active_after, is_jump


@dataclasses.dataclass(frozen=True)
class ChartMeta:
    """Metadata for one chart stored in a :class:`Stage2AChartPool`."""

    offset: int
    length: int
    audio_path: str
    difficulty: str
    suite: str


class Stage2AChartPool:
    """Compact RAM-friendly deduplicated mmap feature pool for Stage-2A."""

    def __init__(self, pool_dir: str | pathlib.Path) -> None:
        self.pool_dir = pathlib.Path(pool_dir)
        meta_raw = json.loads((self.pool_dir / "meta.json").read_text(encoding="utf-8"))
        self.charts: list[ChartMeta] = [ChartMeta(**row) for row in meta_raw["charts"]]
        self.rhythm = np.load(self.pool_dir / "rhythm.npy", mmap_mode="r")
        self.muq_unique = np.load(self.pool_dir / "muq_unique.npy", mmap_mode="r")
        self.muq_row_idx = np.load(self.pool_dir / "muq_row_idx.npy", mmap_mode="r")
        self.stems = np.load(self.pool_dir / "stems.npy", mmap_mode="r")
        hpss_path = self.pool_dir / "accomp_hpss.npy"
        self.accomp_hpss: np.ndarray | None = (
            np.load(hpss_path, mmap_mode="r") if hpss_path.exists() else None
        )
        spec_path = self.pool_dir / "spectral.npy"
        self.spectral: np.ndarray | None = (
            np.load(spec_path, mmap_mode="r") if spec_path.exists() else None
        )
        self.kind = np.load(self.pool_dir / "kind.npy", mmap_mode="r")
        self.hold_active = np.load(self.pool_dir / "hold_active.npy", mmap_mode="r")
        self.is_jump = np.load(self.pool_dir / "is_jump.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.charts)


def _sidecar_stat_token(path: pathlib.Path | None) -> str:
    """Return a compact ``exists:size:mtime_ns`` fingerprint for a sidecar file."""
    if path is None:
        return "0:0:0"
    try:
        st = path.stat()
    except OSError:
        return "0:0:0"
    return f"1:{st.st_size}:{st.st_mtime_ns}"


def _validate_missing_sidecars(
    *,
    label: str,
    suffix: str,
    missing_songs: Sequence[str],
    total_songs: int,
    split_tag: str,
) -> None:
    """Fail loud if all or >5% of songs miss an enabled sidecar unless overridden."""
    n_miss = len(missing_songs)
    if n_miss <= 0 or total_songs <= 0:
        return
    sample = sorted(missing_songs)[:5]
    msg = (
        f"[stage2a-pool:{split_tag}] WARNING: missing {label} ({suffix}) for "
        f"{n_miss}/{total_songs} songs; sample={sample}"
    )
    print(msg, flush=True)
    allow_missing = os.environ.get(_ALLOW_MISSING_S2A_SIDECARS_ENV, "").strip() == "1"
    if not allow_missing and (
        n_miss == total_songs
        or (n_miss / max(1, total_songs)) > _MAX_MISSING_S2A_SIDECAR_RATIO
    ):
        raise FileNotFoundError(
            f"{msg}. Pre-extract '*{suffix}' sidecars before building the Stage-2A "
            f"pool with {label} enabled (set {_ALLOW_MISSING_S2A_SIDECARS_ENV}=1 "
            "only to explicitly override)."
        )


def _pool_signature(
    charts: Sequence[Any],
    split_tag: str,
    *,
    include_stems48: bool = True,
    include_accomp_hpss48: bool = False,
    include_spectral48_44k: bool = False,
    drop_raw_meter: bool = False,
    use_pack_invariant_rhythm: bool = False,
) -> str:
    h = hashlib.sha256()
    if (
        include_accomp_hpss48
        or include_spectral48_44k
        or drop_raw_meter
        or use_pack_invariant_rhythm
    ):
        header = (
            f"stage2a_v3_dedup|hpss={int(include_accomp_hpss48)}"
            f"|spec={int(include_spectral48_44k)}"
            f"|nometer={int(drop_raw_meter)}"
            f"|packinv={int(use_pack_invariant_rhythm)}"
            f"|{split_tag}|{len(charts)}"
        )
    else:
        header = f"stage2a_v2_dedup|{split_tag}|{len(charts)}"
    h.update(header.encode())
    song_tokens: dict[str, str] = {}
    for ch in charts:
        ap = str(ch.audio_path)
        diff = str(ch.difficulty)
        n = int(ch.n_steps)
        if ap not in song_tokens:
            parts: list[str] = []
            if include_stems48:
                parts.append(f"st={_sidecar_stat_token(resolve_stems48_44k_path(ap))}")
            if include_accomp_hpss48:
                parts.append(
                    f"hp={_sidecar_stat_token(resolve_accomp_hpss48_path(ap))}"
                )
            if include_spectral48_44k:
                parts.append(
                    f"sp={_sidecar_stat_token(resolve_spectral48_44k_path(ap))}"
                )
            song_tokens[ap] = ",".join(parts)
        h.update(f"|{ap}:{diff}:{n}:{song_tokens[ap]}".encode())
    return h.hexdigest()[:16]


def build_or_load_chart_pool(
    charts: Sequence[Any],
    *,
    cache_root: str | pathlib.Path,
    split_tag: str,
    include_accomp_hpss48: bool = False,
    include_spectral48_44k: bool = False,
    drop_raw_meter: bool = False,
    use_pack_invariant_rhythm: bool = False,
) -> Stage2AChartPool:
    """Build (once, song-grouped with unique-step MuQ dedup) or mmap-load a pool."""
    sig = _pool_signature(
        charts,
        split_tag,
        include_stems48=True,
        include_accomp_hpss48=include_accomp_hpss48,
        include_spectral48_44k=include_spectral48_44k,
        drop_raw_meter=drop_raw_meter,
        use_pack_invariant_rhythm=use_pack_invariant_rhythm,
    )
    pool_dir = pathlib.Path(cache_root) / f"{split_tag}_{sig}"
    done_marker = pool_dir / "DONE"
    if done_marker.exists() and (pool_dir / "meta.json").exists():
        return Stage2AChartPool(pool_dir)

    by_song: dict[str, list[int]] = {}
    for idx, ch in enumerate(charts):
        by_song.setdefault(str(ch.audio_path), []).append(idx)

    total_songs = len(by_song)
    song_hpss_paths: dict[str, pathlib.Path | None] = {}
    song_spec_paths: dict[str, pathlib.Path | None] = {}
    if include_accomp_hpss48:
        missing_hpss_songs: list[str] = []
        for song_path in by_song:
            hp = resolve_accomp_hpss48_path(song_path)
            song_hpss_paths[song_path] = hp
            if hp is None:
                missing_hpss_songs.append(song_path)
        _validate_missing_sidecars(
            label="accomp_hpss48",
            suffix=".accomp_hpss48.npy",
            missing_songs=missing_hpss_songs,
            total_songs=total_songs,
            split_tag=split_tag,
        )
    if include_spectral48_44k:
        missing_spec_songs: list[str] = []
        for song_path in by_song:
            sp = resolve_spectral48_44k_path(song_path)
            song_spec_paths[song_path] = sp
            if sp is None:
                missing_spec_songs.append(song_path)
        _validate_missing_sidecars(
            label="spectral48_44k",
            suffix=".spectral48_44k.npy",
            missing_songs=missing_spec_songs,
            total_songs=total_songs,
            split_tag=split_tag,
        )

    pool_dir.mkdir(parents=True, exist_ok=True)
    total_steps = sum(int(ch.n_steps) for ch in charts)
    r_dim = rhythm_feature_dim(use_pack_invariant_rhythm)

    # Pass 1 (in-memory timestamps only): count unique (song, 100Hz frame_idx) rows
    song_unique_frames: dict[str, np.ndarray] = {}
    total_unique = 0
    for song_path, chart_indices in by_song.items():
        all_idx = [
            np.rint(
                np.asarray(charts[i].times_sec, dtype=np.float64)
                / float(constants.MEL_HOP_SEC)
            ).astype(np.int64)
            for i in chart_indices
        ]
        uniq = (
            np.unique(np.concatenate(all_idx))
            if all_idx
            else np.zeros((0,), dtype=np.int64)
        )
        song_unique_frames[song_path] = uniq
        total_unique += int(uniq.shape[0])

    rhythm_mm = np.lib.format.open_memmap(
        pool_dir / "rhythm.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_steps, r_dim),
    )
    muq_unique_mm = np.lib.format.open_memmap(
        pool_dir / "muq_unique.npy",
        mode="w+",
        dtype=np.float16,
        shape=(total_unique, MUQ_POOLED_DIM),
    )
    muq_row_idx_mm = np.lib.format.open_memmap(
        pool_dir / "muq_row_idx.npy",
        mode="w+",
        dtype=np.int32,
        shape=(total_steps,),
    )
    stems_mm = np.lib.format.open_memmap(
        pool_dir / "stems.npy",
        mode="w+",
        dtype=np.float16,
        shape=(total_steps, STEMS_POOLED_DIM),
    )
    hpss_mm = (
        np.lib.format.open_memmap(
            pool_dir / "accomp_hpss.npy",
            mode="w+",
            dtype=np.float16,
            shape=(total_steps, ACCOMP_HPSS_POOLED_DIM),
        )
        if include_accomp_hpss48
        else None
    )
    spec_mm = (
        np.lib.format.open_memmap(
            pool_dir / "spectral.npy",
            mode="w+",
            dtype=np.float16,
            shape=(total_steps, SPECTRAL48_44K_POOLED_DIM),
        )
        if include_spectral48_44k
        else None
    )
    kind_mm = np.lib.format.open_memmap(
        pool_dir / "kind.npy", mode="w+", dtype=np.int8, shape=(total_steps,)
    )
    hact_mm = np.lib.format.open_memmap(
        pool_dir / "hold_active.npy", mode="w+", dtype=np.uint8, shape=(total_steps,)
    )
    jmp_mm = np.lib.format.open_memmap(
        pool_dir / "is_jump.npy", mode="w+", dtype=np.uint8, shape=(total_steps,)
    )

    offsets = np.zeros(len(charts), dtype=np.int64)
    cursor = 0
    for idx, ch in enumerate(charts):
        offsets[idx] = cursor
        cursor += int(ch.n_steps)

    meta_rows: list[dict[str, object]] = [{} for _ in range(len(charts))]
    missing_stems = 0
    missing_hpss = 0
    missing_spec = 0
    song_items: list[tuple[str, list[int], int]] = []
    uniq_cursor = 0
    for song_path, chart_indices in by_song.items():
        song_items.append((song_path, chart_indices, uniq_cursor))
        uniq_cursor += int(song_unique_frames[song_path].shape[0])

    def _process_song(item: tuple[str, list[int], int]) -> tuple[int, int, int]:
        song_path, chart_indices, u_off = item
        muq_path = resolve_muq_path(song_path)
        if muq_path is None:
            raise FileNotFoundError(f"Missing .muq.npy for {song_path}")
        song_muq = np.load(muq_path, mmap_mode="r")
        n_frames = int(song_muq.shape[0])

        uniq_raw = song_unique_frames[song_path]
        uniq_clamped = np.clip(uniq_raw, 0, max(0, n_frames - 1))
        m_u = int(uniq_raw.shape[0])
        muq_unique_mm[u_off : u_off + m_u] = extract_muq_unique_frames(
            song_muq, uniq_clamped
        )

        stems_path = resolve_stems48_44k_path(song_path)
        song_stems = (
            np.load(stems_path, mmap_mode="r") if stems_path is not None else None
        )
        miss_stems = 1 if song_stems is None else 0

        song_hpss: np.ndarray | None = None
        miss_hpss = 0
        if hpss_mm is not None:
            hpss_path = song_hpss_paths[song_path]
            if hpss_path is not None:
                song_hpss = np.load(hpss_path, mmap_mode="r")
            else:
                miss_hpss = 1

        song_spec: np.ndarray | None = None
        miss_spec = 0
        if spec_mm is not None:
            spec_path = song_spec_paths[song_path]
            if spec_path is not None:
                song_spec = np.load(spec_path, mmap_mode="r")
            else:
                miss_spec = 1

        suite = "id_mg" if "multigenre" in song_path.replace("\\", "/") else "allpad"
        for idx in chart_indices:
            ch = charts[idx]
            n = int(ch.n_steps)
            off = int(offsets[idx])
            beats = np.asarray(ch.beats, dtype=np.float64)
            times = np.asarray(ch.times_sec, dtype=np.float64)

            rhythm_mm[off : off + n] = build_step_rhythm_matrix(
                beats,
                times,
                song_muq,
                difficulty=str(ch.difficulty),
                meter=float(ch.meter),
                bpm=float(ch.bpm),
                density=float(ch.density),
                drop_raw_meter=drop_raw_meter,
                use_pack_invariant_rhythm=use_pack_invariant_rhythm,
            )

            f_idx = np.rint(times / float(constants.MEL_HOP_SEC)).astype(np.int64)
            rel_rows = np.searchsorted(uniq_raw, f_idx)
            muq_row_idx_mm[off : off + n] = (u_off + rel_rows).astype(np.int32)

            if song_stems is not None:
                stems_mm[off : off + n] = extract_stems48_step_features(
                    song_stems, beats
                )
            else:
                stems_mm[off : off + n] = 0.0

            if hpss_mm is not None:
                if song_hpss is not None:
                    hpss_mm[off : off + n] = extract_accomp_hpss48_step_features(
                        song_hpss, beats
                    )
                else:
                    hpss_mm[off : off + n] = 0.0

            if spec_mm is not None:
                if song_spec is not None:
                    spec_mm[off : off + n] = extract_spectral48_44k_step_features(
                        song_spec, beats
                    )
                else:
                    spec_mm[off : off + n] = 0.0

            k4, hact, is_jmp = extract_note_kind_targets(
                np.asarray(ch.arrow_codes),
                np.asarray(ch.hold_states),
            )
            kind_mm[off : off + n] = k4
            hact_mm[off : off + n] = hact
            jmp_mm[off : off + n] = is_jmp

            meta_rows[idx] = {
                "offset": off,
                "length": n,
                "audio_path": song_path,
                "difficulty": str(ch.difficulty),
                "suite": suite,
            }
        return miss_stems, miss_hpss, miss_spec

    t_build = time.perf_counter()
    n_songs = len(song_items)
    done_songs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for m_st, m_hp, m_sp in ex.map(_process_song, song_items):
            missing_stems += m_st
            missing_hpss += m_hp
            missing_spec += m_sp
            done_songs += 1
            if done_songs % 250 == 0 or done_songs == n_songs:
                dt = max(time.perf_counter() - t_build, 1e-6)
                miss_parts = [f"miss_stems={missing_stems}"]
                if include_accomp_hpss48:
                    miss_parts.append(f"miss_hpss={missing_hpss}")
                if include_spectral48_44k:
                    miss_parts.append(f"miss_spec={missing_spec}")
                print(
                    f"[stage2a-pool:{split_tag}] {done_songs}/{n_songs} songs "
                    f"({done_songs / dt:.1f} songs/s, {dt:.1f}s, {' '.join(miss_parts)})",
                    flush=True,
                )

    mms = [
        rhythm_mm,
        muq_unique_mm,
        muq_row_idx_mm,
        stems_mm,
        kind_mm,
        hact_mm,
        jmp_mm,
    ]
    if hpss_mm is not None:
        mms.append(hpss_mm)
    if spec_mm is not None:
        mms.append(spec_mm)
    for mm in mms:
        mm.flush()

    meta_payload: dict[str, object] = {
        "split_tag": split_tag,
        "total_steps": total_steps,
        "total_unique_muq_rows": total_unique,
        "missing_stems_songs": missing_stems,
        "charts": meta_rows,
    }
    if include_accomp_hpss48:
        meta_payload["missing_accomp_hpss_songs"] = missing_hpss
    if include_spectral48_44k:
        meta_payload["missing_spectral_songs"] = missing_spec
    if drop_raw_meter:
        meta_payload["drop_raw_meter"] = True
    if use_pack_invariant_rhythm:
        meta_payload["use_pack_invariant_rhythm"] = True
    (pool_dir / "meta.json").write_text(json.dumps(meta_payload), encoding="utf-8")
    done_marker.write_text("ok\n", encoding="utf-8")
    return Stage2AChartPool(pool_dir)
