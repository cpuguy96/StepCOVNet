"""Data structures, raw Stage-1 cache fingerprinting, and atomic ``.npz`` I/O."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import json
import pathlib
import tempfile
import typing
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import eval_cli_helpers
from stepcovnet.stage1.inference import phrase_consistency

RAW_SWEEP_SCHEMA = "raw_s1_sweep_v2"

__all__ = [
    "CachedChartRawS1",
    "CachedSongRawS1",
    "RAW_SWEEP_SCHEMA",
    "S1DecodeArm",
    "S1DecodeArmResult",
    "beat_grid_digest",
    "compute_raw_s1_fingerprint",
    "load_raw_s1_song_npz",
    "parse_lags_spec",
    "save_raw_s1_song_npz",
]


@dataclasses.dataclass(frozen=True)
class S1DecodeArm:
    """Pure-CPU Stage-1 post-processing decode arm evaluated over raw probs.

    Attributes:
        name: Human-readable arm label.
        threshold: Slot occupancy probability cutoff.
        subslot_offset_scale: Optional subslot offset scale.
        s1_phrase_consistency_alpha: Multi-bar phrase log-odds blend weight.
        s1_phrase_consistency_sim_threshold: Beat cosine similarity gate.
        s1_phrase_consistency_lags: Positive beat lags for phrase smoothing.
        s1_density_clamp_band: Optional per-chart density-band half-width.
        s1_density_clamp_max_shift: Max additive logit shift for density clamp.
        s1_gap4_nms_prob_cap: Optional intra-beat gap=4 NMS probability cap.
        s1_quiet_rel_db: Optional relative quiet-gap acoustic gate in dB.
        s1_quiet_window_sec: Half-width in seconds for quiet-gap RMS gate.
        allowed_slots_mode: Slot mask mode (``"default"``, ``"32nd"``, ``"all"``).
        filter_silence: Whether to apply the legacy digital-silence filter.
    """

    name: str
    threshold: float = 0.5
    subslot_offset_scale: float = 0.0
    s1_phrase_consistency_alpha: float = 0.0
    s1_phrase_consistency_sim_threshold: float = (
        phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD
    )
    s1_phrase_consistency_lags: tuple[int, ...] = phrase_consistency.DEFAULT_PHRASE_LAGS
    s1_density_clamp_band: float = 0.0
    s1_density_clamp_max_shift: float = 0.8
    s1_gap4_nms_prob_cap: float = 0.0
    s1_quiet_rel_db: float | None = None
    s1_quiet_window_sec: float = 0.25
    allowed_slots_mode: str = "default"
    filter_silence: bool = True


@dataclasses.dataclass(frozen=True)
class CachedChartRawS1:
    """Raw pre-postprocessing Stage-1 outputs for one chart.

    Attributes:
        difficulty: Chart difficulty label.
        meter: Chart numeric meter.
        target_density: Grid-adjusted target steps per beat.
        probs: Raw float32 ``(n_beats, 48)`` slot probabilities.
        offsets: Optional float32 ``(n_beats, 48)`` subslot offset predictions.
        eff_allowed_slots: Default BPM-resolved allowed slot indices (or ``None``).
        target_n_steps: Fallback top-k target step count.
        gt_times_sec: Ground-truth step timestamps in seconds.
    """

    difficulty: str
    meter: int
    target_density: float
    probs: np.ndarray
    offsets: np.ndarray | None
    eff_allowed_slots: tuple[int, ...] | None
    target_n_steps: int
    gt_times_sec: np.ndarray


@dataclasses.dataclass(frozen=True)
class CachedSongRawS1:
    """Raw pre-postprocessing Stage-1 bundle for one song.

    Attributes:
        song_key: Unique ``bundle/id`` song identifier.
        audio_path: Source audio path (metadata only during cached CPU sweeps).
        adj_grid: Downbeat-phase-aligned :class:`beat_tracking.BeatGrid`.
        min_time_sec: Optional minimum onset timestamp after left-padding.
        lag_sims: Precomputed float32 ``(n_beats, max_lag)`` beat cosine similarities.
        valid_row: Bool mask ``(n_beats,)`` of valid finite non-zero beat features.
        rms_env: Optional cached ``(rms_values, rms_times, ref_rms)`` audio RMS
            envelope matching :func:`onset_envelope.load_audio_rms_envelope`.
        charts: Tuple of :class:`CachedChartRawS1` entries for this song.
    """

    song_key: str
    audio_path: str
    adj_grid: beat_tracking.BeatGrid
    min_time_sec: float | None
    lag_sims: np.ndarray
    valid_row: np.ndarray
    rms_env: tuple[np.ndarray, np.ndarray, float] | None
    charts: tuple[CachedChartRawS1, ...]


@dataclasses.dataclass(frozen=True)
class S1DecodeArmResult:
    """Micro-averaged CPU evaluation result for one :class:`S1DecodeArm`.

    Attributes:
        arm: Evaluated :class:`S1DecodeArm`.
        ev_f1_20ms: Pooled micro-averaged event F1 at ±20 ms.
        ev_f1_50ms: Pooled micro-averaged event F1 at ±50 ms.
        delta_20ms_bps: Basis-point delta of ``ev_f1_20ms`` vs baseline arm 0.
        delta_50ms_bps: Basis-point delta of ``ev_f1_50ms`` vs baseline arm 0.
        n_pred: Total predicted steps across all charts.
        n_gt: Total ground-truth steps across all charts.
        dens_ratio: ``n_pred / n_gt`` ratio (``0.0`` when ``n_gt == 0``).
        onset_changed_pct: Symmetric onset-difference rate vs baseline arm 0
            (``100 * (FP + FN) / max(|pred| + |base|, 1)``, in ``[0, 100]``).
        n_charts_changed: Number of charts with any onset change vs baseline arm 0.
        n_charts: Total charts evaluated.
        elapsed_ms: Wall-clock CPU decode + match time in milliseconds.
    """

    arm: S1DecodeArm
    ev_f1_20ms: float
    ev_f1_50ms: float
    delta_20ms_bps: float
    delta_50ms_bps: float
    n_pred: int
    n_gt: int
    dens_ratio: float
    onset_changed_pct: float
    n_charts_changed: int
    n_charts: int
    elapsed_ms: float


def beat_grid_digest(beat_times: np.ndarray | collections.abc.Sequence[float]) -> str:
    """Return a deterministic 24-hex-char SHA-256 digest of ``beat_times``."""
    arr = np.ascontiguousarray(
        np.asarray(beat_times, dtype=np.float64).reshape(-1), dtype=np.float64
    )
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


def parse_lags_spec(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated positive beat-lag specification like ``'4,8,16'``.

    Args:
        raw: Comma-separated positive integer lag string.

    Returns:
        Tuple of positive integer beat lags.

    Raises:
        ValueError: If ``raw`` is empty or contains non-positive/non-integer tokens.
    """
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Expected comma-separated positive lags, got {raw!r}")
    lags = tuple(int(p) for p in parts)
    if any(lag <= 0 for lag in lags):
        raise ValueError(f"All phrase lags must be > 0, got {lags!r}")
    return lags


def compute_raw_s1_fingerprint(
    *,
    onset_paths: collections.abc.Sequence[str],
    onset_weights: collections.abc.Sequence[float] | None,
    beat_tracker: str,
    snap_beats: bool,
    mode: str,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = 0,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    onset_combiner_path: str | None = None,
    struct_bar_flags: collections.abc.Sequence[bool] | None = None,
    data_root: pathlib.Path | None = None,
    max_lag: int = phrase_consistency.DEFAULT_MAX_PRECOMPUTED_LAG,
) -> str:
    """Return a cache fingerprint for raw neural Stage-1 outputs (excluding post-proc knobs)."""
    resolved = []
    auto_sb_flags: list[bool] = []
    for raw_path in onset_paths:
        path = pathlib.Path(raw_path)
        stat_path = (
            (data_root / path)
            if (data_root is not None and not path.is_absolute())
            else path
        )
        tag = (
            f"{stat_path.stat().st_mtime_ns}:{stat_path.stat().st_size}"
            if stat_path.is_file()
            else "missing"
        )
        resolved.append(f"{path.as_posix()}@{tag}")
        if struct_bar_flags is None:
            auto_sb_flags.append(eval_cli_helpers.checkpoint_uses_struct_bar(stat_path))
    sb_flags = (
        [bool(f) for f in struct_bar_flags]
        if struct_bar_flags is not None
        else auto_sb_flags
    )
    payload: dict[str, Any] = {
        "schema": RAW_SWEEP_SCHEMA,
        "onset_paths": resolved,
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else [],
        "beat_tracker": str(beat_tracker),
        "snap_beats": bool(snap_beats),
        "mode": str(mode),
        "s1_bar_phase_tta": bool(s1_bar_phase_tta),
        "s1_beat_vocab_blend_weight": float(s1_beat_vocab_blend_weight),
        "s1_beat_hmm_alpha": float(s1_beat_hmm_alpha),
        "s1_beat_card_weight": float(s1_beat_card_weight),
        "struct_bar_flags": sb_flags,
        "max_lag": int(max_lag),
    }
    if int(s1_intro_preroll_beats) > 0:
        payload["s1_intro_preroll_beats"] = int(s1_intro_preroll_beats)
        payload["intro_splice_v"] = 3
    if onset_combiner_path:
        c_path = pathlib.Path(onset_combiner_path)
        c_stat_path = (
            (data_root / c_path)
            if (data_root is not None and not c_path.is_absolute())
            else c_path
        )
        c_tag = (
            f"{c_stat_path.stat().st_mtime_ns}:{c_stat_path.stat().st_size}"
            if c_stat_path.is_file()
            else "missing"
        )
        payload["onset_combiner_path"] = f"{c_path.as_posix()}@{c_tag}"
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def save_raw_s1_song_npz(path: pathlib.Path, song: CachedSongRawS1) -> None:
    """Atomically save a :class:`CachedSongRawS1` bundle to an uncompressed ``.npz`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": RAW_SWEEP_SCHEMA,
        "song_key": song.song_key,
        "audio_path": song.audio_path,
        "bpm": float(song.adj_grid.bpm),
        "tracker": str(song.adj_grid.tracker),
        "min_time_sec": song.min_time_sec,
        "has_rms_env": song.rms_env is not None,
        "rms_ref": float(song.rms_env[2]) if song.rms_env is not None else 0.0,
        "charts": [
            {
                "difficulty": ch.difficulty,
                "meter": int(ch.meter),
                "target_density": float(ch.target_density),
                "has_offsets": ch.offsets is not None,
                "eff_allowed_slots": (
                    list(ch.eff_allowed_slots)
                    if ch.eff_allowed_slots is not None
                    else None
                ),
                "target_n_steps": int(ch.target_n_steps),
            }
            for ch in song.charts
        ],
    }
    arrays: dict[str, np.ndarray] = {
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        "beat_times": np.asarray(song.adj_grid.beat_times, dtype=np.float64),
        "downbeat_times": np.asarray(song.adj_grid.downbeat_times, dtype=np.float64),
        "lag_sims": np.asarray(song.lag_sims, dtype=np.float32),
        "valid_row": np.asarray(song.valid_row, dtype=bool),
    }
    if song.rms_env is not None:
        arrays["rms_values"] = np.asarray(song.rms_env[0], dtype=np.float64)
        arrays["rms_times"] = np.asarray(song.rms_env[1], dtype=np.float64)
    for idx, ch in enumerate(song.charts):
        arrays[f"probs_{idx}"] = np.asarray(ch.probs, dtype=np.float32)
        arrays[f"gt_times_{idx}"] = np.asarray(ch.gt_times_sec, dtype=np.float64)
        if ch.offsets is not None:
            arrays[f"offsets_{idx}"] = np.asarray(ch.offsets, dtype=np.float32)

    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp.npz",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            typing.cast(Any, np.savez)(tmp_file, **arrays)
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load_raw_s1_song_npz(path: pathlib.Path) -> CachedSongRawS1:
    """Load a :class:`CachedSongRawS1` bundle saved by :func:`save_raw_s1_song_npz`.

    Args:
        path: Path to the ``.npz`` bundle.

    Returns:
        Deserialized :class:`CachedSongRawS1` bundle.

    Raises:
        ValueError: If the archive schema does not match :data:`RAW_SWEEP_SCHEMA`.
    """
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
        if meta.get("schema") != RAW_SWEEP_SCHEMA:
            raise ValueError(
                f"Unsupported raw Stage-1 cache schema {meta.get('schema')!r}; "
                f"expected {RAW_SWEEP_SCHEMA!r}"
            )
        grid = beat_tracking.BeatGrid(
            beat_times=np.asarray(z["beat_times"], dtype=np.float64),
            downbeat_times=np.asarray(z["downbeat_times"], dtype=np.float64),
            bpm=float(meta["bpm"]),
            tracker=str(meta["tracker"]),
        )
        rms_env: tuple[np.ndarray, np.ndarray, float] | None = None
        if bool(meta.get("has_rms_env", False)):
            rms_env = (
                np.asarray(z["rms_values"], dtype=np.float64),
                np.asarray(z["rms_times"], dtype=np.float64),
                float(meta["rms_ref"]),
            )
        charts: list[CachedChartRawS1] = []
        for idx, ch_meta in enumerate(meta["charts"]):
            raw_slots = ch_meta["eff_allowed_slots"]
            charts.append(
                CachedChartRawS1(
                    difficulty=str(ch_meta["difficulty"]),
                    meter=int(ch_meta["meter"]),
                    target_density=float(ch_meta["target_density"]),
                    probs=np.asarray(z[f"probs_{idx}"], dtype=np.float32),
                    offsets=(
                        np.asarray(z[f"offsets_{idx}"], dtype=np.float32)
                        if bool(ch_meta["has_offsets"])
                        else None
                    ),
                    eff_allowed_slots=(
                        tuple(int(s) for s in raw_slots)
                        if raw_slots is not None
                        else None
                    ),
                    target_n_steps=int(ch_meta["target_n_steps"]),
                    gt_times_sec=np.asarray(z[f"gt_times_{idx}"], dtype=np.float64),
                )
            )
        return CachedSongRawS1(
            song_key=str(meta["song_key"]),
            audio_path=str(meta["audio_path"]),
            adj_grid=grid,
            min_time_sec=(
                None if meta["min_time_sec"] is None else float(meta["min_time_sec"])
            ),
            lag_sims=np.asarray(z["lag_sims"], dtype=np.float32),
            valid_row=np.asarray(z["valid_row"], dtype=bool),
            rms_env=rms_env,
            charts=tuple(charts),
        )
