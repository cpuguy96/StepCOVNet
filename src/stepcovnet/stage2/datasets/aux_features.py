"""Auxiliary step feature construction and song-grouped cache precomputation."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import gc
import mmap
import os
import pathlib
import threading
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    import threadpoolctl
except ImportError:  # pragma: no cover - optional dependency guard
    threadpoolctl = None  # type: ignore[assignment]

from stepcovnet.stage2 import (
    config,
    constants,
    hold_state,
    motif,
    motif_audio,
    motif_index,
)
from stepcovnet.stage2.datasets import (
    audio,
    aux_checkpoint,
    aux_disk_cache,
    aux_pooled_stream,
    aux_ram_cache,
    aux_shard_reuse,
)
from stepcovnet.stage2.datasets import chart as chart_mod

AUX_NUM_WORKERS_ENV_VAR = "STEPCOVNET_AUX_NUM_WORKERS"
DEFAULT_MAX_AUTO_WORKERS = 4


def _resolve_aux_num_workers(
    num_workers: int,
    dataset_config: config.SelectionDatasetConfig,
    n_groups: int,
) -> int:
    """Resolve sequential-friendly I/O worker count for aux cache warmup.

    Defaults to ``<= 4`` concurrent song readers (avoiding overlayfs/disk
    thrashing observed at 16 threads: ``b=17, wa=46%, bi=35 MB/s``) while
    honoring explicit ``num_workers > 0`` or ``STEPCOVNET_AUX_NUM_WORKERS``.
    """
    if int(num_workers) > 0:
        eff = int(num_workers)
    else:
        raw_env = os.environ.get(AUX_NUM_WORKERS_ENV_VAR, "").strip()
        env_workers: int | None = None
        if raw_env:
            try:
                parsed = int(raw_env)
            except ValueError:
                parsed = 0
            if parsed > 0:
                env_workers = parsed
            else:
                warnings.warn(
                    f"Ignoring invalid {AUX_NUM_WORKERS_ENV_VAR}={raw_env!r}; "
                    f"using default max {DEFAULT_MAX_AUTO_WORKERS}.",
                    UserWarning,
                    stacklevel=2,
                )
        if env_workers is not None:
            eff = env_workers
        else:
            eff = min(
                DEFAULT_MAX_AUTO_WORKERS,
                max(1, os.cpu_count() or 1),
                max(1, int(dataset_config.lazy_audio_cache_size) // 4),
            )
    return min(max(1, eff), max(1, int(n_groups)))


def _aux_cache_key(
    dataset_config: config.SelectionDatasetConfig,
    mirror_mode: int,
) -> tuple[Any, ...]:
    """Build hashable cache key for clean per-(chart, mirror_mode) aux features.

    Args:
        dataset_config: Feature flags controlling included aux columns.
        mirror_mode: Mirror symmetry index ``0..3``.

    Returns:
        Hashable tuple uniquely identifying the aux feature specification.
    """
    return (
        int(mirror_mode),
        bool(dataset_config.use_beat_phase),
        bool(dataset_config.use_hold_state_input),
        bool(dataset_config.use_panel_recency_input),
        bool(dataset_config.use_difficulty_input),
        bool(dataset_config.use_density_input),
        bool(dataset_config.use_mert_accent_input),
        int(dataset_config.audio_radius) if dataset_config.use_mert_accent_input else 0,
        bool(dataset_config.use_motif_input),
        int(dataset_config.motif_version) if dataset_config.use_motif_input else 0,
        (
            float(dataset_config.motif_min_lag_beats)
            if dataset_config.use_motif_input
            else 0.0
        ),
        (
            float(dataset_config.motif_min_sim)
            if dataset_config.use_motif_input
            else 0.0
        ),
        (
            int(dataset_config.active_motif_top_k)
            if dataset_config.use_motif_input
            else 0
        ),
        (
            dataset_config.active_motif_fallback_min_lag_beats
            if dataset_config.use_motif_input
            else None
        ),
        bool(dataset_config.use_foot_stance_input),
        bool(dataset_config.use_sustain_to_next_input),
        (
            int(dataset_config.audio_radius)
            if dataset_config.use_sustain_to_next_input
            else 0
        ),
        bool(dataset_config.use_future_rhythm_lookahead),
        bool(dataset_config.use_local_audio_sim_input),
        (
            int(dataset_config.audio_radius)
            if dataset_config.use_local_audio_sim_input
            else 0
        ),
        bool(dataset_config.use_drum_local_sim_input),
        bool(dataset_config.use_chroma_contour_sim_input),
    )


def build_aux_features(
    chart: chart_mod.SelectionChart,
    dataset_config: config.SelectionDatasetConfig,
    *,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    skip_dynamic_cols: bool = False,
    precomputed_frame_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Build per-step auxiliary scalar feature matrix ``(N, aux_dim)``.

    Clean (``audio_corruption == "none"``) matrices are cached per
    ``(dataset_config_key, mirror_mode)`` on ``chart`` so training epochs do
    not recompute full-chart motif/hold features on every sampled step.

    Args:
        chart: Loaded :class:`SelectionChart`.
        dataset_config: Feature flags controlling included columns.
        mirror_mode: Optional mirror symmetry applied to ``hold_states``,
            ``panel_recency``, and causal ``motif`` features when enabled.
        audio_corruption: Grounding corruption mode applied to audio-derived
            ``mert_accent`` and ``motif`` columns.
        corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.
        skip_dynamic_cols: When True (free-run decode), leave autoregressive
            dynamic columns (``hold_states``, ``panel_recency``, ``motif``,
            ``foot_stance``) zero-filled instead of computing them on dummy
            codes; never shares the full-matrix cache slot.
        precomputed_frame_norms: Optional ``(F,)`` float32 song frame L2 norms
            shared across charts of the same song.

    Returns:
        Float32 array of shape ``(N, dataset_config.aux_dim)``.
    """
    mode_corr = str(audio_corruption).strip().lower()
    cache_key: tuple[Any, ...] | None = None
    if mode_corr == constants.GROUNDING_NONE:
        base_key = _aux_cache_key(dataset_config, mirror_mode)
        if skip_dynamic_cols:
            cached = aux_ram_cache.aux_cache_get(chart, base_key)
            if cached is not None:
                return cached
            cache_key = (base_key, "skip_dyn")
        else:
            cache_key = base_key
        cached = aux_ram_cache.aux_cache_get(chart, cache_key)
        if cached is not None:
            return cached

    n = chart.n_steps
    cols: list[np.ndarray] = [
        chart.delta_beat_prev[:, np.newaxis],
        chart.delta_beat_next[:, np.newaxis],
    ]
    if dataset_config.use_beat_phase:
        cols.append(chart.beat_phase[:, np.newaxis])
    if dataset_config.use_hold_state_input:
        if skip_dynamic_cols:
            cols.append(np.zeros((n, constants.N_PANELS), dtype=np.float32))
        else:
            hs = hold_state.mirror_panel_features(chart.hold_states, mirror_mode)
            cols.append(hs.astype(np.float32, copy=False))
    if dataset_config.use_panel_recency_input:
        if skip_dynamic_cols:
            cols.append(np.zeros((n, constants.N_PANELS), dtype=np.float32))
        else:
            pr = (
                chart.panel_recency
                if chart.panel_recency is not None
                else hold_state.compute_causal_panel_recency(
                    chart.arrow_codes, chart.beats
                )
            )
            pr = hold_state.mirror_panel_features(pr, mirror_mode)
            cols.append(pr.astype(np.float32, copy=False))
    if dataset_config.use_difficulty_input:
        meter_col = np.full(
            (n, 1), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32
        )
        bpm_col = np.full(
            (n, 1), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32
        )
        cols.extend([meter_col, bpm_col])
    if dataset_config.use_density_input:
        density_col = np.full(
            (n, 1), min(float(chart.density), 8.0) / 8.0, dtype=np.float32
        )
        cols.append(density_col)
    if dataset_config.use_mert_accent_input:
        accent = chart.get_mert_accent_features(
            radius=dataset_config.audio_radius,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
            precomputed_frame_norms=precomputed_frame_norms,
        )
        cols.append(accent)
    if dataset_config.use_motif_input:
        if skip_dynamic_cols:
            cols.append(
                np.zeros((n, dataset_config.motif_feature_dim), dtype=np.float32)
            )
        else:
            motif_idx = chart.get_motif_index(
                min_lag_beats=dataset_config.motif_min_lag_beats,
                min_sim=dataset_config.motif_min_sim,
                top_k=dataset_config.active_motif_top_k,
                fallback_min_lag_beats=dataset_config.active_motif_fallback_min_lag_beats,
                audio_corruption=mode_corr,
                corruption_seed=corruption_seed,
            )
            mirrored_codes = chart.get_mirrored_arrow_codes(mirror_mode)
            motif_feats = motif.compute_motif_features_sequence(
                mirrored_codes,
                motif_idx,
                min_sim=dataset_config.motif_min_sim,
                version=dataset_config.motif_version,
            )
            cols.append(motif_feats)
    if dataset_config.use_foot_stance_input:
        if skip_dynamic_cols:
            cols.append(np.zeros((n, constants.FOOT_STANCE_DIM), dtype=np.float32))
        else:
            fs = (
                chart.foot_stance
                if chart.foot_stance is not None
                else hold_state.compute_causal_foot_stance(
                    chart.arrow_codes, chart.beats, chart.times_sec
                )
            )
            fs = hold_state.mirror_foot_stance_features(fs, mirror_mode)
            cols.append(fs.astype(np.float32, copy=False))
    if dataset_config.use_sustain_to_next_input:
        s2n = chart.get_sustain_to_next_features(
            radius=dataset_config.audio_radius,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
        )
        cols.append(s2n)
    if dataset_config.use_future_rhythm_lookahead:
        cols.append(
            motif.compute_future_rhythm_lookahead_features(
                chart.delta_beat_prev,
                chart.delta_beat_next,
            )
        )
    if dataset_config.use_local_audio_sim_input:
        cols.append(
            chart.get_local_audio_sim_features(
                radius=dataset_config.audio_radius,
                audio_corruption=mode_corr,
                corruption_seed=corruption_seed,
            )
        )
    if dataset_config.use_drum_local_sim_input:
        cols.append(
            chart.get_drum_local_sim_features(
                audio_corruption=mode_corr,
                corruption_seed=corruption_seed,
            )
        )
    if dataset_config.use_chroma_contour_sim_input:
        cols.append(
            chart.get_chroma_contour_sim_features(
                audio_corruption=mode_corr,
                corruption_seed=corruption_seed,
            )
        )
    out = np.concatenate(cols, axis=-1).astype(np.float32, copy=False)
    if cache_key is not None:
        aux_ram_cache.aux_cache_record(chart, cache_key, out)
    return out


def sample_tempo_octave_scale(
    bpm: float,
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
) -> float:
    """Sample a tempo-octave beat-grid scale in ``{0.5, 1.0, 2.0}`` for Stage-2.

    Args:
        bpm: Original chart tempo in BPM.
        dataset_config: Dataset config providing ``tempo_octave_aug_prob`` and
            BPM eligibility thresholds.
        rng: NumPy random generator.

    Returns:
        Beat/BPM scale factor: ``0.5`` (half-time grid), ``2.0`` (double-time
        grid), or ``1.0`` (identity).
    """
    prob = float(dataset_config.tempo_octave_aug_prob)
    if prob <= 0.0 or float(rng.random()) >= prob:
        return 1.0
    bpm_val = float(bpm)
    if bpm_val <= 0.0:
        return 1.0
    can_half = bpm_val >= float(dataset_config.tempo_octave_half_min_bpm) and (
        bpm_val * 0.5 >= 40.0
    )
    can_double = bpm_val <= float(dataset_config.tempo_octave_double_max_bpm) and (
        bpm_val * 2.0 <= 400.0
    )
    if can_half and can_double:
        return 0.5 if float(rng.random()) < 0.5 else 2.0
    if can_half:
        return 0.5
    if can_double:
        return 2.0
    return 1.0


def compute_scaled_beat_deltas(
    beats: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact scaled ``(beats, delta_beat_prev, delta_beat_next)`` without pre-clipping.

    Args:
        beats: Unclipped float64 beat timeline of shape ``(N,)``.
        scale: Beat/BPM multiplier (``0.5`` or ``2.0``).

    Returns:
        Tuple ``(scaled_beats, delta_beat_prev, delta_beat_next)`` where deltas
        are clipped to ``[0.0, constants.MAX_DELTA_BEATS]`` *after* scaling.
    """
    scaled_beats = np.asarray(beats, dtype=np.float64) * float(scale)
    n = int(scaled_beats.shape[0])
    dprev = np.zeros(n, dtype=np.float32)
    dnext = np.zeros(n, dtype=np.float32)
    if n > 1:
        diffs = np.clip(
            np.maximum(0.0, np.diff(scaled_beats)),
            0.0,
            float(constants.MAX_DELTA_BEATS),
        ).astype(np.float32)
        dprev[1:] = diffs
        dnext[:-1] = diffs
    return scaled_beats, dprev, dnext


def _rescale_log1p_lag(
    encoded_lag: np.ndarray,
    valid_mask: np.ndarray,
    scale: float,
    max_lag: float = 256.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rescale ``log1p(lag) / log1p(max_lag)`` features by ``scale``."""
    denom = float(np.log1p(max_lag))
    raw_lag = np.expm1(
        np.clip(encoded_lag.astype(np.float64, copy=False), 0.0, 1.0) * denom
    )
    scaled_lag = np.maximum(0.0, raw_lag * float(scale))
    rescaled = np.clip(np.log1p(scaled_lag) / denom, 0.0, 1.0).astype(np.float32)
    return np.where(valid_mask, rescaled, 0.0).astype(np.float32), scaled_lag


def apply_tempo_octave_to_motif_v3(
    cand_feats: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """Transform beat-dependent ``motif_v3`` candidate features under ``0.5x`` / ``2x``.

    Updates ``cand_feats[..., 2]`` (``lag_scaled``) and, when rhythm-context
    columns are present, ``cand_feats[..., 58]`` (``same_bar_phase``) without
    mutating the cached candidate array.
    """
    sc = float(scale)
    if sc == 1.0 or cand_feats.size == 0 or cand_feats.shape[-1] < 3:
        return cand_feats
    out = np.array(cand_feats, dtype=np.float32, copy=True)
    valid = out[..., 0] > 0.5
    new_lag_enc, scaled_lag = _rescale_log1p_lag(out[..., 2], valid, sc)
    out[..., 2] = new_lag_enc
    if out.shape[-1] > 58:
        b_diff = np.mod(scaled_lag, 4.0)
        same_bar = valid & (np.minimum(b_diff, 4.0 - b_diff) <= 0.125)
        out[..., 58] = same_bar.astype(np.float32)
    return out


def apply_tempo_octave_to_aux(
    chart_aux: np.ndarray,
    chart: chart_mod.SelectionChart,
    dataset_config: config.SelectionDatasetConfig,
    *,
    scale: float,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Transform ALL beat-grid-dependent Stage-2 aux columns under ``0.5x`` / ``2x``.

    Recomputes unclipped ``delta_beat_prev`` / ``delta_beat_next``, ``beat_phase``,
    ``panel_recency``, ``bpm``, ``density``, ``motif`` lag columns, ``foot_stance``,
    ``sustain_to_next[:, 2:6]``, and ``future_rhythm_lookahead`` without mutating
    cached ``chart_aux``.

    Args:
        chart_aux: Precomputed auxiliary matrix of shape ``(N, aux_dim)``.
        chart: Source :class:`SelectionChart`.
        dataset_config: Feature flags matching ``chart_aux`` column layout.
        scale: Beat/BPM scale factor (``1.0`` returns ``chart_aux`` unchanged;
            ``0.5`` halves BPM/beat deltas and doubles beat density; ``2.0``
            doubles BPM/beat deltas and halves beat density).
        mirror_mode: Mirror symmetry index ``0..3`` matching ``chart_aux``.

    Returns:
        Float32 array of shape ``(N, aux_dim)`` with octave-adjusted columns.
    """
    sc = float(scale)
    if sc == 1.0 or chart_aux.shape[0] == 0:
        return chart_aux
    out = np.array(chart_aux, dtype=np.float32, copy=True)
    scaled_beats, scaled_dprev, scaled_dnext = compute_scaled_beat_deltas(
        chart.beats, sc
    )
    out[:, 0] = scaled_dprev
    out[:, 1] = scaled_dnext
    col = 2
    if dataset_config.use_beat_phase:
        out[:, col] = np.mod(scaled_beats, 1.0).astype(np.float32)
        col += 1
    if dataset_config.use_hold_state_input:
        col += constants.N_PANELS
    if dataset_config.use_panel_recency_input:
        pr = hold_state.compute_causal_panel_recency(chart.arrow_codes, scaled_beats)
        out[:, col : col + constants.N_PANELS] = hold_state.mirror_panel_features(
            pr, mirror_mode
        ).astype(np.float32, copy=False)
        col += constants.N_PANELS
    if dataset_config.use_difficulty_input:
        # [meter_col, bpm_col]
        out[:, col + 1] = np.float32(min(float(chart.bpm) * sc, 400.0) / 400.0)
        col += 2
    if dataset_config.use_density_input:
        out[:, col] = np.float32(min(float(chart.density) / sc, 8.0) / 8.0)
        col += 1
    if dataset_config.use_mert_accent_input:
        col += constants.MERT_ACCENT_DIM
    if dataset_config.use_motif_input:
        m_dim = int(dataset_config.motif_feature_dim)
        v1 = out[:, col] > 0.5
        out[:, col + 2], _ = _rescale_log1p_lag(out[:, col + 2], v1, sc)
        if m_dim >= 48:
            v2 = out[:, col + 44] > 0.5
            out[:, col + 47], _ = _rescale_log1p_lag(out[:, col + 47], v2, sc)
        col += m_dim
    if dataset_config.use_foot_stance_input:
        fs = hold_state.compute_causal_foot_stance(
            chart.arrow_codes, scaled_beats, chart.times_sec
        )
        out[:, col : col + constants.FOOT_STANCE_DIM] = (
            hold_state.mirror_foot_stance_features(fs, mirror_mode).astype(
                np.float32, copy=False
            )
        )
        col += constants.FOOT_STANCE_DIM
    if dataset_config.use_sustain_to_next_input:
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        dn_scaled = (np.log1p(scaled_dnext) / denom).astype(np.float32)
        n_steps = int(out.shape[0])
        out[:, col + 2] = dn_scaled
        out[:, col + 3] = 0.0
        out[:, col + 4] = 0.0
        if n_steps > 1:
            out[:-1, col + 3] = dn_scaled[1:]
        if n_steps > 2:
            out[:-2, col + 4] = dn_scaled[2:]
        out[:, col + 5] = (
            (scaled_dprev > 0.0) & (scaled_dprev <= 0.26) & (scaled_dnext >= 0.75)
        ).astype(np.float32)
        col += constants.SUSTAIN_TO_NEXT_DIM
    if dataset_config.use_future_rhythm_lookahead:
        fr_dim = constants.FUTURE_RHYTHM_LOOKAHEAD_DIM
        out[:, col : col + fr_dim] = motif.compute_future_rhythm_lookahead_features(
            scaled_dprev, scaled_dnext
        )
    return out


def _materialize_song_audio(raw_audio: np.ndarray | None) -> np.ndarray | None:
    """Materialize an mmap'd song array via sequential read instead of 4 KiB faults.

    On WSL2 9P mounts (``/mnt/*``) and multi-threaded SSD precompute, copying an
    ``np.memmap`` via ``np.array(..., copy=True)`` triggers serial 4 KiB page
    faults (and ``mmap_lock`` contention), whereas sequential ``np.load`` reads
    in large chunks (~9x faster on 9P).

    Args:
        raw_audio: Song feature array (possibly ``np.memmap``) or ``None``.

    Returns:
        In-RAM ``np.ndarray`` with identical shape/dtype, or ``None``.
    """
    if not isinstance(raw_audio, np.memmap):
        return raw_audio
    fname = getattr(raw_audio, "filename", None)
    if fname and raw_audio.flags.c_contiguous and isinstance(raw_audio.base, mmap.mmap):
        try:
            loaded = np.load(fname, allow_pickle=False)
            if loaded.shape == raw_audio.shape and loaded.dtype == raw_audio.dtype:
                # Evict one-shot source audio pages so 40 GiB reads do not thrash
                # host page cache while writing multi-GiB pooled caches.
                aux_disk_cache._advise_dontneed(pathlib.Path(fname))
                return loaded
        except (OSError, ValueError, EOFError):
            pass
    return np.array(raw_audio, copy=True)


def _compute_group_frame_norms(
    song_audio: np.ndarray | None,
    group_charts: Sequence[chart_mod.SelectionChart],
) -> np.ndarray | None:
    """Compute per-song float32 frame L2 norms once across ``group_charts``.

    Args:
        song_audio: Shared 100 Hz song audio array ``(F, ...)``, or ``None``.
        group_charts: Uncached accent charts belonging to the same song.

    Returns:
        Float32 array of shape ``(F,)`` (populated at all needed ``2s`` baseline
        indices), or ``None`` if ``song_audio`` is empty or unavailable.
    """
    if song_audio is None or song_audio.shape[0] == 0:
        return None
    n_frames = int(song_audio.shape[0])
    approx_samples = sum(c.n_steps for c in group_charts) * 38
    if approx_samples >= int(0.6 * n_frames):
        return motif_audio.compute_song_frame_norms(song_audio)
    pre2s_off = np.arange(-200, -10, 5, dtype=np.int64)
    idx_parts: list[np.ndarray] = []
    for chart in group_charts:
        if chart.n_steps > 0:
            c_idx = np.clip(
                np.rint(
                    np.asarray(chart.times_sec, dtype=np.float64).reshape(-1)
                    / float(constants.MEL_HOP_SEC)
                ).astype(np.int64),
                0,
                n_frames - 1,
            )
            idx_parts.append(
                np.clip(
                    c_idx[:, np.newaxis] + pre2s_off[np.newaxis, :],
                    0,
                    n_frames - 1,
                ).reshape(-1)
            )
    if not idx_parts:
        return None
    return motif_audio.compute_song_frame_norms(
        song_audio,
        indices=np.concatenate(idx_parts),
    )


def precompute_selection_aux(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    max_aux_cache_bytes: int = 2 * 1024 * 1024 * 1024,
    max_v3_cache_bytes: int | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    include_ddcl_mert_pooled: bool = False,
    save_pooled_to_disk: bool = True,
    force_mmap_pooled: bool = False,
    num_workers: int = 0,
    progress_every_songs: int = 250,
    progress_every_seconds: float = 120.0,
) -> None:
    """Pre-warm song audio-derived caches and safe aux/Motif-v3 matrices sequentially.

    Iterates ``charts`` in order so multi-difficulty charts for the same song
    hit the bounded ``_SongAudioCache`` sequentially instead of thrashing on
    random epoch-1 sampling. Precomputes ``mert_accent``, ``sustain_to_next``,
    ``motif_index``, and optional pre-pooled ``(N, 2, D)`` DDCL MERT caches,
    and eagerly populates ``build_aux_features`` + Motif v3 candidate caches
    within host RAM budgets across all active mirror modes.

    Args:
        charts: Loaded training charts.
        dataset_config: Dataset configuration.
        max_aux_cache_bytes: Host RAM cap for eagerly caching per-chart aux
            matrices across active mirror modes (default ``2 GiB``).
        max_v3_cache_bytes: Optional explicit host RAM cap for eagerly caching
            per-chart Motif v3 candidate tensors. When ``None`` and
            ``max_aux_cache_bytes > 0``, defaults to
            ``max(max_aux_cache_bytes * 2, 1_536 MiB)`` so canonical ``mode=0``
            warms upfront without exhausting constrained host RAM.
        include_motif_v3: Pre-warm Motif v3 candidate caches when True
            (defaults to ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        include_ddcl_mert_pooled: Pre-warm ``(N, 2, D)`` pre-pooled chart MERT
            arrays when True and ``audio_feature_type == "mert"``.
        save_pooled_to_disk: Persist pre-pooled MERT arrays to disk cache.
        force_mmap_pooled: Force read-only ``mmap`` loading/eviction for
            ``.pooled.npy`` (unless overridden by ``STEPCOVNET_POOLED_MMAP=0``).
        num_workers: Song-group worker threads (``0`` auto-selects up to ``4``
            sequential-friendly I/O readers; override via
            ``STEPCOVNET_AUX_NUM_WORKERS``).
    """
    if not charts:
        return
    modes = (
        tuple(dataset_config.mirror_modes) if dataset_config.mirror_augment else (0,)
    )
    use_v3 = (
        bool(dataset_config.use_motif_input and dataset_config.motif_version >= 3)
        if include_motif_v3 is None
        else bool(include_motif_v3 and dataset_config.use_motif_input)
    )
    eff_v3_k = (
        int(motif_v3_top_k)
        if motif_v3_top_k is not None
        else int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    )
    motif_k = eff_v3_k if use_v3 else dataset_config.active_motif_top_k
    r_cfg = int(dataset_config.audio_radius)
    need_accent = bool(dataset_config.use_mert_accent_input)
    need_s2n = bool(dataset_config.use_sustain_to_next_input)
    need_local_sim = bool(dataset_config.use_local_audio_sim_input)
    need_drum_sim = bool(dataset_config.use_drum_local_sim_input)
    need_chroma_sim = bool(dataset_config.use_chroma_contour_sim_input)
    need_motif = bool(dataset_config.use_motif_input)
    missing_drum_songs: set[str] = set()
    missing_drum_charts = 0
    missing_drum_lock = threading.Lock()
    missing_chroma_songs: set[str] = set()
    missing_chroma_charts = 0
    missing_chroma_lock = threading.Lock()
    _MAX_MISSING_SIDECAR_RATIO = 0.05

    def _validate_missing_sidecar(
        *,
        enabled: bool,
        miss_songs: set[str],
        miss_charts: int,
        sidecar_label: str,
        ext_hint: str,
        cache_key_name: str,
        flag_name: str,
        allow_env: str,
    ) -> None:
        if not enabled or miss_charts <= 0:
            return
        total_songs = len({c.song_key for c in charts})
        n_miss_songs = len(miss_songs)
        sample = sorted(miss_songs)[:5]
        msg = (
            f"[selection_aux] WARNING: missing {sidecar_label} for "
            f"{n_miss_songs}/{total_songs} songs ({miss_charts}/{len(charts)} charts); "
            f"sample={sample}"
        )
        print(msg, flush=True)
        allow_missing = os.environ.get(allow_env, "").strip() == "1"
        if not allow_missing and (
            miss_charts == len(charts)
            or (n_miss_songs / max(1, total_songs)) > _MAX_MISSING_SIDECAR_RATIO
        ):
            raise FileNotFoundError(
                f"{msg}. Colab '*__meta' archives exclude raw audio and '*.npy' sidecars; "
                f"pre-extract '{ext_hint}' sidecars or provide a pre-built '.core.npz' "
                f"cache containing '{cache_key_name}' before enabling {flag_name}=True "
                f"(set {allow_env}=1 only to explicitly override)."
            )

    def _validate_missing_drum_stems() -> None:
        _validate_missing_sidecar(
            enabled=need_drum_sim,
            miss_songs=missing_drum_songs,
            miss_charts=missing_drum_charts,
            sidecar_label="stems48_44k",
            ext_hint="*.stems48_44k.npy",
            cache_key_name="drum_local_sim",
            flag_name="use_drum_local_sim_input",
            allow_env="STEPCOVNET_ALLOW_MISSING_DRUM_STEMS",
        )

    def _validate_missing_chroma() -> None:
        _validate_missing_sidecar(
            enabled=need_chroma_sim,
            miss_songs=missing_chroma_songs,
            miss_charts=missing_chroma_charts,
            sidecar_label="chroma",
            ext_hint="*.chroma.npy",
            cache_key_name="chroma_contour_sim",
            flag_name="use_chroma_contour_sim_input",
            allow_env="STEPCOVNET_ALLOW_MISSING_CHROMA",
        )

    need_pooled = bool(
        include_ddcl_mert_pooled
        and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    need_any_audio = (
        need_accent
        or need_s2n
        or need_local_sim
        or need_drum_sim
        or need_chroma_sim
        or need_motif
        or need_pooled
    )
    fb_lag = dataset_config.active_motif_fallback_min_lag_beats
    motif_cache_key = (
        float(dataset_config.motif_min_lag_beats),
        float(dataset_config.motif_min_sim),
        int(motif_k),
        float(fb_lag) if fb_lag is not None else None,
        float(motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
    )

    total_steps = sum(c.n_steps for c in charts)
    t_start = time.monotonic()
    cache_dir = aux_disk_cache.resolve_cache_dir() if need_any_audio else None
    cache_key = (
        aux_disk_cache.build_cache_key(charts, dataset_config, motif_k=motif_k)
        if cache_dir is not None
        else None
    )

    def _derive_chroma_caches() -> None:
        nonlocal missing_chroma_charts
        # Group charts by chroma source so each song's harmonic chroma is
        # extracted/loaded once per song.
        last_ch_key: tuple[str, bool, int, int, int] | None = None
        last_ch_val: tuple[np.ndarray, int, int] | None = None
        chroma_order = sorted(
            range(len(charts)),
            key=lambda i: (
                charts[i].audio_path or charts[i].song_key,
                bool(charts[i].disallow_sibling_chroma),
                id(charts[i].chroma) if charts[i].chroma is not None else 0,
                int(charts[i].chroma_sr),
                int(charts[i].chroma_hop_length),
            ),
        )
        for c_idx in chroma_order:
            chart = charts[c_idx]
            ckey = (
                chart.audio_path or chart.song_key,
                bool(chart.disallow_sibling_chroma),
                id(chart.chroma) if chart.chroma is not None else 0,
                int(chart.chroma_sr),
                int(chart.chroma_hop_length),
            )
            if ckey != last_ch_key:
                last_ch_val = chart._resolve_chroma()
                last_ch_key = ckey
            if last_ch_val is None:
                missing_chroma_songs.add(chart.song_key)
                missing_chroma_charts += 1
                csim = np.zeros(
                    (chart.n_steps, constants.CHROMA_CONTOUR_SIM_DIM),
                    dtype=np.float32,
                )
            else:
                csim = motif_audio.compute_chroma_contour_sim_features(
                    last_ch_val[0],
                    chart.times_sec,
                    sr=last_ch_val[1],
                    hop_length=last_ch_val[2],
                )
            csim.setflags(write=False)
            chart._chroma_contour_sim_cache = csim
        last_ch_val = None
        _validate_missing_chroma()

    core_hit = False
    pooled_hit = not need_pooled
    if cache_dir is not None and cache_key is not None:
        core_hit, pooled_hit = aux_disk_cache.try_load_cached_aux(
            cache_dir,
            cache_key,
            charts,
            dataset_config,
            motif_k=motif_k,
            need_pooled=need_pooled,
            force_mmap_pooled=force_mmap_pooled,
        )

    offline_hit = False
    raw_ssl_absent = cache_dir is not None and (
        cache_key is None
        or (
            dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
            and not aux_disk_cache.has_primary_ssl_sidecar_on_disk(
                charts, dataset_config
            )
        )
    )
    in_mem_drum = bool(need_drum_sim and any(c.stems48_44k is not None for c in charts))
    in_mem_chroma = bool(need_chroma_sim and any(c.chroma is not None for c in charts))
    if (
        cache_dir is not None
        and raw_ssl_absent
        and need_any_audio
        and (not core_hit or (need_pooled and not pooled_hit))
    ):

        def _log_offline_hit(res: aux_disk_cache.OfflineCacheResult) -> None:
            elapsed = time.monotonic() - t_start
            c_stem = (res.core_stem or "none")[:12]
            p_stem = res.pooled_stem[:12] if res.pooled_stem else "none"
            print(
                f"[selection_aux] offline cache HIT (core={c_stem}, "
                f"pooled={p_stem}, timeline_verified={res.timeline_verified}, "
                f"charts={len(charts)}, steps={total_steps}, {elapsed:.2f}s)",
                flush=True,
            )

        if not in_mem_drum and not in_mem_chroma:
            off_res = aux_disk_cache.try_load_offline_cached_aux(
                cache_dir,
                charts,
                dataset_config,
                motif_k=motif_k,
                need_pooled=need_pooled,
                force_mmap_pooled=force_mmap_pooled,
            )
            if off_res.core_hit and (not need_pooled or off_res.pooled_hit):
                core_hit = True
                pooled_hit = True
                offline_hit = True
                _log_offline_hit(off_res)

        if (
            not offline_hit
            and need_chroma_sim
            and not in_mem_drum
            and aux_disk_cache.has_chroma_sidecar_on_disk(charts)
        ):
            base_no_chroma_cfg = dataclasses.replace(
                dataset_config, use_chroma_contour_sim_input=False
            )
            off_base = aux_disk_cache.try_load_offline_cached_aux(
                cache_dir,
                charts,
                base_no_chroma_cfg,
                motif_k=motif_k,
                need_pooled=need_pooled,
                force_mmap_pooled=force_mmap_pooled,
            )
            if off_base.core_hit and (not need_pooled or off_base.pooled_hit):
                _derive_chroma_caches()
                if cache_key is not None:
                    if off_base.timeline_verified:
                        aux_disk_cache.save_cached_aux(
                            cache_dir,
                            cache_key,
                            charts,
                            dataset_config,
                            motif_k=motif_k,
                            need_pooled=False,
                            force_mmap_pooled=force_mmap_pooled,
                        )
                    else:
                        print(
                            "[selection_aux] skipped persisting derived "
                            "chroma_contour_sim (skipped_save_unverified_base)",
                            flush=True,
                        )
                aux_disk_cache._malloc_trim()
                core_hit = True
                pooled_hit = True
                offline_hit = True
                _log_offline_hit(off_base)

    derived_from_base = False
    if (
        (need_local_sim or need_drum_sim or need_chroma_sim)
        and r_cfg >= 1
        and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
        and cache_dir is not None
        and cache_key is not None
        and (not core_hit or (need_pooled and not pooled_hit))
    ):
        base_candidates: list[config.SelectionDatasetConfig] = []
        if need_chroma_sim and (need_local_sim or need_drum_sim):
            base_candidates.append(
                dataclasses.replace(
                    dataset_config,
                    use_chroma_contour_sim_input=False,
                )
            )
        base_candidates.append(
            dataclasses.replace(
                dataset_config,
                use_local_audio_sim_input=False,
                use_drum_local_sim_input=False,
                use_chroma_contour_sim_input=False,
            )
        )
        base_cfg = base_candidates[-1]
        base_key = aux_disk_cache.build_cache_key(charts, base_cfg, motif_k=motif_k)
        if base_key is not None and core_hit:
            base_pooled_path = cache_dir / f"{base_key}.pooled.npy"
            if aux_disk_cache._load_pooled_bundle(
                base_pooled_path,
                charts,
                base_cfg,
                force_mmap=force_mmap_pooled,
                allow_prewarm=True,
                register_active_mmap=True,
            ):
                aux_disk_cache.disk_cache.touch_cache_hit(base_pooled_path)
                pooled_hit = True
        elif not core_hit:
            chosen_base_cfg: config.SelectionDatasetConfig | None = None
            chosen_base_key: str | None = None
            for cand_cfg in base_candidates:
                cand_key = aux_disk_cache.build_cache_key(
                    charts, cand_cfg, motif_k=motif_k
                )
                if cand_key is None:
                    continue
                need_base_pooled = (
                    need_local_sim and not cand_cfg.use_local_audio_sim_input
                ) or need_pooled
                b_core_hit, b_pooled_hit = aux_disk_cache.try_load_cached_aux(
                    cache_dir,
                    cand_key,
                    charts,
                    cand_cfg,
                    motif_k=motif_k,
                    need_pooled=need_base_pooled,
                    force_mmap_pooled=force_mmap_pooled or (not need_pooled),
                    allow_prewarm=bool(need_pooled and not need_local_sim),
                    register_active_mmap=need_pooled,
                )
                if b_core_hit and (b_pooled_hit or not need_base_pooled):
                    chosen_base_cfg = cand_cfg
                    chosen_base_key = cand_key
                    break
                if b_pooled_hit and not need_pooled:
                    for chart in charts:
                        chart._ddcl_mert_pooled_cache = None
            if chosen_base_cfg is not None and chosen_base_key is not None:
                base_key = chosen_base_key
                derive_local = need_local_sim and (
                    not chosen_base_cfg.use_local_audio_sim_input
                )
                derive_drum = need_drum_sim and (
                    not chosen_base_cfg.use_drum_local_sim_input
                )
                derive_chroma = need_chroma_sim and (
                    not chosen_base_cfg.use_chroma_contour_sim_input
                )
                cand_roots = aux_disk_cache._core._candidate_source_roots(
                    dataset_config
                )
                mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
                n_frames_by_song: dict[str, int | None] = {}
                if derive_local:
                    # Pass 1: read base pooled mmap strictly sequentially in chart
                    # order (matching .pooled.npy disk layout) to avoid random
                    # page-fault thrashing across multi-GB caches.
                    oob_audio_state: dict[str, Any] = {
                        "song_key": None,
                        "song_aud": None,
                    }
                    for chart in charts:
                        pooled_entry = chart._ddcl_mert_pooled_cache
                        assert pooled_entry is not None
                        chart._local_audio_sim_cache = (
                            r_cfg,
                            aux_shard_reuse.derive_local_audio_sim_from_pooled(
                                chart,
                                pooled_entry[1],
                                dataset_config=dataset_config,
                                candidate_roots=cand_roots,
                                mirror_root=mirror_root,
                                n_frames_by_song=n_frames_by_song,
                                oob_audio_state=oob_audio_state,
                            ),
                        )
                        if not need_pooled:
                            chart._ddcl_mert_pooled_cache = None
                    oob_audio_state["song_aud"] = None
                if derive_drum:
                    # Pass 2: group charts by stems48_44k source so each song's
                    # stem array is loaded once instead of once per difficulty.
                    last_stems_key: tuple[str, bool, int] | None = None
                    last_stems_arr: np.ndarray | None = None
                    drum_order = sorted(
                        range(len(charts)),
                        key=lambda i: (
                            charts[i].audio_path or charts[i].song_key,
                            bool(charts[i].disallow_sibling_stems48),
                            id(charts[i].stems48_44k)
                            if charts[i].stems48_44k is not None
                            else 0,
                        ),
                    )
                    for c_idx in drum_order:
                        chart = charts[c_idx]
                        akey = (
                            chart.audio_path or chart.song_key,
                            bool(chart.disallow_sibling_stems48),
                            id(chart.stems48_44k)
                            if chart.stems48_44k is not None
                            else 0,
                        )
                        if akey != last_stems_key:
                            last_stems_arr = chart._resolve_stems48_44k()
                            last_stems_key = akey
                        if last_stems_arr is None:
                            missing_drum_songs.add(chart.song_key)
                            missing_drum_charts += 1
                        dsim = motif_audio.compute_drum_local_sim_features(
                            last_stems_arr,
                            chart.beats,
                        )
                        dsim.setflags(write=False)
                        chart._drum_local_sim_cache = dsim
                    last_stems_arr = None
                    _validate_missing_drum_stems()
                if derive_chroma:
                    _derive_chroma_caches()
                aux_disk_cache.save_cached_aux(
                    cache_dir,
                    cache_key,
                    charts,
                    dataset_config,
                    motif_k=motif_k,
                    need_pooled=False,
                    force_mmap_pooled=force_mmap_pooled,
                )
                aux_disk_cache._malloc_trim()
                core_hit = True
                pooled_hit = True
                derived_from_base = True
                elapsed = time.monotonic() - t_start
                print(
                    f"[selection_aux] base-cache HIT + derived local/drum/chroma_sim "
                    f"(base_key={base_key[:12]}, charts={len(charts)}, "
                    f"steps={total_steps}, pooled={need_pooled}, {elapsed:.2f}s)",
                    flush=True,
                )

    if need_any_audio and core_hit and (not need_pooled or pooled_hit):
        for chart in charts:
            for mode in modes:
                chart.get_mirrored_arrow_codes(mode)
        if not derived_from_base and not offline_hit:
            assert cache_key is not None
            elapsed = time.monotonic() - t_start
            print(
                f"[selection_aux] cache HIT (key={cache_key[:12]}, "
                f"charts={len(charts)}, steps={total_steps}, "
                f"pooled={need_pooled}, {elapsed:.2f}s)",
                flush=True,
            )
    else:
        groups_by_song: dict[str, list[tuple[int, chart_mod.SelectionChart]]] = {}
        for idx, chart in enumerate(charts):
            groups_by_song.setdefault(chart.song_key, []).append((idx, chart))
        song_groups = list(groups_by_song.values())
        eff_workers = _resolve_aux_num_workers(
            num_workers, dataset_config, len(song_groups)
        )

        reuse_plan: aux_shard_reuse.ReusePlan | None = None
        if need_any_audio and cache_dir is not None and cache_key is not None:
            reuse_plan = aux_shard_reuse.plan_shard_reuse(
                cache_dir,
                cache_key,
                charts,
                dataset_config,
                motif_k=motif_k,
                need_pooled=need_pooled,
            )

        with contextlib.ExitStack() as stack:
            pooled_writer: aux_pooled_stream.StreamingPooledWriter | None = None
            if (
                need_pooled
                and save_pooled_to_disk
                and cache_dir is not None
                and cache_key is not None
                and total_steps > 0
            ):
                pooled_writer = stack.enter_context(
                    aux_pooled_stream.StreamingPooledWriter(
                        cache_dir,
                        cache_key,
                        charts,
                        dataset_config,
                        force_mmap_pooled=force_mmap_pooled,
                        protected_filenames=(
                            reuse_plan.protected_paths if reuse_plan is not None else ()
                        ),
                    )
                )

            if reuse_plan is not None and reuse_plan.matches:
                t_reuse = time.monotonic()
                reuse_report = aux_shard_reuse.apply_shard_reuse(
                    reuse_plan,
                    charts,
                    dataset_config,
                    motif_k=motif_k,
                    pooled_writer=pooled_writer,
                )
                if reuse_report.reused_any:
                    parts = " ".join(
                        f"{k}={v}/{len(charts)}"
                        for k, v in reuse_report.counts.items()
                        if v > 0
                    )
                    print(
                        f"[selection_aux] incremental shard reuse: {parts} "
                        f"from={reuse_report.shards_used} shard(s) "
                        f"({time.monotonic() - t_reuse:.2f}s)",
                        flush=True,
                    )

            cand_roots_miss = (
                aux_disk_cache._core._candidate_source_roots(dataset_config)
                if need_local_sim
                else []
            )
            mirror_root_miss = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
            n_frames_miss: dict[str, int | None] = {}
            n_frames_lock = threading.Lock()

            def _chart_has_pooled(
                chart_idx: int, chart: chart_mod.SelectionChart
            ) -> bool:
                return (
                    pooled_writer is not None and pooled_writer.has_chart(chart_idx)
                ) or (
                    chart._ddcl_mert_pooled_cache is not None
                    and chart._ddcl_mert_pooled_cache[0] == r_cfg
                )

            def _warm_song_group(
                group: list[tuple[int, chart_mod.SelectionChart]],
            ) -> bool:
                group_charts = [c for _, c in group]
                omp_ctx = (
                    threadpoolctl.threadpool_limits(limits=1, user_api="openmp")
                    if (eff_workers > 1 and threadpoolctl is not None)
                    else contextlib.nullcontext()
                )
                with omp_ctx:
                    for chart in group_charts:
                        for mode in modes:
                            chart.get_mirrored_arrow_codes(mode)
                    if not need_any_audio:
                        return False

                    uncached_acc = (
                        [
                            c
                            for c in group_charts
                            if c._mert_accent_cache is None
                            or c._mert_accent_cache[0] != r_cfg
                        ]
                        if need_accent
                        else []
                    )
                    uncached_s2n = (
                        [
                            c
                            for c in group_charts
                            if c._sustain_to_next_cache is None
                            or c._sustain_to_next_cache[0] != r_cfg
                        ]
                        if need_s2n
                        else []
                    )
                    uncached_local_sim: list[chart_mod.SelectionChart] = []
                    if need_local_sim:
                        for c in group_charts:
                            if (
                                c._local_audio_sim_cache is not None
                                and c._local_audio_sim_cache[0] == r_cfg
                            ):
                                continue
                            # Reuse in-RAM pre-pooled post means when available.
                            if (
                                r_cfg >= 1
                                and c._ddcl_mert_pooled_cache is not None
                                and c._ddcl_mert_pooled_cache[0] == r_cfg
                            ):
                                with n_frames_lock:
                                    local_frames = dict(n_frames_miss)
                                c._local_audio_sim_cache = (
                                    r_cfg,
                                    aux_shard_reuse.derive_local_audio_sim_from_pooled(
                                        c,
                                        c._ddcl_mert_pooled_cache[1],
                                        dataset_config=dataset_config,
                                        candidate_roots=cand_roots_miss,
                                        mirror_root=mirror_root_miss,
                                        n_frames_by_song=local_frames,
                                    ),
                                )
                                with n_frames_lock:
                                    n_frames_miss.update(local_frames)
                                continue
                            uncached_local_sim.append(c)
                    uncached_drum_sim = (
                        [c for c in group_charts if c._drum_local_sim_cache is None]
                        if need_drum_sim
                        else []
                    )
                    uncached_chroma_sim = (
                        [c for c in group_charts if c._chroma_contour_sim_cache is None]
                        if need_chroma_sim
                        else []
                    )
                    uncached_motif = (
                        [
                            c
                            for c in group_charts
                            if c._motif_index_cache is None
                            or c._motif_index_cache[0] != motif_cache_key
                        ]
                        if need_motif
                        else []
                    )
                    uncached_pooled = (
                        [c for idx, c in group if not _chart_has_pooled(idx, c)]
                        if need_pooled
                        else []
                    )
                    if not (
                        uncached_acc
                        or uncached_s2n
                        or uncached_local_sim
                        or uncached_drum_sim
                        or uncached_chroma_sim
                        or uncached_motif
                        or uncached_pooled
                    ):
                        return False

                    if uncached_drum_sim:
                        nonlocal missing_drum_charts
                        grp_stems: dict[tuple[str, bool, int], np.ndarray | None] = {}
                        for chart in uncached_drum_sim:
                            skey = (
                                chart.audio_path or chart.song_key,
                                bool(chart.disallow_sibling_stems48),
                                id(chart.stems48_44k)
                                if chart.stems48_44k is not None
                                else 0,
                            )
                            if skey not in grp_stems:
                                grp_stems[skey] = chart._resolve_stems48_44k()
                            resolved_stems = grp_stems[skey]
                            if resolved_stems is None:
                                with missing_drum_lock:
                                    missing_drum_songs.add(chart.song_key)
                                    missing_drum_charts += 1
                            dsim = motif_audio.compute_drum_local_sim_features(
                                resolved_stems,
                                chart.beats,
                            )
                            dsim.setflags(write=False)
                            chart._drum_local_sim_cache = dsim

                    if uncached_chroma_sim:
                        nonlocal missing_chroma_charts
                        grp_chroma: dict[
                            tuple[str, bool, int, int, int],
                            tuple[np.ndarray, int, int] | None,
                        ] = {}
                        for chart in uncached_chroma_sim:
                            ckey = (
                                chart.audio_path or chart.song_key,
                                bool(chart.disallow_sibling_chroma),
                                id(chart.chroma) if chart.chroma is not None else 0,
                                int(chart.chroma_sr),
                                int(chart.chroma_hop_length),
                            )
                            if ckey not in grp_chroma:
                                grp_chroma[ckey] = chart._resolve_chroma()
                            resolved_ch = grp_chroma[ckey]
                            if resolved_ch is None:
                                with missing_chroma_lock:
                                    missing_chroma_songs.add(chart.song_key)
                                    missing_chroma_charts += 1
                                csim = np.zeros(
                                    (chart.n_steps, constants.CHROMA_CONTOUR_SIM_DIM),
                                    dtype=np.float32,
                                )
                            else:
                                csim = motif_audio.compute_chroma_contour_sim_features(
                                    resolved_ch[0],
                                    chart.times_sec,
                                    sr=resolved_ch[1],
                                    hop_length=resolved_ch[2],
                                )
                            csim.setflags(write=False)
                            chart._chroma_contour_sim_cache = csim

                    if not (
                        uncached_acc
                        or uncached_s2n
                        or uncached_local_sim
                        or uncached_motif
                        or uncached_pooled
                    ):
                        return True

                    first_chart = (
                        uncached_acc
                        or uncached_motif
                        or uncached_s2n
                        or uncached_local_sim
                        or uncached_pooled
                    )[0]
                    raw_audio: np.ndarray | None = None
                    work_audio: np.ndarray | None = None
                    song_frame_norms: np.ndarray | None = None
                    song_motif_embs: np.ndarray | None = None
                    try:
                        raw_audio = first_chart.load_song_audio()
                        work_audio = _materialize_song_audio(raw_audio)
                        song_frame_norms = (
                            _compute_group_frame_norms(work_audio, uncached_acc)
                            if uncached_acc
                            else None
                        )
                        if (
                            uncached_motif
                            and work_audio is not None
                            and work_audio.shape[0] > 0
                            and (
                                len(uncached_motif) >= 2
                                or uncached_motif[0].n_steps * 5
                                >= int(0.6 * int(work_audio.shape[0]))
                            )
                        ):
                            song_motif_embs = motif_index.compute_song_motif_embeddings(
                                work_audio
                            )

                        for chart_idx, chart in group:
                            miss_acc = need_accent and (
                                chart._mert_accent_cache is None
                                or chart._mert_accent_cache[0] != r_cfg
                            )
                            miss_s2n = need_s2n and (
                                chart._sustain_to_next_cache is None
                                or chart._sustain_to_next_cache[0] != r_cfg
                            )
                            miss_local_sim = need_local_sim and (
                                chart._local_audio_sim_cache is None
                                or chart._local_audio_sim_cache[0] != r_cfg
                            )
                            miss_motif = need_motif and (
                                chart._motif_index_cache is None
                                or chart._motif_index_cache[0] != motif_cache_key
                            )
                            miss_pooled = need_pooled and (
                                not _chart_has_pooled(chart_idx, chart)
                            )
                            if not (
                                miss_acc
                                or miss_s2n
                                or miss_local_sim
                                or miss_motif
                                or miss_pooled
                            ):
                                continue

                            song_audio = work_audio
                            pre: np.ndarray | None = None
                            post: np.ndarray | None = None

                            if miss_acc:
                                acc, pre, post = (
                                    motif_audio.compute_mert_accent_with_means(
                                        song_audio,
                                        chart.times_sec,
                                        radius=r_cfg,
                                        precomputed_frame_norms=song_frame_norms,
                                    )
                                )
                                acc.setflags(write=False)
                                chart._mert_accent_cache = (r_cfg, acc)

                            if miss_s2n:
                                s2n = motif_audio.compute_sustain_to_next_features(
                                    song_audio,
                                    chart.times_sec,
                                    chart.delta_beat_prev,
                                    chart.delta_beat_next,
                                    radius=r_cfg,
                                    precomputed_post=post,
                                )
                                s2n.setflags(write=False)
                                chart._sustain_to_next_cache = (r_cfg, s2n)

                            if miss_local_sim:
                                lsim = motif_audio.compute_local_audio_sim_features(
                                    song_audio,
                                    chart.times_sec,
                                    radius=r_cfg,
                                    precomputed_post=post,
                                )
                                lsim.setflags(write=False)
                                chart._local_audio_sim_cache = (r_cfg, lsim)

                            if miss_motif:
                                idx = motif.compute_causal_motif_index(
                                    song_audio,
                                    chart.times_sec,
                                    chart.beats,
                                    chart.beat_phase,
                                    chart.delta_beat_prev,
                                    chart.delta_beat_next,
                                    chart.bpm,
                                    min_lag_beats=motif_cache_key[0],
                                    min_sim=motif_cache_key[1],
                                    top_k=motif_cache_key[2],
                                    fallback_min_lag_beats=motif_cache_key[3],
                                    fallback_min_sim=motif_cache_key[4],
                                    precomputed_win_embs=song_motif_embs,
                                )
                                chart._motif_index_cache = (motif_cache_key, idx)

                            if miss_pooled:
                                if (
                                    pre is not None
                                    and post is not None
                                    and r_cfg >= 1
                                    and song_audio is not None
                                    and song_audio.shape[0] > 0
                                ):
                                    pooled = audio.ddcl_mert_pooled_from_means(
                                        song_audio,
                                        chart.times_sec,
                                        pre,
                                        post,
                                        radius=r_cfg,
                                    )
                                else:
                                    assert song_audio is not None
                                    pooled = audio.gather_ddcl_mert_pooled_windows(
                                        song_audio, chart.times_sec, radius=r_cfg
                                    )
                                if pooled_writer is not None:
                                    pooled_writer.write_chart(chart_idx, pooled)
                                else:
                                    pooled.setflags(write=False)
                                    chart._ddcl_mert_pooled_cache = (r_cfg, pooled)
                    finally:
                        raw_audio = None
                        work_audio = None
                        song_frame_norms = None
                        song_motif_embs = None
                        if (
                            need_pooled
                            or bool(dataset_config.secondary_mert_file_suffix)
                            or len(song_groups) > 1
                        ):
                            evict_fn = getattr(
                                first_chart._song_audio_loader, "evict", None
                            )
                            if callable(evict_fn):
                                evict_fn()
                return True

            ckpt_every = (
                aux_checkpoint.resolve_aux_checkpoint_every_songs()
                if (need_any_audio and cache_dir is not None and cache_key is not None)
                else 0
            )
            ckpt_enabled = (
                cache_dir is not None
                and cache_key is not None
                and ckpt_every > 0
                and len(song_groups) > ckpt_every
            )
            ckpt_seq = (
                aux_checkpoint.next_checkpoint_seq(cache_dir, cache_key)
                if (ckpt_enabled and cache_dir is not None and cache_key is not None)
                else 1
            )
            pending_ckpt_charts: list[tuple[int, chart_mod.SelectionChart]] = []
            pending_ckpt_songs = 0

            def _maybe_flush_checkpoint(
                grp: list[tuple[int, chart_mod.SelectionChart]],
                warmed_any: bool,
            ) -> None:
                nonlocal ckpt_enabled, ckpt_seq, pending_ckpt_songs
                if not (
                    ckpt_enabled
                    and warmed_any
                    and cache_dir is not None
                    and cache_key is not None
                ):
                    return
                pending_ckpt_charts.extend(grp)
                pending_ckpt_songs += 1
                if pending_ckpt_songs >= ckpt_every:
                    c_ok, p_ok = aux_checkpoint.flush_checkpoint_shard(
                        cache_dir,
                        cache_key,
                        ckpt_seq,
                        pending_ckpt_charts,
                        dataset_config,
                        motif_k=motif_k,
                        need_pooled=need_pooled,
                        pooled_slice_fn=(
                            pooled_writer.read_chart
                            if pooled_writer is not None
                            else None
                        ),
                    )
                    if c_ok:
                        kind_note = "" if (not need_pooled or p_ok) else " [core-only]"
                        print(
                            f"[selection_aux] checkpointed shard {ckpt_seq:04d} "
                            f"({pending_ckpt_songs} songs, "
                            f"{len(pending_ckpt_charts)} charts){kind_note}",
                            flush=True,
                        )
                        ckpt_seq += 1
                    else:
                        warnings.warn(
                            f"[selection_aux] checkpoint shard {ckpt_seq:04d} flush "
                            "failed; disabling incremental checkpoints for this run.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        ckpt_enabled = False
                    pending_ckpt_charts.clear()
                    pending_ckpt_songs = 0

            progress_step = (
                int(progress_every_songs)
                if int(progress_every_songs) > 0
                and len(song_groups) >= int(progress_every_songs)
                else 0
            )
            progress_sec = float(progress_every_seconds)
            done_songs = 0
            last_log_t = t_start

            is_dual_ssl = bool(dataset_config.secondary_mert_file_suffix)
            trim_step = 32

            def _maybe_log_progress() -> None:
                nonlocal last_log_t
                now = time.monotonic()
                by_count = progress_step > 0 and (
                    done_songs % progress_step == 0 or done_songs == len(song_groups)
                )
                by_time = progress_sec > 0.0 and (now - last_log_t) >= progress_sec
                is_streaming = pooled_writer is not None and pooled_writer.is_streaming
                by_trim = (is_streaming or is_dual_ssl) and done_songs % trim_step == 0
                if (by_count or by_time or by_trim) and (is_streaming or is_dual_ssl):
                    aux_disk_cache._malloc_trim()
                if by_count or by_time:
                    elapsed_now = now - t_start
                    rate = done_songs / max(elapsed_now, 1e-6)
                    print(
                        f"[selection_aux] warmed {done_songs}/{len(song_groups)} "
                        f"songs ({elapsed_now:.1f}s, {rate:.2f} songs/s, "
                        f"workers={eff_workers})",
                        flush=True,
                    )
                    last_log_t = now

            def _run_song_groups(
                groups: list[list[tuple[int, chart_mod.SelectionChart]]],
                *,
                log_progress: bool,
                allow_checkpoint: bool = False,
            ) -> None:
                nonlocal done_songs
                if eff_workers > 1:
                    blas_ctx = (
                        threadpoolctl.threadpool_limits(limits=1)
                        if threadpoolctl is not None
                        else contextlib.nullcontext()
                    )
                    with (
                        blas_ctx,
                        concurrent.futures.ThreadPoolExecutor(
                            max_workers=eff_workers
                        ) as pool,
                    ):
                        futs = {
                            pool.submit(_warm_song_group, grp): grp for grp in groups
                        }
                        for fut in concurrent.futures.as_completed(futs):
                            warmed_any = fut.result()
                            if allow_checkpoint:
                                _maybe_flush_checkpoint(futs[fut], warmed_any)
                            if log_progress:
                                done_songs += 1
                                _maybe_log_progress()
                else:
                    for grp in groups:
                        warmed_any = _warm_song_group(grp)
                        if allow_checkpoint:
                            _maybe_flush_checkpoint(grp, warmed_any)
                        if log_progress:
                            done_songs += 1
                            _maybe_log_progress()

            _run_song_groups(song_groups, log_progress=True, allow_checkpoint=True)
            _validate_missing_drum_stems()
            _validate_missing_chroma()

            streamed_pooled = (
                pooled_writer.finalize() if pooled_writer is not None else False
            )
            pooled_committed = (
                pooled_writer.committed if pooled_writer is not None else False
            )
            if (
                pooled_writer is not None
                and pooled_writer.entered_stream
                and not streamed_pooled
            ):
                reason = (
                    "StreamingPooledWriter committed .pooled.npy to disk but "
                    "read-only mmap attach failed"
                    if pooled_committed
                    else "StreamingPooledWriter.finalize() failed after entering stream mode"
                )
                warnings.warn(
                    f"{reason}; falling back to in-RAM pooled re-warmup.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                pooled_writer = None
                missing_groups = [
                    grp
                    for grp in song_groups
                    if any(
                        ch._ddcl_mert_pooled_cache is None
                        or ch._ddcl_mert_pooled_cache[0] != r_cfg
                        for _, ch in grp
                    )
                ]
                _run_song_groups(missing_groups, log_progress=False)

        if cache_dir is not None and cache_key is not None:
            core_saved, disk_pooled_saved = aux_disk_cache.save_cached_aux(
                cache_dir,
                cache_key,
                charts,
                dataset_config,
                motif_k=motif_k,
                need_pooled=bool(
                    need_pooled and save_pooled_to_disk and not pooled_committed
                ),
                force_mmap_pooled=force_mmap_pooled,
                protected_filenames=aux_checkpoint.list_checkpoint_shards(
                    cache_dir, cache_key
                ),
            )
            pooled_saved = bool(pooled_committed or disk_pooled_saved)
            if (core_hit or core_saved) and (
                not need_pooled or not save_pooled_to_disk or pooled_saved
            ):
                aux_checkpoint.cleanup_checkpoint_shards(cache_dir, cache_key)
            elapsed = time.monotonic() - t_start
            print(
                f"[selection_aux] cache MISS (key={cache_key[:12]}, "
                f"charts={len(charts)}, steps={total_steps}, "
                f"core_saved={core_saved}, pooled_saved={pooled_saved}, "
                f"{elapsed:.2f}s)",
                flush=True,
            )

        if need_pooled and all(c._ddcl_mert_pooled_cache is not None for c in charts):
            seen_caches: set[int] = set()
            cleared_songs = 0
            for ch in charts:
                loader_fn = ch._song_audio_loader
                raw_cache = getattr(loader_fn, "_song_audio_cache", None)
                if raw_cache is not None and id(raw_cache) not in seen_caches:
                    seen_caches.add(id(raw_cache))
                    cleared_songs += int(getattr(raw_cache, "cached_song_count", 0))
                    raw_cache.clear()
            if cleared_songs > 0:
                gc.collect()

    cap_bytes = min(
        max(0, int(max_aux_cache_bytes)), aux_ram_cache.aux_cache_budget_bytes()
    )
    bytes_per_mode = total_steps * dataset_config.aux_dim * 4
    if bytes_per_mode * len(modes) <= cap_bytes:
        warm_modes = modes
    elif bytes_per_mode <= cap_bytes:
        warm_modes = (0,)
    else:
        warm_modes = ()

    v3_warm_modes: tuple[int, ...] = ()
    if use_v3:
        cand_dim = config.effective_motif_v3_cand_dim(dataset_config)
        cand_slots = eff_v3_k + (
            constants.MOTIF_V3_PREV_CONT_SLOTS
            if dataset_config.use_motif_v3_prev_cont
            else 0
        )
        v3_bytes_per_mode = total_steps * cand_slots * (cand_dim * 4 + 4 * 8 + 1)
        if max_v3_cache_bytes is not None:
            v3_cap = max(0, int(max_v3_cache_bytes))
        elif cap_bytes > 0:
            v3_cap = max(cap_bytes * 2, 1_536 * 1024 * 1024)
        else:
            v3_cap = 0
        v3_cap = min(v3_cap, chart_mod._motif_v3_cache_budget_bytes())
        if v3_bytes_per_mode * len(modes) <= v3_cap:
            v3_warm_modes = modes
        elif v3_bytes_per_mode <= v3_cap:
            v3_warm_modes = (0,)

    for chart in charts:
        for mode in warm_modes:
            build_aux_features(chart, dataset_config, mirror_mode=mode)
        for mode in v3_warm_modes:
            chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mode,
                top_k=eff_v3_k,
            )
