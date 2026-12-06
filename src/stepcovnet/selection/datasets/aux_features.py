"""Auxiliary step feature construction and song-grouped cache precomputation."""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.selection import config, constants, hold_state, motif
from stepcovnet.selection.datasets import chart as chart_mod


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
    )


def build_aux_features(
    chart: chart_mod.SelectionChart,
    dataset_config: config.SelectionDatasetConfig,
    *,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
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

    Returns:
        Float32 array of shape ``(N, dataset_config.aux_dim)``.
    """
    mode_corr = str(audio_corruption).strip().lower()
    cache_key: tuple[Any, ...] | None = None
    if mode_corr == constants.GROUNDING_NONE:
        cache_key = _aux_cache_key(dataset_config, mirror_mode)
        cached = chart._aux_cache.get(cache_key)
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
        hs = hold_state.mirror_panel_features(chart.hold_states, mirror_mode)
        cols.append(hs.astype(np.float32, copy=False))
    if dataset_config.use_panel_recency_input:
        pr = (
            chart.panel_recency
            if chart.panel_recency is not None
            else hold_state.compute_causal_panel_recency(chart.arrow_codes, chart.beats)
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
        )
        cols.append(accent)
    if dataset_config.use_motif_input:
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
    out = np.concatenate(cols, axis=-1).astype(np.float32, copy=False)
    if cache_key is not None:
        chart._aux_cache[cache_key] = out
    return out


def precompute_selection_aux(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    max_aux_cache_bytes: int = 2 * 1024 * 1024 * 1024,
    max_v3_cache_bytes: int | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    include_ddcl_mert_pooled: bool = False,
    num_workers: int = 0,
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

    groups_by_song: dict[str, list[chart_mod.SelectionChart]] = {}
    for chart in charts:
        groups_by_song.setdefault(chart.song_key, []).append(chart)
    song_groups = list(groups_by_song.values())

    def _warm_song_group(group: list[chart_mod.SelectionChart]) -> None:
        for chart in group:
            for mode in modes:
                chart.get_mirrored_arrow_codes(mode)
            if dataset_config.use_mert_accent_input:
                chart.get_mert_accent_features(radius=dataset_config.audio_radius)
            if dataset_config.use_sustain_to_next_input:
                chart.get_sustain_to_next_features(radius=dataset_config.audio_radius)
            if dataset_config.use_motif_input:
                chart.get_motif_index(
                    min_lag_beats=dataset_config.motif_min_lag_beats,
                    min_sim=dataset_config.motif_min_sim,
                    top_k=motif_k,
                    fallback_min_lag_beats=(
                        dataset_config.active_motif_fallback_min_lag_beats
                    ),
                )
            if (
                include_ddcl_mert_pooled
                and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
            ):
                chart.get_ddcl_mert_pooled(radius=dataset_config.audio_radius)

    if int(num_workers) > 0:
        eff_workers = int(num_workers)
    else:
        eff_workers = min(
            8,
            max(1, os.cpu_count() or 1),
            max(1, int(dataset_config.lazy_audio_cache_size) // 4),
        )
    eff_workers = min(eff_workers, len(song_groups))
    if eff_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            list(pool.map(_warm_song_group, song_groups))
    else:
        for grp in song_groups:
            _warm_song_group(grp)

    total_steps = sum(c.n_steps for c in charts)
    cap_bytes = max(0, int(max_aux_cache_bytes))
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
